//! Speculative planning. While a tree runs, Pilot asks the model in the
//! background what it would reply once the tree reports, once per likely
//! outcome. When the tree ends with one of those outcomes, the prepared reply
//! stands in for the planning request, so the robot does not stop to wait for
//! it. Nothing speculative is dispatched before the real outcome is known.
//!
//! With a TypeSafe decision model configured (`TYPESAFE_BASE_URL`), each
//! outcome is prepared for as up to three situations, each saying what the
//! failed step's error or the steps' outputs would show, with a reply each. The
//! decision model picks the one the real results show, unless one situation
//! with an empty `when` covers the whole outcome; any other prepared reply that
//! dispatches nothing is used only if the decision model finds it supported by
//! the step results. The questions start as soon as the tree ends.
//!
//! What to prepare follows from how long things take and how often they
//! fail, which Pilot learns as it runs and keeps across restarts. A tree
//! expected to end before a reply could be written is not prepared for while it
//! runs; instead, a success reply that would dispatch such a tree has that
//! tree's reply prepared ahead, while the tree before it still runs, up to
//! three trees along (`lookahead` in `context_json` sets another limit). A
//! step's failure is prepared for only if its capability has failed often
//! enough to be worth a request (`branch_budget`), and ahead as well if the
//! step would fail before a reply could be written. The requests ask for low
//! reasoning effort (`prepared_effort`), since a reply written after its tree
//! ends is no use.
//!
//! Capabilities a task lists under `read_only` in `context_json` change
//! nothing, so a tree of them may run before its turn: a reply that would
//! dispatch one has it run at once, and the reply after it is prepared from
//! what it returned and used only if it returns the same in its turn. A
//! situation whose reply only reads is used whatever the decision model's
//! confidence, since a wrong pick costs one lookup.
//!
//! A decision-model question unanswered after a second is sent again, and
//! the first answer taken. With a decision model, a prepared reply may leave
//! an object to it: `{"choose": "<what the object must be>"}` in place of an
//! id is filled in with the listed object the model picks.
//!
//! A prepared reply that would search again for what has already come back
//! empty twice, or repeat any other call that came back the same twice, is
//! not used: whether to go on or stop rests on what the robot has seen, which
//! only the planning request is shown.

use crate::experience::Experience;
use crate::pb::contracts::robonix_system_executor_execute_client::RobonixSystemExecutorExecuteClient;
use crate::pb::pilot::rtdl_node_state::RtdlNodeStateEnum;
use crate::pb::pilot::{CapabilityCall, CapabilityCallResult, Plan, RtdlNode, RtdlNodeState, Task};
use crate::planner::{
    CapabilityTargetMap, RTDL_DO, RTDL_IF, RTDL_REPEAT, RTDL_SEQUENCE, RTDL_WHILE,
};
use crate::rtdl_stream::{RtdlIncrementalParser, next_op_id};
use crate::vlm::{Message, ReplyShape, VlmClient, VlmStreamItem};
use anyhow::{Result, bail};
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use futures_util::{FutureExt, StreamExt};
use robonix_scribe::{info, warn};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;
use tokio_util::task::AbortOnDropHandle;
use tonic::transport::Channel;

/// Requests per tree. The provider serves about four concurrent requests on one
/// context without slowing each down; more would queue behind the success branch.
const MAX_BRANCHES: usize = 4;

/// Background requests in flight at once; a request prepared ahead waits here
/// for a branch to finish or to be dropped.
static SLOTS: Semaphore = Semaphore::const_new(MAX_BRANCHES);

/// Trees along the success path that may be prepared for at once, unless a
/// task's `lookahead` says otherwise. Each one past the first is prepared only
/// when the tree before it is expected too short to hide its reply's writing.
const LOOKAHEAD: u64 = 3;

/// How much sooner than its write time before it is due a reply prepared ahead
/// is started, for the error of the run-time estimates it is due by.
const MARGIN_SLACK: Duration = Duration::from_secs(2);

/// Recent write times the margin scheduler's estimate is taken from.
const WRITES_KEPT: usize = 32;

/// Prepared requests one task may send under margin policies `short` and
/// `adaptive` unless its `prepared_budget` says otherwise, so that the two
/// compare at the same cost: about twice what the `current` policy sent a GPSR
/// command on average, and above what it sent nine commands in ten.
const PREPARED_PER_TASK: usize = 12;

/// Trees a task is taken to run before any task has finished in this process.
const TREES_PER_TASK: f64 = 4.0;

/// Least planner wait, in seconds, a request must be expected to save for the
/// `adaptive` margin policy to send it.
const MIN_SAVING_S: f64 = 0.5;

/// Least estimated failure rate of a step's capability for that failure to be
/// prepared for. A branch costs a request and a slot whether it is used or not,
/// so below one use in ten it mostly delays the requests prepared ahead.
const MIN_FAILURE_RATE: f64 = 0.1;

/// The `reasoning_effort` a prepared-reply request asks for, unless the task's
/// `prepared_effort` names another ("" for the provider's default). A reply is
/// of use only if it is written before its tree ends, and thinking took about
/// half of the 15 s a success reply needed; what a hastier reply gets wrong is
/// still held to the real outcome before it is used.
const PREPARED_EFFORT: &str = "low";

/// How long a decision-model question waits before it is sent a second time.
/// The hosted model answers most questions in about a second but some only
/// after five or more, unpredictably; the second copy usually comes back first.
const HEDGE: Duration = Duration::from_secs(1);

/// Times a prepared reply's move may already have come back the same this
/// turn (a search for one label empty, or any other call with the same
/// arguments and the same result) for the reply still to be used. A reply
/// written before the results cannot tell that it is repeating itself, while
/// the planner, seeing them, stopped after one empty search for a named object
/// about a third of the time.
const VAIN_TRIES: usize = 2;

/// How long things have taken in this Pilot process, which decides whether a
/// reply can be prepared before a tree ends.
#[derive(Default)]
struct Timings {
    /// The longest successful call of each capability, by the name a reply calls it.
    calls: HashMap<String, Duration>,
    /// What the calls Pilot has seen took and how often they failed, kept across restarts.
    experience: Experience,
    /// About how long a request takes before its reply text begins.
    first_text: Option<Duration>,
    /// About how long a prepared reply takes to write in full.
    reply: Option<Duration>,
    /// How long recent prepared replies took from their request to their last
    /// word, waiting for a request slot included.
    writes: std::collections::VecDeque<Duration>,
    /// About how long a round takes from its start to its first step when its
    /// own request, not a prepared reply, serves it.
    answered: Option<Duration>,
}

impl Timings {
    /// How long a prepared reply takes to write: with margin scheduling the
    /// 90th percentile of recent requests, waiting for a slot included, since a
    /// reply that comes too late is no use; otherwise the smoothed time once a
    /// slot is held.
    fn write_time(&self, margin: bool) -> Option<Duration> {
        match margin {
            true => quantile(&self.writes, 0.9).or(self.reply),
            false => self.reply,
        }
    }

    /// The median write time of a prepared reply, which the `adaptive` policy
    /// weighs expected savings by.
    fn typical_write(&self) -> Option<Duration> {
        quantile(&self.writes, 0.5).or(self.reply)
    }

    /// Keep `took`, how long a prepared reply took to write, or at least took.
    fn wrote(&mut self, took: Duration) {
        if self.writes.len() == WRITES_KEPT {
            self.writes.pop_front();
        }
        self.writes.push_back(took);
    }

    /// `run`, what a tree's steps are expected to take, scaled by the share of
    /// it recent trees ran.
    fn calibrated(&self, run: Option<Duration>) -> Option<Duration> {
        let share = self.experience.run_share().unwrap_or(1.0);
        run.map(|run| run.mul_f64(share))
    }

    /// How long `steps`, each a capability and its arguments, are expected to
    /// run from `from`, and where they leave the robot: from experience, or
    /// without it from each capability's longest call this process, which knows
    /// nothing of where the robot goes.
    fn expected(
        &self,
        steps: &[(String, Value)],
        from: Option<(f64, f64)>,
        experienced: bool,
    ) -> (Option<Duration>, Option<(f64, f64)>) {
        if experienced {
            let steps = steps
                .iter()
                .map(|(capability, args)| (capability.as_str(), args));
            return self.experience.estimate(steps, from);
        }
        let longest = steps
            .iter()
            .map(|(capability, _)| self.calls.get(capability));
        (longest.sum(), None)
    }
}

/// The `q` quantile of `times`, once there are three.
fn quantile(times: &std::collections::VecDeque<Duration>, q: f64) -> Option<Duration> {
    let mut seen: Vec<Duration> = times.iter().copied().collect();
    seen.sort();
    let rank = (seen.len() as f64 * q).ceil() as usize;
    (seen.len() >= 3).then(|| seen[rank.max(1) - 1])
}

static TIMINGS: LazyLock<Mutex<Timings>> = LazyLock::new(|| {
    Mutex::new(Timings {
        experience: Experience::load(&experience_path()),
        ..Default::default()
    })
});

/// Where Pilot keeps its experience between runs.
fn experience_path() -> std::path::PathBuf {
    crate::transcript::sessions_root().join("experience.json")
}

fn timings() -> std::sync::MutexGuard<'static, Timings> {
    TIMINGS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The name a reply calls this capability by.
fn called(call: &CapabilityCall) -> String {
    format!(
        "{}.{}",
        call.provider_id,
        crate::discovery::llm_name(&call.contract_id)
    )
}

/// Record that this call succeeded after `time` with `output`; [`finished`],
/// which every ended call reaches, keeps the experience it adds to.
pub(crate) fn took(call: &CapabilityCall, time: Duration, output: &str) {
    let mut timings = timings();
    let name = called(call);
    let longest = timings.calls.entry(name.clone()).or_default();
    *longest = time.max(*longest);
    timings.experience.record(&name, time, output);
}

/// Record that this call ended, and whether it failed, and keep the experience.
pub(crate) fn finished(call: &CapabilityCall, failed: bool) {
    keep(|experience| experience.finished(&called(call), failed));
}

/// Record that a round's own request led to its first step `took` after the
/// round began, what a prepared reply has to beat.
pub(crate) fn answered(took: Duration) {
    let mut timings = timings();
    timings.answered = Some(
        timings
            .answered
            .map_or(took, |old| old.mul_f64(0.7) + took.mul_f64(0.3)),
    );
}

/// Record that the read set watched a tree to its end, and whether it stopped
/// it, and keep the experience.
pub(crate) fn watched(stopped: bool) {
    keep(|experience| experience.watched(stopped));
}

/// Add to the experience with `add` and save it.
fn keep(add: impl FnOnce(&mut Experience)) {
    let saved = {
        let mut timings = timings();
        add(&mut timings.experience);
        timings.experience.saved()
    };
    let path = experience_path();
    if let Err(error) = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&path, saved))
    {
        warn!(
            "[pilot/segue] experience not saved to {}: {error}",
            path.display()
        );
    }
}

/// The robot's position as the state view's Scene context gives it.
pub(crate) fn located(scene: &Value) {
    let state = &scene["state"];
    if state["pose_known"] == true
        && let (Some(x), Some(y)) = (state["x"].as_f64(), state["y"].as_f64())
    {
        timings().experience.locate((x, y));
    }
}

/// What a stop of a tree could be about: the objects of `objects`, Scene's by
/// region, that its steps' arguments `args` name by id or class, and the goals
/// its navigations, by op_id, head for.
fn relied_on<'a>(
    args: &str,
    navigations: impl Iterator<Item = &'a str>,
    objects: &Value,
) -> Vec<String> {
    let regions = objects.as_object().into_iter().flatten();
    let mut relied: Vec<String> = regions
        .flat_map(|(region, listed)| {
            let listed = listed.as_array().into_iter().flatten();
            listed.filter_map(move |object| {
                let (id, label) = (object["id"].as_str()?, object["label"].as_str()?);
                (names(args, id) || names(args, label))
                    .then(|| format!("{id} ({label} in {region})"))
            })
        })
        .collect();
    relied.extend(navigations.map(|op_id| format!("the goal step op_id={op_id} navigates to")));
    relied
}

/// A plan's calls as capability and arguments, in node order.
fn plan_steps(plan: &Plan) -> Vec<(String, Value)> {
    calls(plan)
        .map(|(_, call)| {
            let args = serde_json::from_str(&call.args_json).unwrap_or_default();
            (called(call), args)
        })
        .collect()
}

/// A reply tree's `do` nodes as capability and arguments, in the order given.
fn reply_steps(nodes: Vec<&Value>) -> Vec<(String, Value)> {
    nodes
        .into_iter()
        .map(|node| {
            (
                node["cap"].as_str().unwrap_or("").to_string(),
                node["args"].clone(),
            )
        })
        .collect()
}

/// What stands for an image among the step results the decision model reads.
const IMAGE_NOT_SHOWN: &str = "[image, not shown]";

/// What a prepared reply asks for instead of a plan when it cannot be written
/// without the real outputs. It must fit the reply schema, which providers enforce.
const NEEDS_RESULTS: &str = "NEEDS_RESULTS";

/// Thresholds picked for the local Qwen3.5-9B decision model at a 2% target
/// error rate, on the Segue offline calibration set plus the questions it was
/// asked in the M3 runs and their counterfactuals. A task sets its own with
/// `tau_choice` / `tau_done` in `context_json`.
pub(crate) const TAU_CHOICE: f64 = 0.9411;
const TAU_DONE: f64 = 0.834;

/// The questions, worded as in the calibration set the thresholds come from.
const CHOICE: &str = "The plan prepared a next move for each situation below. Using only the \
                      step results in State, which situation is what actually happened? If none \
                      of them clearly matches, pick the last option.";
const NONE_OF_THEM: &str = "以上情况都不符合，或者从结果里看不出是哪一种";
const DONE: &str = "Do the step results in State support every claim in the final reply, and \
                    does that reply finish everything the task asked for?";
const FITS: &str = "The plan was about to search for searched_for. Does any object in \
                    newly_listed plainly fit what the task asks to find or act on, so that \
                    searching elsewhere is unnecessary?";

/// The command is taken to be right about where its people and objects are, so a
/// prepared reply never looks for them, or acts on a stand-in, anywhere else:
/// not finding them where the command says is for the planning request, which
/// sees the results, to judge.
const NAMED_PLACES: &str = "Take the command to be right about where its people and objects are: \
     where it names a room or a piece of furniture for one of them, a reply looks for that person \
     or object only there, from another viewpoint if a look found nothing, and never acts on a \
     person or object elsewhere in its place. ";

/// What margin scheduling adds to a prepared-reply request: a reply is of use
/// only if it is written before its tree ends, its write time grows with its
/// length, and only its first situation is prepared beyond.
const BRIEF: &str = "Put the likeliest situation first. Write each RTDL node's description in a \
                     few words and each reply's `content` in one sentence, since Pilot uses a \
                     prepared reply only if it is written before the plan ends. ";

/// What the short form asks of a prepared reply: the likeliest situation only,
/// with its complete reply, so that it is written before the plan ends. Fewer
/// steps would not shorten it as much, and would leave the rest of the task to
/// another round.
const SHORT: &str = "Give exactly one situation, the likeliest. Its `when` names every fact its \
                     reply's steps rely on, such as which object, who receives it and where that \
                     person is, or which place, so that each can be checked against the outputs. \
                     Its reply is the complete reply for that situation, with each RTDL node's \
                     description in a few words and `content` in one sentence. ";

const CHOOSE_IN_REPLY: &str = "Where the next step acts on an object that Scene's object list \
     may show although these steps' outputs do not name it, for example because a search by a \
     category such as \"fruit\" finds nothing under that word, write {\"choose\": \"<what the \
     object must be>\"} in place of its id, with the same text wherever the same object is meant: \
     Pilot puts in the id of the listed object the decision model finds fits, among those in the \
     rooms the command names if it names any, and does not use the reply if none does. ";

/// What a task's `inline_next` asks of the round's own reply: the situations its
/// tree's success could show, each with its reply, written before the tree, as
/// the success reply prepared while a tree runs is asked for (see [`hypothesis`]).
pub(crate) fn inline_next_guidance() -> String {
    format!(
        "Before `rtdl`, give `next`: what you would do once this tree has succeeded, so that \
         Pilot need not ask you again then. List one or two situations that its steps' outputs \
         could show and that call for different next moves, the likeliest first. When the tree \
         runs long enough for its outputs to vary, first the bold one: what the outputs most \
         likely show, with a reply that carries the task as far from there as one tree can; then \
         the careful one: the outputs show otherwise, or too little to act on, with a reply that \
         still moves the task forward without relying on them: acting on an object the \
         environment state already lists that fits the task and is in the place the command \
         names, if it names one and there is such an object; else looking again in that place \
         from another viewpoint; else, if the command names no place, searching the next likely \
         place. Neither reply may give the task up or report that it cannot be done. Reporting \
         the task done is the bold course when this tree's success completes it. If the next \
         move is the same whatever the outputs show, give one situation with `when` empty. \
         Each situation is {{\"when\": ..., \"reply\": ...}}: `when` says in one sentence what \
         the outputs would show, resting only on what they say as text, never on what an image \
         shows; `reply` is the complete reply you would give once those outputs are reported, in \
         this reply's form without `next`. In a reply, refer to an output of one of this tree's \
         steps as {{\"var\": \"<that step's bind>\", \"path\": [\"<field>\"]}}, using the \
         `bind` you give the step in `rtdl`, and decide with `if`. Beyond what a situation's \
         `when` says, do not assume any output value, and do not state one in its reply's \
         `content`. Write each node's description in a few words and each reply's `content` in \
         one sentence. {NAMED_PLACES}{CHOOSE_IN_REPLY}A fast decision model picks the situation \
         the real outputs show, and Pilot uses its reply instead of asking you; if none clearly \
         matches, you are asked as usual. Give `next` empty if this reply dispatches no tree or \
         what follows needs to see the outputs first.\n"
    )
}

const CHOOSE: &str = "The robot is about to act on the object that looking_for describes, for \
                      the task. Which listed object is it? If none of them plainly is, pick the \
                      last option.";

const NONE_FITS: &str = "None of these objects plainly is what looking_for describes.";

/// Least p(yes) that a newly listed object fits the task for a prepared search
/// to be set aside: setting one aside costs a planning request, while searching
/// elsewhere for what is already listed costs a trip, so a doubt sets it aside.
/// Not calibrated; each answer is logged as a `decide` record.
const NEW_FITS: f64 = 0.3;

/// Whether a decision model is configured.
pub(crate) fn decision_model() -> bool {
    DECISION_MODEL.is_some()
}

/// The decision model, if `TYPESAFE_BASE_URL` names one.
static DECISION_MODEL: LazyLock<Option<DecisionModel>> = LazyLock::new(DecisionModel::from_env);

/// A TypeSafe `/v1/systemone` endpoint: it answers a question about a state
/// with probabilities, in a fraction of a planning request's time.
struct DecisionModel {
    /// Client reused across questions.
    http: reqwest::Client,
    /// The systemone endpoint (`TYPESAFE_BASE_URL`).
    url: String,
    /// Model name sent with every question (`TYPESAFE_MODEL`).
    model: String,
    /// Bearer key (`TYPESAFE_API_KEY`); never logged.
    key: Option<String>,
}

impl DecisionModel {
    fn from_env() -> Option<Self> {
        let var = |name| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        Some(Self {
            http: reqwest::Client::new(),
            url: var("TYPESAFE_BASE_URL")?,
            model: var("TYPESAFE_MODEL").unwrap_or_else(|| "jev-latest".into()),
            key: var("TYPESAFE_API_KEY"),
        })
    }

    /// Ask one question about `state` and return its answer object. Unanswered
    /// after [`HEDGE`], the question is sent again and the first answer taken.
    async fn ask(&self, state: &Value, question: &Value) -> Result<Value> {
        let body = json!({"model": self.model, "state": state, "questions": {"q": question}});
        let mut first = Box::pin(self.post(&body));
        let racing = match tokio::time::timeout(HEDGE, &mut first).await {
            Ok(Ok(answer)) => return Ok(answer),
            Ok(Err(_)) => {
                tokio::time::sleep(Duration::from_millis(75)).await;
                vec![Box::pin(self.post(&body))]
            }
            Err(_) => vec![first, Box::pin(self.post(&body))],
        };
        let (answer, _) = futures_util::future::select_ok(racing).await?;
        Ok(answer)
    }

    /// One request for the question in `body`. Retries once after a short delay
    /// on immediate transport/connect errors (e.g. stale keep-alive socket),
    /// never retrying timeouts or HTTP error responses.
    async fn post(&self, body: &Value) -> Result<Value> {
        let build = || {
            let mut request = self
                .http
                .post(&self.url)
                .timeout(Duration::from_secs(5))
                .json(body);
            if let Some(key) = &self.key {
                request = request.bearer_auth(key);
            }
            request
        };
        let response = match build().send().await {
            Ok(resp) => resp,
            Err(err) if is_transient_send_error(&err) => {
                tokio::time::sleep(Duration::from_millis(75)).await;
                build().send().await?
            }
            Err(err) => return Err(err.into()),
        };
        let mut answer: Value = response.error_for_status()?.json().await?;
        Ok(answer["answers"]["q"].take())
    }
}

fn is_transient_send_error(err: &reqwest::Error) -> bool {
    !err.is_timeout() && (err.is_connect() || err.is_request())
}

/// How a tree ended, in the terms a prepared reply was written for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// The tree's root succeeded.
    Succeeded,
    /// The step with this op_id failed after every earlier step succeeded.
    Failed(String),
    /// Pilot stopped the tree because what it was written from changed: an
    /// object or person it relies on is gone, or a goal is no longer clear.
    Stopped,
}

impl Outcome {
    fn label(&self) -> String {
        match self {
            Self::Succeeded => "succeeded".into(),
            Self::Failed(op_id) => format!("failed:{op_id}"),
            Self::Stopped => "stopped".into(),
        }
    }
}

/// One background request and the outcome it assumed.
pub(crate) struct Branch {
    /// The outcome the reply was written for.
    outcome: Outcome,
    /// The reply once generated, or once settled by [`Speculation::settle`];
    /// otherwise why there is none.
    reply: JoinHandle<Result<Prepared, String>>,
    /// What was prepared ahead for the tree the resolved reply dispatches.
    next: Option<Box<Ahead>>,
    /// The objects Scene knew, by region, in the state the reply was written
    /// from: a reply that names one relies on it being there.
    objects: Arc<Value>,
}

/// A prepared reply and what was prepared beyond it.
struct Prepared {
    /// The reply as written, or once settled, the one reply to use.
    text: String,
    /// For each reply in `text`, in order, what was prepared ahead for the
    /// tree it dispatches.
    next: Vec<Option<Ahead>>,
    /// What the steps of the tree this reply follows returned when they were
    /// run ahead, in step order, if the reply was written from that.
    read: Option<Vec<Value>>,
}

/// What lets Pilot run a prepared tree of read-only calls before its turn.
pub(crate) struct Reader {
    /// The catalog a reply's capability names resolve against.
    pub(crate) targets: CapabilityTargetMap,
    /// Executor's entry for the plans Pilot runs for itself.
    pub(crate) graph: RobonixSystemExecutorExecuteClient<Channel>,
}

/// Replies being prepared for a tree that is not dispatched yet.
struct Ahead {
    /// That tree's steps in order: the op_id the requests named each by, and
    /// the capability it calls.
    steps: Vec<(String, String)>,
    /// The requests: for the tree's success, if it is expected to end before a
    /// reply could be written while it runs, and for the failure of each step
    /// likely to fail that early.
    branches: Vec<Branch>,
    /// When the requests were sent.
    started: Instant,
    /// Wakes the requests waiting until they are due, once the tree is dispatched.
    go: tokio::sync::watch::Sender<bool>,
}

impl Drop for Branch {
    fn drop(&mut self) {
        self.reply.abort();
    }
}

impl Branch {
    /// Wait for the reply, or why there is none.
    async fn reply(&mut self) -> Result<Prepared, String> {
        (&mut self.reply)
            .await
            .unwrap_or_else(|_| Err("request failed".into()))
    }

    /// Whether the reply is settled, so waiting for it costs nothing.
    pub(crate) fn is_settled(&self) -> bool {
        self.reply.is_finished()
    }

    /// The objects Scene knew, by region, when the reply was written.
    pub(crate) fn objects(&self) -> &Value {
        &self.objects
    }

    /// The settled reply to use in place of the planning request, or why there
    /// is none. `dry_run` admits it against the live catalog without dispatching it.
    pub(crate) async fn resolve(
        &mut self,
        mut dry_run: RtdlIncrementalParser,
    ) -> Result<String, String> {
        let Prepared {
            text: reply,
            mut next,
            ..
        } = self.reply().await?;
        match dry_run.push(&reply).and_then(|()| dry_run.finish()) {
            Ok((_, None)) => {
                self.next = next.pop().flatten().map(Box::new);
                Ok(reply)
            }
            Ok((_, Some(_))) => Err("reply is a plan-control op".into()),
            Err(error) => Err(format!("reply rejected: {error:#}")),
        }
    }
}

/// Task-memory guidance that strengthens D3 speculative branch budgeting,
/// hypothesis prompts (success and failure/stop), and `{"choose": ...}` resolution.
#[derive(Clone, Debug, Default)]
pub(crate) struct D3MemoryGuidance {
    /// Per-op_id failure-rate floor derived from `(contract, place)` memory risk.
    pub(crate) op_failure_floors: HashMap<String, f64>,
    /// Read-set stop-rate floor for this tree's rooms/places.
    pub(crate) stop_rate_floor: f64,
    /// Compact hint appended to `Outcome::Succeeded` D3 hypothesis user message.
    pub(crate) success_hint: Option<String>,
    /// Compact hint appended to `Outcome::Failed(_)` / `Outcome::Stopped` messages.
    pub(crate) failure_hint: Option<String>,
    /// Verified concrete labels per normalized category word (e.g. `"food" -> "cornflakes"`)
    /// for narrowing multi-sibling `{"choose": ...}` queries while still verifying via T1.
    pub(crate) category_priors: HashMap<String, String>,
}

/// Replies prepared for the planning round that one running tree's report will start.
pub(crate) struct Speculation {
    /// The tree the replies were written for.
    pub(crate) plan_id: String,
    /// Steps a failure hypothesis can name, in execution order, as node index
    /// and op_id: those for which "this step failed" fixes what else ran.
    steps: Vec<(u32, String)>,
    /// The tree's nodes by index, to name and describe the steps it reports.
    nodes: Vec<RtdlNode>,
    /// Requests not yet taken, one per outcome.
    branches: Vec<Branch>,
    /// User messages the task table held at the start; a steer adds one, and
    /// a reply prepared before it would ignore it.
    pub(crate) messages_seen: usize,
    /// How the tree ended, once its completion arrived; `None` inside when the
    /// ending matches no outcome a reply could be written for.
    ended: Option<Option<Outcome>>,
    /// Raw outputs of the tree's succeeded steps by op_id, which a prepared
    /// reply reads as `{"var": "<op_id>"}`.
    outputs: HashMap<String, String>,
    /// The tree's finished steps as the decision model reads them.
    report: Vec<Value>,
    /// The user's words for the task, as the decision model reads them.
    task: String,
    /// Least confidence the decision model must give a situation prepared for a
    /// failure for its reply to be used.
    tau_choice: f64,
    /// The same for a situation prepared for success: its choices are between
    /// what the outputs show and are right more often at the same confidence.
    /// The task's `tau_success`, else `tau_choice`.
    tau_success: f64,
    /// Least probability the decision model must give that a reply which
    /// dispatches nothing is supported by the results and finishes the task.
    tau_done: f64,
    /// When the requests were sent.
    started: Instant,
    /// For a speculation prepared ahead, the tree's steps as its request named
    /// them, until [`Speculation::adopt`] meets the tree.
    ahead: Vec<(String, String)>,
    /// Op_ids that requests prepared ahead used for steps not dispatched yet,
    /// with the op_ids those steps got.
    renames: Vec<(String, String)>,
    /// The task's read-only capabilities, by the name after the provider's.
    reads: Arc<HashSet<String>>,
    /// Whether a reply naming an object that has since moved is cut or
    /// dropped, rather than only logged; the task's `read_set`, on by default.
    read_set: bool,
    /// What changed, as Pilot told the planner, once the read set stopped the tree.
    stop: Option<Vec<String>>,
    /// For a speculation prepared ahead, what wakes its requests that wait
    /// until they are due once its tree is dispatched.
    go: Option<tokio::sync::watch::Sender<bool>>,
    /// Where its success reply was asked for after the tree task memory
    /// serves next ([`crate::task_memory::Foresight`]), the op_ids that tree's
    /// steps had in the kept run, standing for those they will get; empty
    /// otherwise. Such a reply is not settled for this tree but handed on
    /// to that one ([`Speculation::follow_memory`]).
    foresight: Vec<String>,
    /// Whether it was handed on to the tree task memory serves, which it
    /// meets whatever its calls ([`Speculation::adopt`]): memory checks its
    /// own trees.
    follows_memory: bool,
    /// What the tree's steps were expected to take, with margin scheduling.
    expected: Option<Duration>,
    /// When the tree was dispatched.
    dispatched: Instant,
    /// Whether the success reply was asked in the short form, whose write time
    /// a reply the round's own request beat says nothing about.
    short: bool,
    /// Whether to decide on the success reply while the tree's last steps
    /// still run, once those only act: the task's `decide_early`, on by default.
    decide_early: bool,
    /// The success reply once decided on early.
    early: Option<Early>,
    /// What this tree's steps that have succeeded so far returned, by node index.
    succeeded: HashMap<u32, CapabilityCallResult>,
    /// Whether the reply settled when the tree ended is the success reply
    /// decided on early.
    early_taken: bool,
    /// Whether the success reply turned out unusable when taken out to decide
    /// on early, so it is not tried again for this tree.
    early_off: bool,
    /// Verified concrete category priors from task memory for narrowing `{"choose": ...}`.
    category_priors: Arc<HashMap<String, String>>,
}

/// The success reply decided on before its tree ended.
struct Early {
    /// The reply as written, with its situations.
    reply: Prepared,
    /// The objects Scene listed when it was written.
    then: Arc<Value>,
    /// The steps reported to the decision model as succeeded though still
    /// running, by node index: its answer stands only if each of them succeeds.
    assumed: Vec<u32>,
    /// The decision model being asked, until it answers.
    asking: Option<AbortOnDropHandle<Result<(usize, String), String>>>,
    /// Its answer: the situation's index and that situation's reply, or why none.
    answer: Option<Result<(usize, String), String>>,
}

impl Early {
    /// The decision model's answer, once it has given one.
    fn answer(&mut self) -> Option<&Result<(usize, String), String>> {
        if let Some(asking) = self.asking.as_mut().filter(|asking| asking.is_finished())
            // A finished task's output may still wait on the polling task's budget.
            && let Some(done) = tokio::task::unconstrained(asking).now_or_never()
        {
            self.answer = Some(done.unwrap_or_else(|_| Err("request failed".into())));
            self.asking = None;
        }
        self.answer.as_ref()
    }
}

/// What a step that only acts (navigate, pick, place, speak) returns once it
/// succeeds, which says no more than its arguments; `None` for any other step,
/// whose output may decide what comes next. Deciding early reports a step still
/// running as this. An argument bound only as the tree runs is not known yet.
fn acted(node: &RtdlNode) -> Option<CapabilityCallResult> {
    let call = node.call.as_ref()?;
    let args: Value = serde_json::from_str(&call.args_json).unwrap_or_default();
    let known = |arg: &Value| match arg.as_object() {
        Some(object) if crate::expression::is_reference(object) => Value::Null,
        _ => arg.clone(),
    };
    let output = match call.contract_id.as_str() {
        "robonix/service/navigation/navigate" => {
            json!({"known": true, "state": "SUCCEEDED", "detail": "succeeded"})
        }
        "robonix/skill/manipulation/pick" => json!({"object": known(&args["object"])}),
        "robonix/skill/manipulation/place" => json!({"target": known(&args["target"])}),
        "robonix/service/speech/speak" => json!({"ok": true}),
        _ => return None,
    };
    Some(CapabilityCallResult {
        output: output.to_string(),
        ..Default::default()
    })
}

/// A step as the decision model reads it: what it called and how it ended,
/// `succeeded` with what `leaf` returned, or failed with its error.
fn report_step(node: &RtdlNode, succeeded: bool, leaf: &CapabilityCallResult) -> Value {
    let parse = |text: &str| serde_json::from_str(text).unwrap_or_else(|_| Value::from(text));
    let call = node.call.clone().unwrap_or_default();
    let mut step = json!({
        "op": node.op_id,
        "capability": call.contract_id,
        "args": parse(&call.args_json),
    });
    if succeeded {
        step["status"] = "succeeded".into();
        // The decision model reads text only, and one image's base64
        // alone exceeds its input limit.
        step["output"] = if crate::history::is_image_output(&leaf.output) {
            IMAGE_NOT_SHOWN.into()
        } else {
            parse(&leaf.output)
        };
    } else {
        step["status"] = "failed".into();
        step["error"] = if leaf.error.is_empty() {
            leaf.output.clone()
        } else {
            leaf.error.clone()
        }
        .into();
    }
    step
}

/// The `do` steps of a tree whose failure fixes what else ran, as node index and
/// op_id in the order they run: those reached from the root through sequences
/// and the branches of an `if`, up to the first node of another kind, whose
/// steps may fail without ending the tree or run in no fixed order.
fn steps_in_order(plan: &Plan) -> Vec<(u32, String)> {
    fn walk(plan: &Plan, index: u32, steps: &mut Vec<(u32, String)>) -> bool {
        let Some(node) = plan.nodes.get(index as usize) else {
            return false;
        };
        match node.node_kind {
            RTDL_DO => {
                steps.push((index, node.op_id.clone()));
                true
            }
            RTDL_SEQUENCE | RTDL_IF => node.children.iter().all(|&child| walk(plan, child, steps)),
            _ => false,
        }
    }
    let mut steps = Vec::new();
    walk(plan, 0, &mut steps);
    steps
}

/// The steps whose failure to prepare for, most likely first, as op_id and the
/// estimated failure rate of the capability each calls: with `budget`, those
/// failing at least `MIN_FAILURE_RATE` of the time; without it, every step in
/// order. At most one branch fewer than `MAX_BRANCHES`, leaving one for success.
fn failures_to_prepare(
    timings: &Timings,
    plan: &Plan,
    steps: &[(u32, String)],
    budget: bool,
    op_floors: &HashMap<String, f64>,
) -> Vec<(String, f64)> {
    let mut failures: Vec<(String, f64)> = steps
        .iter()
        .map(|(index, op_id)| {
            let call = plan.nodes[*index as usize].call.as_ref();
            let global = call.map_or(1.0, |call| timings.experience.failure_rate(&called(call)));
            let rate = global.max(op_floors.get(op_id).copied().unwrap_or(0.0));
            (op_id.clone(), rate)
        })
        .filter(|(_, rate)| !budget || *rate >= MIN_FAILURE_RATE)
        .collect();
    if budget {
        failures.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    failures.truncate(MAX_BRANCHES - 1);
    failures
}

/// How margin scheduling shares the planner among the replies a tree's
/// outcomes may need, the task's `margin_policy`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Policy {
    /// Skip a tree expected to end before a reply could be written; prepare
    /// failures and stops past a fixed rate.
    Current,
    /// Always prepare success in the short form at once; failures and stops as
    /// `Current` does, on trees it would not skip.
    Short,
    /// Prepare each outcome by the planner wait its reply is expected to save,
    /// asked short when a full reply could not be written before it is needed.
    Adaptive,
}

impl Policy {
    fn of(context: &Value) -> Self {
        match context["margin_policy"].as_str() {
            Some("short") => Self::Short,
            Some("adaptive") => Self::Adaptive,
            _ => Self::Current,
        }
    }
}

/// How much of a reply a prepared request asks for.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Length {
    /// Up to three situations, each with a complete reply.
    Full,
    /// Fewer situations, likeliest first, with short descriptions.
    Brief,
    /// One situation, the likeliest, whose `when` names every fact its
    /// complete reply relies on.
    Short,
}

impl Length {
    fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Brief => "brief",
            Self::Short => "short",
        }
    }
}

/// What the running task has spent of its prepared-request budget.
#[derive(Default)]
struct Spending {
    /// The task, by id.
    task: String,
    /// Prepared requests it has sent.
    spent: usize,
    /// Trees it has started speculating on.
    trees: usize,
    /// Trees per task over the tasks this process finished, as a running mean
    /// with the count it is over.
    per_task: Option<(f64, u32)>,
}

static SPENDING: LazyLock<Mutex<Spending>> = LazyLock::new(Default::default);

fn spending() -> std::sync::MutexGuard<'static, Spending> {
    SPENDING.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Spending {
    /// Move on to `task` if it is a new one, folding the last one's trees into
    /// the mean.
    fn of(&mut self, task: &str) -> &mut Self {
        if self.task != task {
            if !self.task.is_empty() {
                let trees = self.trees as f64;
                self.per_task = Some(match self.per_task {
                    Some((mean, n)) => ((mean * f64::from(n) + trees) / f64::from(n + 1), n + 1),
                    None => (trees, 1),
                });
            }
            self.task = task.to_string();
            (self.spent, self.trees) = (0, 0);
        }
        self
    }

    /// How many requests to hold back for the success replies of the trees
    /// the task is expected to run after the one starting now.
    fn reserve(&self) -> usize {
        let expected = self.per_task.map_or(TREES_PER_TASK, |(mean, _)| mean);
        (expected - self.trees as f64).ceil().max(0.0) as usize
    }
}

/// Take up to `wanted` of `task`'s `cap` prepared requests, beyond the `keep`
/// held back, and return how many it got.
fn spend(task: &str, wanted: usize, cap: usize, keep: usize) -> usize {
    let mut spending = spending();
    let spending = spending.of(task);
    let got = wanted.min(cap.saturating_sub(spending.spent + keep));
    spending.spent += got;
    got
}

/// The outcomes worth a request, best first, with the planner wait, in seconds,
/// its reply is expected to save: its probability times how much sooner than
/// the round's own request (`own` after the tree ends, `left` from now) a reply
/// taking `write` would be ready.
fn allocate(
    candidates: Vec<(Outcome, f64)>,
    left: Duration,
    own: Duration,
    write: Duration,
) -> Vec<(Outcome, f64)> {
    let sooner = (left + own).saturating_sub(write).min(own).as_secs_f64();
    let mut chosen: Vec<(Outcome, f64)> = candidates
        .into_iter()
        .map(|(outcome, p)| (outcome, p * sooner))
        .filter(|(_, saving)| *saving >= MIN_SAVING_S)
        .collect();
    chosen.sort_by(|a, b| b.1.total_cmp(&a.1));
    chosen.truncate(MAX_BRANCHES);
    chosen
}

/// A tree's capability calls, in node order.
fn calls(plan: &Plan) -> impl Iterator<Item = (&RtdlNode, &CapabilityCall)> {
    plan.nodes
        .iter()
        .filter(|node| node.node_kind == RTDL_DO)
        .filter_map(|node| Some((node, node.call.as_ref()?)))
}

impl Speculation {
    /// Send one request per outcome: success, then failure of each step in order.
    /// `prefix` is the request the next planning round would send, up to where
    /// the tree's results would go. `objects` are Scene's objects by region in
    /// the state `prefix` shows. `ahead` holds what was prepared for this tree
    /// before it was dispatched: its outcomes are not asked for again, and it is
    /// all there is if the tree is expected to end before a prepared reply
    /// could answer sooner than the next round's request. With `memory_follows`,
    /// a kept run's next reply covers the tree's success and only its other
    /// outcomes are asked for; with `foresight` as well, the success reply is
    /// asked for after the tree memory serves next, which the note describes.
    #[allow(clippy::too_many_arguments)] // Each is a different part of the round it is started from.
    pub(crate) fn start(
        vlm: &VlmClient,
        plan: &Plan,
        prefix: Vec<Message>,
        task: &Task,
        messages_seen: usize,
        idle_timeout: Duration,
        reader: Reader,
        objects: Value,
        ahead: Option<Self>,
        dispatched: Option<Instant>,
        memory_follows: bool,
        foresight: Option<crate::task_memory::Foresight>,
        memory_guidance: Option<D3MemoryGuidance>,
    ) -> Option<Self> {
        // A streamed tree's first step went out before its reply ended.
        let dispatched = dispatched.unwrap_or_else(Instant::now);
        let context: Value = serde_json::from_str(&task.context_json).unwrap_or_default();
        let experienced = context["experience"].as_bool().unwrap_or(true);
        let margin = context["margin"].as_bool().unwrap_or(true);
        let policy = if margin {
            Policy::of(&context)
        } else {
            Policy::Current
        };
        // Long unless it is known to end before one reply could be written.
        let long;
        // Where the robot will be once the tree ends, as far as is known.
        let end;
        // When the tree is expected to end, which replies prepared ahead are due by.
        let due;
        // What the tree's steps are expected to take, for how long trees run.
        let expected;
        // Whether the tree is expected to end before the round's own request,
        // sent then, would answer sooner than a reply asked now.
        let short_tree;
        // The time left until the tree ends, what the round's own request takes
        // to its first step, and what full and short replies take to write.
        let estimates;
        {
            let timings = timings();
            // A loop runs its body any number of times, so its calls' times bound nothing.
            let looped = plan
                .nodes
                .iter()
                .any(|node| matches!(node.node_kind, RTDL_REPEAT | RTDL_WHILE));
            let from = timings.experience.position();
            let run;
            (run, end) = timings.expected(&plan_steps(plan), from, experienced);
            let run = run.filter(|_| !looped);
            let write = timings.write_time(margin);
            long = run.zip(write).is_none_or(|(run, reply)| run >= reply);
            expected = run.filter(|_| margin);
            due = timings.calibrated(expected).map(|run| dispatched + run);
            short_tree = run
                .zip(timings.first_text)
                .zip(write)
                .is_some_and(|((run, first_text), reply)| run + first_text < reply);
            let left = due.map(|due| due.saturating_duration_since(Instant::now()));
            estimates = left
                .zip(timings.answered)
                .zip(timings.typical_write())
                .map(|((left, own), write)| (left, own, write));
            if let Some(run) = run
                && let (Some(first_text), Some(reply)) = (timings.first_text, write)
                && short_tree
                && policy == Policy::Current
            {
                info!(
                    "[pilot/segue] {}",
                    json!({
                        "event": "skip",
                        "plan_id": plan.plan_id,
                        "expected_ms": run.as_millis() as u64,
                        "first_text_ms": first_text.as_millis() as u64,
                        "reply_ms": reply.as_millis() as u64,
                    })
                );
                return ahead.map(|ahead| Self {
                    expected,
                    dispatched,
                    ..ahead
                });
            }
        }
        let guidance = memory_guidance.unwrap_or_default();
        let steps = steps_in_order(plan);
        let budget = context["branch_budget"].as_bool().unwrap_or(true);
        let failures = failures_to_prepare(
            &timings(),
            plan,
            &steps,
            budget,
            &guidance.op_failure_floors,
        );
        let listed = context["read_only"].as_array();
        let contracts = listed.into_iter().flatten().filter_map(Value::as_str);
        let reads: Arc<HashSet<String>> =
            Arc::new(contracts.map(crate::discovery::llm_name).collect());
        let read_set = context["read_set"].as_bool().unwrap_or(true);
        let mut endings: Vec<(Outcome, f64)> = failures
            .iter()
            .map(|(op_id, rate)| (Outcome::Failed(op_id.clone()), *rate))
            .collect();
        // A stop is prepared for as a failure is, by how often the read set has
        // stopped a tree it watched; only a tree with a step beyond reads is watched.
        let acts = calls(plan)
            .any(|(_, call)| !reads.contains(&crate::discovery::llm_name(&call.contract_id)));
        let stop_rate = timings()
            .experience
            .stop_rate()
            .max(guidance.stop_rate_floor);
        let stop_replies = read_set && context["stop_replies"].as_bool().unwrap_or(true);
        let stops = stop_replies && (!budget || stop_rate >= MIN_FAILURE_RATE);
        if stops && acts {
            endings.push((Outcome::Stopped, stop_rate));
            if budget {
                endings.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
            endings.truncate(MAX_BRANCHES - 1);
        }
        let prepared = |outcome: &Outcome| {
            let ahead = ahead.iter().flat_map(|ahead| &ahead.branches);
            ahead.into_iter().any(|branch| &branch.outcome == outcome)
        };
        let failure_rates: HashMap<String, f64> = endings
            .iter()
            .filter_map(|(outcome, rate)| match outcome {
                Outcome::Failed(op_id) => Some((op_id.clone(), *rate)),
                _ => None,
            })
            .collect();
        let length = if margin { Length::Brief } else { Length::Full };
        // What each outcome's reply is expected to save, under the adaptive policy.
        let mut savings = serde_json::Map::new();
        let mut outcomes: Vec<(Outcome, Length)> = match (policy, estimates) {
            (Policy::Adaptive, Some((left, own, write))) => {
                // A step fails only if every step before it succeeded; a stop
                // comes at its own rate, and success has what is left.
                let timings = timings();
                let mut reached = 1.0;
                let mut candidates: Vec<(Outcome, f64)> = steps
                    .iter()
                    .filter_map(|(index, op_id)| {
                        let call = plan.nodes[*index as usize].call.as_ref()?;
                        let rate = timings.experience.failure_rate(&called(call)).max(
                            guidance
                                .op_failure_floors
                                .get(op_id)
                                .copied()
                                .unwrap_or(0.0),
                        );
                        let failed = reached * rate;
                        reached *= 1.0 - rate;
                        Some((Outcome::Failed(op_id.clone()), failed))
                    })
                    .collect();
                let stop = if stop_replies && acts { stop_rate } else { 0.0 };
                if stop > 0.0 {
                    candidates.push((Outcome::Stopped, stop));
                }
                candidates.insert(0, (Outcome::Succeeded, reached * (1.0 - stop)));
                let chosen = allocate(candidates, left, own, write);
                for (outcome, saving) in &chosen {
                    savings.insert(outcome.label(), json!((saving * 10.0).round() / 10.0));
                }
                chosen
                    .into_iter()
                    .map(|(outcome, _)| (outcome, length))
                    .collect()
            }
            // Until it can weigh savings, success in full, whose write times it learns.
            (Policy::Adaptive, None) => vec![(Outcome::Succeeded, length)],
            (Policy::Current, _) => std::iter::once(Outcome::Succeeded)
                .chain(endings.into_iter().map(|(outcome, _)| outcome))
                .map(|outcome| (outcome, length))
                .collect(),
            // Failures and stops only on a tree long enough to write them.
            _ => std::iter::once((Outcome::Succeeded, Length::Short))
                .chain(
                    endings
                        .into_iter()
                        .filter(|_| !short_tree)
                        .map(|(outcome, _)| (outcome, length)),
                )
                .collect(),
        };
        outcomes.retain(|(outcome, _)| {
            !prepared(outcome)
                && !(memory_follows && foresight.is_none() && *outcome == Outcome::Succeeded)
        });
        // A budget caps a task's prepared requests; the adaptive policy spends
        // past its best request only what the trees still expected leave over.
        let cap = context["prepared_budget"]
            .as_u64()
            .map(|cap| cap as usize)
            .or((policy != Policy::Current).then_some(PREPARED_PER_TASK));
        let (keep, budget_left) = match cap {
            Some(cap) => {
                let mut spending = spending();
                let spending = spending.of(&task.task_id);
                spending.trees += 1;
                let keep = match policy {
                    Policy::Adaptive => spending.reserve(),
                    _ => 0,
                };
                (keep, Some(cap.saturating_sub(spending.spent)))
            }
            None => (0, None),
        };
        if let Some(cap) = cap {
            let best = spend(&task.task_id, outcomes.len().min(1), cap, 0);
            let rest = spend(&task.task_id, outcomes.len().saturating_sub(1), cap, keep);
            outcomes.truncate(best + rest);
        }
        let short = outcomes.contains(&(Outcome::Succeeded, Length::Short));
        // Only a decision model reading the real results can choose between situations.
        let situations = DECISION_MODEL.is_some();
        let effort = context["prepared_effort"]
            .as_str()
            .unwrap_or(PREPARED_EFFORT);
        let request = Arc::new(Request {
            vlm: vlm.clone().with_reasoning_effort(effort),
            shape: if situations {
                ReplyShape::Situations
            } else {
                ReplyShape::RtdlEnvelope
            },
            plan_id: plan.plan_id.clone(),
            idle_timeout,
            reads: reads.clone(),
            reader,
            experienced,
            margin,
            stops,
            objects: Arc::new(objects),
            budget: cap.map(|cap| (task.task_id.clone(), cap, keep)),
        });
        let tau =
            |key: &str, default: f64| context.get(key).and_then(Value::as_f64).unwrap_or(default);
        let (tau_choice, tau_done) = (tau("tau_choice", TAU_CHOICE), tau("tau_done", TAU_DONE));
        let tau_success = tau("tau_success", tau_choice);
        // Further along the success path only once its own reply can be ready in time.
        // Whether a failure's or a stop's reply may prepare one tree further, the
        // task's `lookahead_branches`.
        let branches_ahead = context["lookahead_branches"].as_bool().unwrap_or(false);
        let lookahead = match policy {
            Policy::Current => context["lookahead"].as_u64().unwrap_or(LOOKAHEAD),
            Policy::Short => 1,
            Policy::Adaptive if short => 1,
            Policy::Adaptive => LOOKAHEAD,
        };
        let tree = format!(
            "RTDL plan {} ({:?})",
            plan.plan_id, plan.nodes[0].description
        );
        let listed: String = plan
            .nodes
            .iter()
            .filter(|node| node.node_kind == RTDL_DO)
            .map(|node| format!("\n- op_id={}: {}", node.op_id, node.description))
            .collect();
        // A stop's request names what the tree relies on, so that its situations
        // can name what changed as Pilot's note will.
        let args: String = calls(plan)
            .map(|(_, call)| call.args_json.as_str())
            .collect();
        let navigations = calls(plan)
            .filter(|(_, call)| call.contract_id.ends_with("/navigate"))
            .map(|(node, _)| node.op_id.as_str());
        let relied = format!(
            "{listed}\nIt relies on: {}.",
            relied_on(&args, navigations, &request.objects).join("; ")
        );
        let started = Instant::now();
        let mut branches = outcomes
            .iter()
            .map(|(outcome, length)| {
                let outcome = outcome.clone();
                let mut messages = prefix.clone();
                let steps = match outcome {
                    Outcome::Stopped => &relied,
                    _ => &listed,
                };
                let mut asked =
                    hypothesis(&tree, steps, &outcome, situations, false, long, *length);
                let after_memory = foresight.as_ref().filter(|_| outcome == Outcome::Succeeded);
                if let Some(foresight) = after_memory {
                    asked.push_str("\n\n");
                    asked.push_str(&foresight.note);
                }
                match &outcome {
                    Outcome::Succeeded => {
                        if let Some(hint) = &guidance.success_hint {
                            asked.push_str("\n\n");
                            asked.push_str(hint);
                        }
                    }
                    Outcome::Failed(_) | Outcome::Stopped => {
                        if let Some(hint) = &guidance.failure_hint {
                            asked.push_str("\n\n");
                            asked.push_str(hint);
                        }
                    }
                }
                messages.push(Message::user(&asked));
                // Failures are rare, so only the success path is prepared further
                // along, unless a failure's or stop's reply may be too: one tree,
                // asked as soon as that reply is written, since a failure or stop
                // comes before the tree's expected end. A reply for after memory's
                // tree is the one tree prepared.
                let (ahead, due) = match outcome {
                    Outcome::Succeeded if after_memory.is_some() => (0, None),
                    Outcome::Succeeded => (lookahead.saturating_sub(1), due),
                    _ if branches_ahead => (1, None),
                    _ => (0, due),
                };
                let reply = tokio::spawn(prepare(
                    request.clone(),
                    messages,
                    outcome.label(),
                    *length,
                    ahead,
                    end,
                    None,
                    due,
                ));
                Branch {
                    outcome,
                    reply,
                    next: None,
                    objects: request.objects.clone(),
                }
            })
            .collect::<Vec<_>>();
        // What was prepared ahead comes with the outputs its replies may name
        // and the op_ids they made up for this tree's steps.
        let (outputs, renames, held) = match ahead {
            Some(ahead) => (ahead.outputs, ahead.renames, ahead.branches),
            None => Default::default(),
        };
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "start",
                "plan_id": plan.plan_id,
                "branches": branches.iter().map(|b| b.outcome.label()).collect::<Vec<_>>(),
                "prepared_ahead": held.iter().map(|b| b.outcome.label()).collect::<Vec<_>>(),
                "failure_rates": failure_rates,
                "decision_model": DECISION_MODEL.as_ref().map(|m| &m.model),
                "tau_choice": tau_choice,
                "tau_success": tau_success,
                "tau_done": tau_done,
                "lookahead": lookahead,
                "foresight": foresight.as_ref().map(|f| &f.op_ids),
                "policy": format!("{policy:?}").to_lowercase(),
                "lengths": outcomes
                    .iter()
                    .map(|(outcome, length)| (outcome.label(), json!(length.label())))
                    .collect::<serde_json::Map<_, _>>(),
                "savings_s": savings,
                "budget_left": budget_left,
                "held_back": keep,
                "estimates_ms": estimates.map(|(left, own, write)| json!({
                    "left": left.as_millis() as u64, "own": own.as_millis() as u64,
                    "write": write.as_millis() as u64,
                })),
                "memory_guidance": {
                    "op_floors": guidance.op_failure_floors.len(),
                    "stop_floor": guidance.stop_rate_floor,
                    "has_success_hint": guidance.success_hint.is_some(),
                    "has_failure_hint": guidance.failure_hint.is_some(),
                    "category_priors": guidance.category_priors.len(),
                },
            })
        );
        branches.extend(held);
        Some(Self {
            plan_id: plan.plan_id.clone(),
            steps,
            nodes: plan.nodes.clone(),
            branches,
            messages_seen,
            ended: None,
            outputs,
            report: Vec::new(),
            task: task.text.clone(),
            tau_choice,
            tau_success,
            tau_done,
            started,
            ahead: Vec::new(),
            renames,
            reads,
            read_set,
            stop: None,
            go: None,
            // A success reply for after memory's tree is not decided on with this one.
            decide_early: context["decide_early"].as_bool().unwrap_or(true) && foresight.is_none(),
            foresight: foresight.map(|f| f.op_ids).unwrap_or_default(),
            follows_memory: false,
            expected,
            dispatched,
            short,
            early: None,
            succeeded: HashMap::new(),
            early_taken: false,
            early_off: false,
            category_priors: Arc::new(guidance.category_priors),
        })
    }

    /// The situations a round's own reply wrote in `next` for the success of
    /// the tree it dispatched (a task's `inline_next`), held as that success's
    /// prepared reply. Nothing is asked while the tree runs: they were written
    /// before it started, so no planning overlaps its execution. Settled as a
    /// prepared reply is, by the rules and the decision model, once it ends.
    pub(crate) fn inline(
        plan: &Plan,
        task: &Task,
        messages_seen: usize,
        next: &Value,
        objects: Value,
        dispatched: Option<Instant>,
    ) -> Option<Self> {
        // Only a decision model reading the real results can choose between situations.
        DECISION_MODEL.as_ref()?;
        let situations = inline_situations(plan, next)?;
        let context: Value = serde_json::from_str(&task.context_json).unwrap_or_default();
        let tau =
            |key: &str, default: f64| context.get(key).and_then(Value::as_f64).unwrap_or(default);
        let (tau_choice, tau_done) = (tau("tau_choice", TAU_CHOICE), tau("tau_done", TAU_DONE));
        let tau_success = tau("tau_success", tau_choice);
        let listed = context["read_only"].as_array();
        let contracts = listed.into_iter().flatten().filter_map(Value::as_str);
        let reads: Arc<HashSet<String>> =
            Arc::new(contracts.map(crate::discovery::llm_name).collect());
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "start",
                "plan_id": plan.plan_id,
                "inline": true,
                "branches": ["succeeded"],
                "situations": situations.len(),
                "decision_model": DECISION_MODEL.as_ref().map(|m| &m.model),
                "tau_choice": tau_choice,
                "tau_success": tau_success,
                "tau_done": tau_done,
            })
        );
        let text = json!({"situations": situations}).to_string();
        Some(Self {
            plan_id: plan.plan_id.clone(),
            steps: steps_in_order(plan),
            nodes: plan.nodes.clone(),
            branches: vec![Branch {
                outcome: Outcome::Succeeded,
                reply: tokio::spawn(std::future::ready(Ok(Prepared {
                    text,
                    next: Vec::new(),
                    read: None,
                }))),
                next: None,
                objects: Arc::new(objects),
            }],
            messages_seen,
            ended: None,
            outputs: HashMap::new(),
            report: Vec::new(),
            task: task.text.clone(),
            tau_choice,
            tau_success,
            tau_done,
            started: Instant::now(),
            ahead: Vec::new(),
            renames: Vec::new(),
            reads,
            read_set: context["read_set"].as_bool().unwrap_or(true),
            stop: None,
            go: None,
            expected: None,
            dispatched: dispatched.unwrap_or_else(Instant::now),
            short: false,
            // Deciding while the tree runs would overlap planning with it.
            decide_early: false,
            foresight: Vec::new(),
            follows_memory: false,
            early: None,
            succeeded: HashMap::new(),
            early_taken: false,
            early_off: false,
            category_priors: std::sync::Arc::new(HashMap::new()),
        })
    }

    /// Whether a reply is held for the tree's success.
    /// Whether its success reply was asked for after the tree task memory
    /// serves next, so that it stands only if memory serves one.
    pub(crate) fn foresees(&self) -> bool {
        !self.foresight.is_empty()
    }

    /// Hand the success reply asked for after the tree task memory serves
    /// next (`succeeded`, this tree's success branch, not settled) on to that
    /// tree, which it meets when dispatched and is settled on once it ends.
    pub(crate) fn follow_memory(mut self, succeeded: Branch) -> Option<Self> {
        if self.foresight.is_empty() || succeeded.outcome != Outcome::Succeeded {
            self.discard("task memory used");
            return None;
        }
        for branch in std::mem::take(&mut self.branches) {
            branch.reply.abort();
        }
        info!(
            "[pilot/segue] {}",
            json!({"event": "follow_memory", "plan_id": self.plan_id, "steps": self.foresight})
        );
        let ahead = std::mem::take(&mut self.foresight)
            .into_iter()
            .map(|op_id| (op_id, String::new()))
            .collect();
        Some(Self {
            plan_id: String::new(),
            branches: vec![succeeded],
            ended: None,
            report: Vec::new(),
            ahead,
            follows_memory: true,
            expected: None,
            stop: None,
            early: None,
            succeeded: HashMap::new(),
            early_taken: false,
            early_off: false,
            ..self
        })
    }

    pub(crate) fn awaits_success(&self) -> bool {
        let mut outcomes = self.branches.iter().map(|branch| &branch.outcome);
        outcomes.any(|outcome| *outcome == Outcome::Succeeded)
    }

    /// Whether `guidance` flags a speculable high-risk failure step in this tree
    /// that an adopted lookahead speculation has not prepared yet.
    pub(crate) fn missing_risky_failure(&self, guidance: &D3MemoryGuidance) -> bool {
        guidance.op_failure_floors.keys().any(|op_id| {
            self.steps.iter().any(|(_, step_op)| step_op == op_id)
                && !self
                    .branches
                    .iter()
                    .any(|b| matches!(&b.outcome, Outcome::Failed(f) if f == op_id))
        })
    }

    /// Meet the tree a speculation prepared ahead was written for. `None` if
    /// `plan` is not that tree, or a user message arrived since.
    pub(crate) fn adopt(mut self, plan: &Plan, messages: usize) -> Option<Self> {
        self.plan_id = plan.plan_id.clone();
        let met: Vec<(String, String)> = calls(plan)
            .map(|(node, call)| (node.op_id.clone(), called(call)))
            .collect();
        let other = |(a, b): (&(String, String), &(String, String))| a.1 != b.1;
        if met.len() != self.ahead.len()
            || !self.follows_memory && met.iter().zip(&self.ahead).any(other)
        {
            self.discard("not the tree prepared for");
            return None;
        }
        if messages != self.messages_seen {
            self.discard("user message arrived");
            return None;
        }
        if let Some(go) = &self.go {
            go.send_replace(true);
        }
        self.dispatched = Instant::now();
        let made_up = self.ahead.drain(..).map(|(op_id, _)| op_id);
        self.renames
            .extend(made_up.zip(met.into_iter().map(|(op_id, _)| op_id)));
        for branch in &mut self.branches {
            if let Outcome::Failed(op_id) = &mut branch.outcome
                && let Some((_, real)) = self.renames.iter().find(|(made_up, _)| made_up == op_id)
            {
                *op_id = real.clone();
            }
        }
        self.steps = steps_in_order(plan);
        self.nodes = plan.nodes.clone();
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "start",
                "plan_id": self.plan_id,
                "branches": self.branches.iter().map(|b| b.outcome.label()).collect::<Vec<_>>(),
                "ahead_ms": self.started.elapsed().as_millis() as u64,
                "ready": self.branches.iter().all(|b| b.reply.is_finished()),
            })
        );
        Some(self)
    }

    /// Drop the reply prepared for the failure of a step that has succeeded,
    /// which frees its request for one prepared ahead.
    pub(crate) fn progressed(&mut self, plan_id: &str, node: &RtdlNodeState) {
        if plan_id == self.plan_id
            && node.state == RtdlNodeStateEnum::Succeeded as u32
            && let Some(step) = self.nodes.get(node.node_index as usize)
        {
            let failed = Outcome::Failed(step.op_id.clone());
            self.branches.retain(|branch| branch.outcome != failed);
            let leaf = node.leaf_result.clone().unwrap_or_default();
            self.succeeded.insert(node.node_index, leaf);
        }
    }

    /// What lets the questions checking the success reply decided on early be
    /// asked before the tree ends: once the decision model has picked that
    /// reply's situation.
    pub(crate) fn early_check(&mut self) -> Option<EarlyCheck> {
        let (plan_id, task, tau_choice, category_priors) = (
            self.plan_id.clone(),
            self.task.clone(),
            self.tau_choice,
            self.category_priors.clone(),
        );
        let early = self.early.as_mut()?;
        let then = early.then.clone();
        let Some(Ok((_, reply))) = early.answer() else {
            return None;
        };
        Some(EarlyCheck {
            plan_id,
            task,
            tau_choice,
            reply: reply.clone(),
            then,
            category_priors,
        })
    }

    /// Whether the success reply may yet be decided on early.
    pub(crate) fn may_decide_early(&self) -> bool {
        self.decide_early
            && !self.early_off
            && self.early.is_none()
            && self.ended.is_none()
            && DECISION_MODEL.is_some()
    }

    /// Decide on the success reply now if every step the tree has left only acts
    /// and the reply is written: the decision model, asked while those steps run
    /// on the steps so far with them reported as succeeded, answers before the
    /// tree ends, and [`Speculation::settle`] takes that answer if each of them
    /// does succeed. `turn_steps` are the steps of the turn's earlier trees.
    pub(crate) fn decide_early(&mut self, turn_steps: &[Value]) {
        if !self.may_decide_early() {
            return;
        }
        let Some(left) = only_acting_left(&self.steps, &self.nodes, &self.succeeded) else {
            return;
        };
        let Some(branch) = self
            .branches
            .iter_mut()
            .find(|branch| branch.outcome == Outcome::Succeeded && branch.reply.is_finished())
        else {
            return;
        };
        // A finished handle's output is taken once; whatever it was, one stands in its place.
        let mut written = std::mem::replace(
            &mut branch.reply,
            tokio::spawn(async { Err("decided early".to_string()) }),
        );
        let prepared = match tokio::task::unconstrained(&mut written).now_or_never() {
            Some(Ok(Ok(prepared))) => prepared,
            None => {
                // Not handed over yet under the polling task's budget: next time.
                branch.reply = written;
                return;
            }
            Some(other) => {
                let why = match other {
                    Ok(Err(why)) => why,
                    _ => "request failed".to_string(),
                };
                branch.reply = tokio::spawn(async { Err(why) });
                self.early_off = true;
                return;
            }
        };
        let then = branch.objects.clone();
        let mut assumed = Vec::new();
        let mut steps = turn_steps.to_vec();
        for (index, _) in &self.steps {
            let Some(node) = self.nodes.get(*index as usize) else {
                continue;
            };
            let leaf = match self.succeeded.get(index) {
                Some(leaf) => leaf.clone(),
                None => {
                    assumed.push(*index);
                    acted(node).unwrap_or_default()
                }
            };
            steps.push(report_step(node, true, &leaf));
        }
        let state = json!({"task": self.task, "steps": steps});
        let (plan_id, taus) = (self.plan_id.clone(), (self.tau_success, self.tau_done));
        let (renames, reads) = (self.renames.clone(), self.reads.clone());
        info!(
            "[pilot/segue] {}",
            json!({"event": "decide_early", "plan_id": plan_id, "steps_left": left})
        );
        let text = prepared.text.clone();
        let asking = tokio::spawn(async move {
            let (reply, index) =
                pick_reply(&text, &state, &plan_id, taus, &renames, &reads, None).await?;
            Ok((index, reply))
        });
        self.early = Some(Early {
            reply: prepared,
            then,
            assumed,
            asking: Some(AbortOnDropHandle::new(asking)),
            answer: None,
        });
    }

    /// Record how the tree ended, from its completion.
    pub(crate) fn ended(
        &mut self,
        plan_id: &str,
        results: &[RtdlNodeState],
        any_failed: bool,
        canceled: bool,
    ) {
        if plan_id != self.plan_id {
            return;
        }
        let succeeded = RtdlNodeStateEnum::Succeeded as u32;
        let failed = |s: u32| {
            s == RtdlNodeStateEnum::Failed as u32 || s == RtdlNodeStateEnum::Timeout as u32
        };
        let mut leaves: Vec<(&RtdlNodeState, &RtdlNode)> = results
            .iter()
            .filter_map(|r| {
                let node = self.nodes.get(r.node_index as usize)?;
                (node.node_kind == RTDL_DO).then_some((r, node))
            })
            .collect();
        leaves.sort_by_key(|(r, _)| r.node_index);
        for (r, _) in leaves.iter().filter(|(r, _)| r.state == succeeded) {
            let leaf = r.leaf_result.clone().unwrap_or_default();
            self.succeeded.insert(r.node_index, leaf);
        }
        // A speculation prepared ahead already holds the outputs of the trees before this one.
        self.outputs.extend(
            leaves
                .iter()
                .filter(|(r, _)| r.state == succeeded)
                .filter_map(|(r, node)| {
                    Some((node.op_id.clone(), r.leaf_result.as_ref()?.output.clone()))
                }),
        );
        self.report = leaves
            .iter()
            .filter(|(r, _)| r.state == succeeded || failed(r.state))
            .map(|(r, node)| {
                let leaf = r.leaf_result.clone().unwrap_or_default();
                report_step(node, r.state == succeeded, &leaf)
            })
            .collect();
        let state = |index: u32| {
            results
                .iter()
                .find(|r| r.node_index == index)
                .map(|r| r.state)
        };
        // A stop counts only for a cancellation; one whose cancel lost the race
        // to the tree's end is dropped with it.
        let stop = self.stop.take();
        let outcome = if canceled {
            // The decision model picks the situation by what Pilot found changed.
            stop.map(|changed| {
                self.report
                    .push(json!({"stopped_by": "Pilot", "changed": changed}));
                Outcome::Stopped
            })
        } else if !any_failed {
            Some(Outcome::Succeeded)
        } else {
            // A step in an `if` branch that was not taken reports nothing.
            self.steps
                .iter()
                .find(|(index, _)| state(*index).is_some_and(|state| state != succeeded))
                .filter(|(index, _)| state(*index).is_some_and(failed))
                .map(|(_, op_id)| Outcome::Failed(op_id.clone()))
        };
        if outcome == Some(Outcome::Succeeded)
            && let Some(expected) = self.expected.filter(|expected| !expected.is_zero())
        {
            let share = self.dispatched.elapsed().as_secs_f64() / expected.as_secs_f64();
            keep(|experience| experience.ran(share));
        }
        self.ended = Some(outcome);
    }

    /// The read set stopped the tree `plan_id` because of what `changed` says,
    /// which the cancellation's completion will report as [`Outcome::Stopped`].
    pub(crate) fn stopped(&mut self, plan_id: &str, changed: Vec<String>) {
        if plan_id == self.plan_id {
            self.stop = Some(changed);
        }
    }

    /// Take the branch written for the outcome the tree actually had.
    fn take_branch(&mut self) -> Result<Branch, &'static str> {
        let outcome = match &self.ended {
            None => return Err("tree has not ended"),
            Some(None) => return Err("outcome not speculated"),
            Some(Some(outcome)) => outcome,
        };
        let index = self
            .branches
            .iter()
            .position(|b| &b.outcome == outcome)
            .ok_or("outcome not speculated")?;
        Ok(self.branches.swap_remove(index))
    }

    /// Outputs of the tree's succeeded steps, for filling in the references that name them.
    pub(crate) fn outputs(&self) -> &HashMap<String, String> {
        &self.outputs
    }

    /// The tree's finished steps, as the decision model reads them.
    pub(crate) fn report(&self) -> &[Value] {
        &self.report
    }

    /// Whether the reply settled when the tree ended is the success reply
    /// decided on early, which a state view read while the tree's last steps
    /// ran may check.
    pub(crate) fn early_taken(&self) -> bool {
        self.early_taken
    }

    /// [`Speculation::settle`] on the turn's `earlier` steps and this tree's,
    /// unless a user message arrived since the replies were asked for (the
    /// task holds `messages` now) or other trees are `in_flight`: a reply was
    /// written for neither.
    pub(crate) fn settle_now(
        &mut self,
        messages: usize,
        in_flight: bool,
        earlier: &[Value],
    ) -> Result<Branch, &'static str> {
        if messages != self.messages_seen {
            return Err("user message arrived");
        }
        if in_flight {
            return Err("trees in flight");
        }
        let steps = earlier.iter().chain(&self.report).cloned().collect();
        self.settle(steps)
    }

    /// Take the branch for the outcome the tree actually had and settle its
    /// reply in the background, so the decision model answers while the round
    /// gathers its context. `steps` holds every step the turn has reported.
    fn settle(&mut self, steps: Vec<Value>) -> Result<Branch, &'static str> {
        let mut written = self.take_branch()?;
        if !self.foresight.is_empty() && written.outcome == Outcome::Succeeded {
            return Ok(written);
        }
        let (outcome, objects) = (written.outcome.clone(), written.objects.clone());
        let plan_id = self.plan_id.clone();
        // A stop's situations, like a success's, are matched to text that names
        // what happened: Pilot's note of what changed.
        let tau = match outcome {
            Outcome::Succeeded | Outcome::Stopped => self.tau_success,
            Outcome::Failed(_) => self.tau_choice,
        };
        let tau_done = self.tau_done;
        let renames = self.renames.clone();
        let (reads, own) = (self.reads.clone(), self.report.clone());
        let state = json!({"task": self.task, "steps": steps});
        // A success decided on early takes those answers if every step they
        // assumed to succeed did; otherwise, or refused, they are asked again on
        // what the steps returned.
        let early = self.early.take().filter(|_| outcome == Outcome::Succeeded);
        let ran = early
            .as_ref()
            .is_some_and(|early| stands(&early.assumed, &self.succeeded));
        self.early_taken = early.is_some();
        let reply = tokio::spawn(async move {
            let (prepared, decided) = match early {
                Some(mut early) => {
                    let answer = match early.asking.take() {
                        Some(asking) => asking
                            .await
                            .unwrap_or_else(|_| Err("request failed".into())),
                        None => early
                            .answer
                            .take()
                            .unwrap_or_else(|| Err("not asked".into())),
                    };
                    let why_not = match &answer {
                        Err(why) => Some(why.clone()),
                        Ok(_) if !ran => Some("a step assumed to succeed did not".to_string()),
                        Ok(_) => None,
                    };
                    info!(
                        "[pilot/segue] {}",
                        json!({"event": "decide_early", "plan_id": plan_id, "used": why_not.is_none(),
                               "why_not": why_not})
                    );
                    let decided = answer.ok().filter(|_| ran).map(|(index, _)| index);
                    (early.reply, decided)
                }
                None => (written.reply().await?, None),
            };
            if let Some(read) = &prepared.read {
                let now = own.iter().map(|step| &step["output"]);
                if read.len() != own.len() || !read.iter().zip(now).all(|(a, b)| same(a, b)) {
                    return Err("results differ from those read ahead".into());
                }
            }
            settle_reply(
                prepared,
                state,
                &plan_id,
                (tau, tau_done),
                &renames,
                &reads,
                decided,
            )
            .await
        });
        Ok(Branch {
            outcome,
            reply,
            next: None,
            objects,
        })
    }

    /// `reply` checked against `then`, the objects it was written from, which
    /// Scene now places as `objects` says. A tree that names an object which has
    /// since left its region, or Scene's list, is cut before the first of its
    /// top-level nodes that names one, and comes with a note saying so; with
    /// nothing left that acts, the reply is not used. With the task's
    /// `read_set` off, this only logs what it would do.
    pub(crate) async fn validate(
        &self,
        reply: String,
        then: &Value,
        objects: &Value,
        asked: Option<Checked>,
    ) -> Result<(String, Option<String>), String> {
        let mut envelope: Value =
            serde_json::from_str(&reply).map_err(|e| format!("reply rejected: {e}"))?;
        // Answers asked early stand for this reply against these objects only.
        let asked = asked.filter(|asked| asked.reply == reply && asked.answered());
        if asked.is_some() {
            info!(
                "[pilot/segue] {}",
                json!({"event": "decide_early", "plan_id": self.plan_id, "checks_reused": true})
            );
        }
        let (picks, new) = match asked {
            Some(checked) => checked.answers?,
            None => {
                let asker = (self.plan_id.as_str(), self.task.as_str(), self.tau_choice);
                check(
                    asker,
                    &envelope["rtdl"],
                    then,
                    objects,
                    &self.category_priors,
                )
                .await?
            }
        };
        let reply = match picks.is_empty() {
            true => reply,
            false => {
                fill(&mut envelope["rtdl"], &picks);
                envelope.to_string()
            }
        };
        // The objects the tree reaches through an earlier step's output count as named.
        let mut tree = resolved(&envelope["rtdl"], &self.outputs);
        let moved = moved(&tree, then, objects, &returned(&self.outputs));
        if moved.is_empty() && new.is_empty() {
            return Ok((reply, None));
        }
        let kept = match new.is_empty() {
            true => cut(&mut tree, &moved, &self.reads),
            false => None,
        };
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "read_set",
                "plan_id": self.plan_id,
                "moved": moved,
                "new": new,
                "kept": kept,
                "applied": self.read_set,
            })
        );
        if !self.read_set {
            return Ok((reply, None));
        }
        let mut changes: Vec<String> = moved.into_iter().map(|(_, change)| change).collect();
        if !new.is_empty() {
            changes.push(format!(
                "Scene lists objects its search did not know of ({})",
                new.join(", ")
            ));
        }
        let changes = changes.join("; ");
        envelope["rtdl"] = tree;
        match kept {
            None => Err(format!("read set changed: {changes}")),
            Some(kept) => Ok((
                envelope.to_string(),
                Some(format!(
                    "Pilot dispatched only the first {kept} top-level node(s) of the tree \
                     above: since it was written, {changes}. The rest did not run; plan it from \
                     the current environment."
                )),
            )),
        }
    }

    /// Log why the prepared replies go unused; dropping them aborts their requests.
    pub(crate) fn discard(self, reason: &str) {
        // A reply the round's own request beat took at least this long, which
        // the write-time estimate would miss if it counted finished replies only.
        if reason == "request answered first" && !self.short {
            timings().wrote(self.started.elapsed());
        }
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "discard",
                "plan_id": self.plan_id,
                "reason": reason,
                "outcome": self.ended.clone().flatten().map(|o| o.label()),
                "since_start_ms": self.started.elapsed().as_millis() as u64,
                "unfinished": self.branches.iter().filter(|b| !b.reply.is_finished()).count(),
            })
        );
    }

    /// Log that a prepared reply replaces this planning request, and hand on
    /// what was prepared ahead for the tree that reply dispatches.
    pub(crate) fn commit(self, branch: &mut Branch, waited: Duration) -> Option<Self> {
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "commit",
                "plan_id": self.plan_id,
                "outcome": branch.outcome.label(),
                "waited_ms": waited.as_millis() as u64,
                "since_start_ms": self.started.elapsed().as_millis() as u64,
                "unfinished": self.branches.iter().filter(|b| !b.reply.is_finished()).count(),
            })
        );
        let ahead = branch.next.take()?;
        Some(Self {
            plan_id: String::new(),
            steps: Vec::new(),
            nodes: Vec::new(),
            branches: ahead.branches,
            ended: None,
            report: Vec::new(),
            started: ahead.started,
            ahead: ahead.steps,
            go: Some(ahead.go),
            foresight: Vec::new(),
            follows_memory: false,
            expected: None,
            stop: None,
            early: None,
            succeeded: HashMap::new(),
            early_taken: false,
            early_off: false,
            ..self
        })
    }
}

/// The one reply to use of those `prepared` for an outcome, given the turn's
/// steps in `state` and, with a decision model, the situation it already
/// `decided` on early or else finds now; checked against what came back empty
/// or the same before. Or why there is none.
async fn settle_reply(
    prepared: Prepared,
    state: Value,
    plan_id: &str,
    taus: (f64, f64),
    renames: &[(String, String)],
    reads: &HashSet<String>,
    decided: Option<usize>,
) -> Result<Prepared, String> {
    let Prepared { text, mut next, .. } = prepared;
    let reply = match DECISION_MODEL.is_some() {
        true => {
            let (reply, index) =
                pick_reply(&text, &state, plan_id, taus, renames, reads, decided).await?;
            next = next.into_iter().skip(index).take(1).collect();
            reply
        }
        false => renamed(text, renames),
    };
    if needs_results(&reply) {
        return Err("reply needs results".into());
    }
    let envelope: Value =
        serde_json::from_str(&reply).map_err(|e| format!("reply rejected: {e}"))?;
    if searched_in_vain(&envelope["rtdl"], &state["steps"]) {
        return Err("searches again for what came back empty twice".into());
    }
    if repeated_in_vain(&envelope["rtdl"], &state["steps"], reads) {
        return Err("repeats a call that came back the same twice".into());
    }
    Ok(Prepared {
        text: reply,
        next,
        read: None,
    })
}

/// The reply, of those in `text`, for the situation the decision model finds in
/// `state` (or the one it `decided` on already), with its op_ids renamed, and
/// that situation's index. A reply that dispatches nothing and was not picked
/// among situations is used only if the decision model also finds that the
/// steps support it, unless that too was decided already.
async fn pick_reply(
    text: &str,
    state: &Value,
    plan_id: &str,
    (tau, tau_done): (f64, f64),
    renames: &[(String, String)],
    reads: &HashSet<String>,
    decided: Option<usize>,
) -> Result<(String, usize), String> {
    let (reply, index, picked) =
        situation(plan_id, text, state.clone(), tau, reads, decided).await?;
    let reply = renamed(reply, renames);
    if needs_results(&reply) {
        return Err("reply needs results".into());
    }
    let mut envelope: Value =
        serde_json::from_str(&reply).map_err(|e| format!("reply rejected: {e}"))?;
    // A situation's reply was written for the results the decision model just matched;
    // asking again whether the results support it only adds a second, noisier answer.
    if decided.is_none() && !picked && !dispatches(&envelope["rtdl"]) {
        let mut state = state.clone();
        state["final_reply"] = envelope["content"].take();
        let question = json!({"type": "noul", "instructions": DONE});
        decide(plan_id, state, question, |_| tau_done).await?;
    }
    Ok((reply, index))
}

/// For each of `wanted`, what a `{"choose": ...}` in a reply asks for, the id
/// of the object in `objects`, Scene's current list by region, that the
/// decision model picks; otherwise why the reply cannot be used.
/// When `want` names a category that task memory has verified to a concrete
/// Scene label (e.g. `"food" -> "cornflakes"`), narrow `criteria` to the best
/// matching candidate in `listed` plus `"none"` so T1 still validates the match
/// without splitting probability mass across competing category siblings.
fn narrow_choose_criteria(
    want: &str,
    listed: &[(String, String)],
    priors: &HashMap<String, String>,
) -> Option<serde_json::Map<String, Value>> {
    if priors.is_empty() || listed.len() <= 1 {
        return None;
    }
    let want_words = words(want);
    let mut pref_label: Option<&str> = None;
    for (cat, concrete) in priors {
        let cat_words = words(cat);
        if !cat_words.is_empty() && cat_words.is_subset(&want_words) {
            pref_label = Some(concrete.as_str());
            break;
        }
    }
    let pref = pref_label?;
    let pref_words = words(pref);
    let mut fresh_idx = None;
    let mut any_idx = None;
    for (idx, (_, listing)) in listed.iter().enumerate() {
        let label = listing.split(" in ").next().unwrap_or(listing);
        if words(label) == pref_words {
            any_idx = Some(idx);
            if !listing.contains("(on the saved map, not seen since)") {
                fresh_idx = Some(idx);
            }
        }
    }
    let chosen_idx = fresh_idx.or(any_idx)?;
    let mut narrowed = serde_json::Map::new();
    narrowed.insert(chosen_idx.to_string(), listed[chosen_idx].1.clone().into());
    narrowed.insert("none".into(), NONE_FITS.into());
    Some(narrowed)
}

pub(crate) async fn choose_objects(
    plan_id: &str,
    task: &str,
    tau: f64,
    wanted: &[String],
    objects: &Value,
) -> Result<HashMap<String, String>, String> {
    choose_objects_with_priors(plan_id, task, tau, wanted, objects, &HashMap::new()).await
}

async fn choose_objects_with_priors(
    plan_id: &str,
    task: &str,
    tau: f64,
    wanted: &[String],
    objects: &Value,
    priors: &HashMap<String, String>,
) -> Result<HashMap<String, String>, String> {
    if DECISION_MODEL.is_none() {
        return Err("no decision model to choose an object".into());
    }
    let rooms = named_rooms(task, objects);
    let regions = objects.as_object().into_iter().flatten();
    let regions = regions.filter(|(region, _)| rooms.is_empty() || rooms.contains(region));
    let listed: Vec<(String, String)> = regions
        .flat_map(|(region, listed)| {
            let listed = listed.as_array().into_iter().flatten();
            listed.filter_map(move |object| {
                let label = object["label"].as_str()?;
                let unseen = match object["restored"] == true {
                    true => " (on the saved map, not seen since)",
                    false => "",
                };
                Some((
                    object["id"].as_str()?.to_string(),
                    format!("{label} in {region}{unseen}"),
                ))
            })
        })
        .collect();
    let mut criteria: serde_json::Map<String, Value> = listed
        .iter()
        .enumerate()
        .map(|(index, (_, listing))| (index.to_string(), listing.clone().into()))
        .collect();
    criteria.insert("none".into(), NONE_FITS.into());
    let mut picks = HashMap::new();
    for want in wanted {
        let used_criteria =
            narrow_choose_criteria(want, &listed, priors).unwrap_or_else(|| criteria.clone());
        let state = json!({"task": task, "looking_for": want});
        let question = json!({"type": "choice", "instructions": CHOOSE, "criteria": used_criteria});
        let pick = decide(plan_id, state, question, |_| tau).await?;
        let (id, _) = pick
            .parse::<usize>()
            .ok()
            .and_then(|index| listed.get(index))
            .ok_or_else(|| format!("decision model picked unknown object {pick}"))?;
        picks.insert(want.clone(), id.clone());
    }
    Ok(picks)
}

/// Whether one of the `new` objects Scene lists ("<label> in <region>") fits
/// what `tree`'s search or the task looks for. A label that answers to every
/// word searched for, or whose words the search names in full, fits at once;
/// otherwise the decision model judges, and without one any new object counts.
async fn fits_new(plan_id: &str, task: &str, tree: &Value, new: &[String]) -> bool {
    let searched = searched_for(tree);
    let mut labels = new.iter().filter_map(|listed| listed.split(" in ").next());
    if labels.any(|label| searched.iter().any(|query| answers(label, query))) {
        return true;
    }
    if DECISION_MODEL.is_none() {
        return true;
    }
    let state = json!({"task": task, "searched_for": searched, "newly_listed": new});
    let question = json!({"type": "noul", "instructions": FITS});
    match decide(plan_id, state, question, |_| NEW_FITS).await {
        Ok(_) => true,
        // Below the threshold is a "no"; a model that does not answer counts as a "yes".
        Err(reason) => !reason.starts_with("decision model: "),
    }
}

/// The answers to the questions checking a reply against one list of Scene's
/// objects: which object each `{"choose": ...}` means, and which objects Scene
/// lists that the search the reply plans did not know of and that fit it.
#[derive(Clone)]
pub(crate) struct Checked {
    /// The reply the answers are for, as the round takes it.
    reply: String,
    /// The id picked for each `{"choose": ...}`, by what it asks for, and the
    /// objects listed since the reply was written that end its search; or the
    /// decision model's refusal, which stands as an answer too.
    answers: Result<(HashMap<String, String>, Vec<String>), String>,
}

impl Checked {
    /// Answers refusing the reply `{}`, for tests elsewhere.
    #[cfg(test)]
    pub(crate) fn refused_for_test() -> Self {
        Self {
            reply: "{}".into(),
            answers: Err("decision model: none p=0.900, tau=0.7286".into()),
        }
    }

    /// Whether the decision model answered, a refusal included; a model that
    /// did not answer leaves the questions to be asked again.
    pub(crate) fn answered(&self) -> bool {
        match &self.answers {
            Ok(_) => true,
            Err(why) => why.starts_with("decision model: "),
        }
    }
}

/// Ask the questions checking `rtdl`, a reply's tree written when Scene listed
/// `then`, against `objects`, Scene's list now.
async fn check(
    (plan_id, task, tau): (&str, &str, f64),
    rtdl: &Value,
    then: &Value,
    objects: &Value,
    priors: &HashMap<String, String>,
) -> Result<(HashMap<String, String>, Vec<String>), String> {
    let mut wanted = Vec::new();
    to_choose(rtdl, &mut wanted);
    let picks = match wanted.is_empty() {
        true => HashMap::new(),
        false => choose_objects_with_priors(plan_id, task, tau, &wanted, objects, priors).await?,
    };
    let mut tree = rtdl.clone();
    fill(&mut tree, &picks);
    // A search was planned for what Scene did not list then; once Scene lists an
    // object that fits what the task looks for, the reply is not used.
    let mut new = match searches(&tree) {
        true => listed_since(then, objects),
        false => Vec::new(),
    };
    if !new.is_empty() && !fits_new(plan_id, task, &tree, &new).await {
        new.clear();
    }
    Ok((picks, new))
}

/// The questions checking the success reply decided on early, to be asked
/// against a state view read while its tree's last steps run, so that the round
/// takes their answers with that view (see [`Speculation::validate`]).
pub(crate) struct EarlyCheck {
    /// The tree the reply follows.
    plan_id: String,
    /// The user's words for the task.
    task: String,
    /// Least confidence an object choice needs.
    tau_choice: f64,
    /// The reply the decision model picked.
    reply: String,
    /// The objects Scene listed when the reply was written.
    then: Arc<Value>,
    /// Verified concrete category priors from task memory.
    category_priors: Arc<HashMap<String, String>>,
}

impl EarlyCheck {
    /// The answers checking the reply against `objects`, Scene's list then.
    pub(crate) async fn ask(&self, objects: &Value) -> Result<Checked, String> {
        let envelope: Value =
            serde_json::from_str(&self.reply).map_err(|e| format!("reply rejected: {e}"))?;
        let asker = (self.plan_id.as_str(), self.task.as_str(), self.tau_choice);
        Ok(Checked {
            reply: self.reply.clone(),
            answers: check(
                asker,
                &envelope["rtdl"],
                &self.then,
                objects,
                &self.category_priors,
            )
            .await,
        })
    }
}

/// Whether an answer asked with the steps in `assumed` reported as succeeded
/// stands, given the steps that have `succeeded`: an `if` whose condition
/// failed skips steps, and the tree still succeeds.
fn stands(assumed: &[u32], succeeded: &HashMap<u32, CapabilityCallResult>) -> bool {
    assumed.iter().all(|index| succeeded.contains_key(index))
}

/// How many steps `steps` (a tree's, in order) has left, given those that have
/// `succeeded`, if every do step of `nodes` is among them and those left only
/// act; `None` otherwise, or with none left.
fn only_acting_left(
    steps: &[(u32, String)],
    nodes: &[RtdlNode],
    succeeded: &HashMap<u32, CapabilityCallResult>,
) -> Option<usize> {
    let calls = nodes
        .iter()
        .filter(|node| node.node_kind == RTDL_DO)
        .count();
    let left: Vec<u32> = steps
        .iter()
        .map(|(index, _)| *index)
        .filter(|index| !succeeded.contains_key(index))
        .collect();
    let acts = |index: &u32| nodes.get(*index as usize).and_then(acted).is_some();
    // With steps left on both sides of an `if`, one side will not run, and an
    // answer that assumes both succeed could never stand.
    let left_under = |root: u32| {
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            if left.contains(&index) {
                return true;
            }
            stack.extend(
                nodes
                    .get(index as usize)
                    .into_iter()
                    .flat_map(|n| n.children.clone()),
            );
        }
        false
    };
    let split = nodes.iter().any(|node| {
        node.node_kind == RTDL_IF
            && node.children.len() == 2
            && node.children.iter().all(|&child| left_under(child))
    });
    let fits = steps.len() == calls && !left.is_empty() && !split && left.iter().all(acts);
    fits.then_some(left.len())
}

/// `reply` with each op_id a request prepared ahead made up for a step
/// replaced by the op_id that step got.
fn renamed(mut reply: String, renames: &[(String, String)]) -> String {
    for (made_up, op_id) in renames {
        reply = reply.replace(&format!("\"{made_up}\""), &format!("\"{op_id}\""));
    }
    reply
}

/// The reply prepared for the situation the decision model finds in `state`
/// (or the one it `decided` on already), that situation's index, and whether
/// the model picked it: a lone situation
/// with an empty `when` was written for the whole outcome and needs no pick,
/// and so does a bare reply envelope, which some planners send instead of
/// listing situations.
async fn situation(
    plan_id: &str,
    reply: &str,
    state: Value,
    tau: f64,
    reads: &HashSet<String>,
    decided: Option<usize>,
) -> Result<(String, usize, bool), String> {
    let mut reply: Value = serde_json::from_str(reply).map_err(|e| format!("situations: {e}"))?;
    let keys: Vec<String> = reply
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, _)| k.clone())
        .collect();
    // Some planners nest the situations in the envelope's text instead.
    if reply.get("situations").is_none()
        && let Some(inner) = reply["content"]
            .as_str()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .filter(|inner| inner.get("situations").is_some())
    {
        reply = inner;
    }
    if reply.get("situations").is_none() && reply["rtdl"].is_object() {
        return Ok((reply.to_string(), 0, false));
    }
    let situations = reply
        .get_mut("situations")
        .and_then(Value::as_array_mut)
        .filter(|situations| !situations.is_empty())
        .ok_or_else(|| format!("situations: none given (keys {})", keys.join(", ")))?;
    if let [only] = situations.as_mut_slice()
        && only["when"]
            .as_str()
            .is_some_and(|when| when.trim().is_empty())
    {
        return Ok((only["reply"].take().to_string(), 0, false));
    }
    let mut criteria: serde_json::Map<String, Value> = situations
        .iter()
        .enumerate()
        .map(|(index, situation)| (index.to_string(), situation["when"].clone()))
        .collect();
    criteria.insert("none".into(), NONE_OF_THEM.into());
    let question = json!({"type": "choice", "instructions": CHOICE, "criteria": criteria});
    // A reply that only reads cannot do harm, so it needs no confidence.
    let free: Vec<bool> = situations
        .iter()
        .map(|situation| reads_only(&situation["reply"]["rtdl"], reads))
        .collect();
    let needed = |key: &str| match key.parse::<usize>().ok().and_then(|index| free.get(index)) {
        Some(true) => 0.0,
        _ => tau,
    };
    let pick = match decided {
        Some(index) => index.to_string(),
        None => decide(plan_id, state, question, needed).await?,
    };
    let (index, situation) = pick
        .parse::<usize>()
        .ok()
        .and_then(|index| Some((index, situations.get_mut(index)?)))
        .ok_or_else(|| format!("decision model picked unknown situation {pick}"))?;
    Ok((situation["reply"].take().to_string(), index, true))
}

/// Ask the decision model one question, log it as a `decide` event, and
/// return the option it picked if that is not "none" and has at least the
/// probability `tau` asks of that option. A yes/no question picks "yes" with
/// p(yes).
pub(crate) async fn decide(
    plan_id: &str,
    state: Value,
    question: Value,
    tau: impl Fn(&str) -> f64,
) -> Result<String, String> {
    let model = DECISION_MODEL.as_ref().ok_or("no decision model")?;
    let asked = Instant::now();
    let answer = model
        .ask(&state, &question)
        .await
        .map_err(|error| format!("decision model failed: {error:#}"));
    let pick = answer
        .as_ref()
        .ok()
        .and_then(|a| match a["type"].as_str()? {
            "noul" => Some(("yes", a["noul"].as_f64()?)),
            // Hosted models report a confidence rescaled by the option count; the
            // thresholds are calibrated on the probability itself.
            "choice" => {
                let key = a["choice"].as_str()?;
                Some((key, a["probabilities"][key].as_f64()?))
            }
            _ => None,
        });
    let accepted = pick
        .filter(|&(key, p)| key != "none" && p >= tau(key))
        .map(|(key, _)| key.to_string());
    info!(
        "[pilot/segue] {}",
        json!({
            "event": "decide",
            "plan_id": plan_id,
            "latency_ms": asked.elapsed().as_millis() as u64,
            "tau": pick.map(|(key, _)| tau(key)),
            "accept": accepted.is_some(),
            "answer": answer.as_ref().ok(),
            "error": answer.as_ref().err(),
            "state": state,
            "question": question,
        })
    );
    accepted.ok_or_else(|| match (&answer, pick) {
        (Err(error), _) => error.clone(),
        (Ok(_), None) => "decision model answer unreadable".into(),
        (Ok(_), Some((key, p))) => format!("decision model: {key} p={p:.3}, tau={}", tau(key)),
    })
}

/// Whether a prepared reply's RTDL tree dispatches any step.
fn dispatches(node: &Value) -> bool {
    !do_nodes(node).is_empty()
}

/// Each object's region in `objects`, as `state_context` lists them.
pub(crate) fn placed(objects: &Value) -> HashMap<&str, &str> {
    let regions = objects.as_object().into_iter().flatten();
    regions
        .flat_map(|(region, listed)| {
            let listed = listed.as_array().into_iter().flatten();
            listed.filter_map(move |object| Some((object["id"].as_str()?, region.as_str())))
        })
        .collect()
}

/// Whether an object labelled `label` answers a search for `query`, as Scene's
/// find matches them: it has every word searched for, or the search names
/// every word of its label.
fn answers(label: &str, query: &str) -> bool {
    let (label, query) = (words(label), words(query));
    !query.is_empty() && (query.is_subset(&label) || label.is_subset(&query))
}

/// The words of a label or a search, as Scene's find splits them.
fn words(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(String::from)
        .collect()
}

/// Whether a reply's tree searches Scene for objects.
fn searches(tree: &Value) -> bool {
    do_nodes(tree)
        .into_iter()
        .filter_map(|node| node["cap"].as_str())
        .any(|cap| cap.ends_with("scene_find"))
}

/// The labels a reply's tree searches Scene for, leaving out a search for everything.
fn searched_for(tree: &Value) -> Vec<&str> {
    do_nodes(tree)
        .into_iter()
        .filter(|node| {
            node["cap"]
                .as_str()
                .is_some_and(|cap| cap.ends_with("scene_find"))
        })
        .filter_map(|node| node["args"]["label"].as_str())
        .filter(|label| !label.trim().is_empty())
        .collect()
}

/// Whether `tree` searches for a label that at least [`VAIN_TRIES`] of the
/// turn's `steps`, as the decision model reads them, searched for and found nothing.
fn searched_in_vain(tree: &Value, steps: &Value) -> bool {
    let steps = steps.as_array().map(Vec::as_slice).unwrap_or_default();
    let empty = |label: &str| {
        let label = words(label);
        let vain = steps.iter().filter(|step| {
            step["capability"]
                .as_str()
                .is_some_and(|cap| cap.ends_with("/find"))
                && step["output"]["objects"]
                    .as_array()
                    .is_some_and(Vec::is_empty)
                && step["args"]["label"]
                    .as_str()
                    .is_some_and(|searched| words(searched) == label)
        });
        vain.count() >= VAIN_TRIES
    };
    searched_for(tree).into_iter().any(empty)
}

/// Whether `tree` makes a call that the turn's `steps`, as the decision model
/// reads them, have made with the same arguments at least [`VAIN_TRIES`] times,
/// the last of them with the same result. Calls of `reads` do not count, since a
/// lookup returns the same whenever it is asked the same, nor do images, which
/// are not compared.
fn repeated_in_vain(tree: &Value, steps: &Value, reads: &HashSet<String>) -> bool {
    let steps = steps.as_array().map(Vec::as_slice).unwrap_or_default();
    let repeats = |node: &Value| {
        let Some((_, name)) = node["cap"].as_str().and_then(|cap| cap.rsplit_once('.')) else {
            return false;
        };
        let made: Vec<&Value> = steps
            .iter()
            .filter(|step| {
                let contract = step["capability"].as_str().unwrap_or_default();
                crate::discovery::llm_name(contract) == name && step["args"] == node["args"]
            })
            .collect();
        let result = |step: &Value| (step["output"].clone(), step["error"].clone());
        !reads.contains(name)
            && made.len() >= VAIN_TRIES
            && made[made.len() - VAIN_TRIES..].windows(2).all(|pair| {
                pair[0]["output"] != IMAGE_NOT_SHOWN && result(pair[0]) == result(pair[1])
            })
    };
    do_nodes(tree).into_iter().any(repeats)
}

/// The rooms among `objects`' regions that `task` names, every word of each.
fn named_rooms<'a>(task: &str, objects: &'a Value) -> Vec<&'a String> {
    let said = words(task);
    let regions = objects.as_object().into_iter().flatten();
    regions
        .map(|(region, _)| region)
        .filter(|region| {
            let room = words(region);
            !room.is_empty() && room.is_subset(&said)
        })
        .collect()
}

/// Add to `wanted` what each `{"choose": "<what the object must be>"}` in `value` asks for, once each.
fn to_choose(value: &Value, wanted: &mut Vec<String>) {
    match value {
        Value::Object(fields) if fields.len() == 1 && fields.contains_key("choose") => {
            if let Some(want) = fields["choose"].as_str()
                && !wanted.iter().any(|w| w == want)
            {
                wanted.push(want.into());
            }
        }
        Value::Object(fields) => fields.values().for_each(|v| to_choose(v, wanted)),
        Value::Array(items) => items.iter().for_each(|v| to_choose(v, wanted)),
        _ => {}
    }
}

/// Replace each `{"choose": ...}` in `value` with the id `picks` holds for what it asks for.
fn fill(value: &mut Value, picks: &HashMap<String, String>) {
    let picked = match &*value {
        Value::Object(fields) if fields.len() == 1 => {
            let want = fields.get("choose").and_then(Value::as_str);
            want.and_then(|want| picks.get(want)).cloned()
        }
        _ => None,
    };
    match (picked, value) {
        (Some(id), value) => *value = id.into(),
        (None, Value::Object(fields)) => fields.values_mut().for_each(|v| fill(v, picks)),
        (None, Value::Array(items)) => items.iter_mut().for_each(|v| fill(v, picks)),
        _ => {}
    }
}

/// The objects `now` lists that `then` did not, as "<label> in <region>", by
/// label and region rather than id, since perception can give an object it sees
/// again a new id. Nothing when `then` lists none, since that state is unknown.
fn listed_since(then: &Value, now: &Value) -> Vec<String> {
    let listings = |objects: &Value| -> HashSet<(String, String)> {
        let regions = objects.as_object().into_iter().flatten();
        regions
            .flat_map(|(region, listed)| {
                let listed = listed.as_array().into_iter().flatten();
                listed.filter_map(move |object| {
                    Some((region.clone(), object["label"].as_str()?.to_string()))
                })
            })
            .collect()
    };
    let before = listings(then);
    if before.is_empty() {
        return Vec::new();
    }
    let mut new: Vec<String> = listings(now)
        .difference(&before)
        .map(|(region, label)| format!("{label} in {region}"))
        .collect();
    new.sort();
    new
}

/// The objects `tree` names that `then` placed, or that an earlier step
/// `returned` though `then` did not list them, and that `now` places in another
/// region or not at all, each with what changed. Nothing when `now` places no
/// object, since Scene's state is then unknown rather than changed.
fn moved(
    tree: &Value,
    then: &Value,
    now: &Value,
    returned: &HashSet<String>,
) -> Vec<(String, String)> {
    let (then, now) = (placed(then), placed(now));
    if now.is_empty() {
        return Vec::new();
    }
    let text = tree.to_string();
    let mut moved: Vec<(String, String)> = then
        .iter()
        .filter(|(id, _)| names(&text, id))
        .filter(|(id, region)| now.get(*id) != Some(*region))
        .map(|(id, region)| {
            let change = match now.get(id) {
                Some(now) => format!("{id} moved from {region} to {now}"),
                None => format!("{id}, in {region} then, is no longer among Scene's objects"),
            };
            (id.to_string(), change)
        })
        .collect();
    // Scene lists an object only once the robot has seen it, so a reply written
    // before a search often names what the search found, which it then relies on too.
    moved.extend(
        returned
            .iter()
            .filter(|id| !then.contains_key(id.as_str()) && !now.contains_key(id.as_str()))
            .filter(|id| names(&text, id))
            .map(|id| {
                let change = format!(
                    "{id}, which an earlier step found, is no longer among Scene's objects"
                );
                (id.clone(), change)
            }),
    );
    moved.sort();
    moved
}

/// `tree` with each `{"var": "<op_id>", "path": [...]}` naming a finished step
/// filled in from `outputs`, as the tree is filled in when it is dispatched,
/// unless the tree binds that name itself; a reference that does not resolve
/// stays as it is.
fn resolved(tree: &Value, outputs: &HashMap<String, String>) -> Value {
    fn resolve(value: &mut Value, outputs: &HashMap<String, String>, bound: &[&str]) {
        match value {
            Value::Object(fields) if crate::expression::is_reference(fields) => {
                let mut filled = value.clone();
                if crate::rtdl_stream::fill(&mut filled, outputs, bound).is_ok() {
                    *value = filled;
                }
            }
            Value::Object(fields) => fields.values_mut().for_each(|v| resolve(v, outputs, bound)),
            Value::Array(items) => items.iter_mut().for_each(|v| resolve(v, outputs, bound)),
            _ => {}
        }
    }
    let nodes = do_nodes(tree);
    let bound: Vec<&str> = nodes
        .iter()
        .filter_map(|node| node["bind"].as_str())
        .collect();
    let mut tree = tree.clone();
    resolve(&mut tree, outputs, &bound);
    tree
}

/// The situations in `next`, with each reply naming the outputs of `plan`'s
/// steps by op_id where it names them by bind, as Pilot fills in a prepared
/// reply's references; `None` if there are none.
fn inline_situations(plan: &Plan, next: &Value) -> Option<Vec<Value>> {
    let situations = next
        .as_array()
        .filter(|situations| !situations.is_empty())?;
    let binds: HashMap<&str, &str> = plan
        .nodes
        .iter()
        .filter(|node| node.node_kind == RTDL_DO && !node.bind.is_empty())
        .map(|node| (node.bind.as_str(), node.op_id.as_str()))
        .collect();
    let renamed = situations.iter().cloned().map(|mut situation| {
        by_op_id(&mut situation["reply"], &binds);
        situation
    });
    Some(renamed.collect())
}

/// Rename `{"var": "<bind>"}` references in `reply` to the op_id of the step of
/// the tree before it that `binds` gives that bind, unless the reply's own tree
/// binds the name too, where it means that step.
fn by_op_id(reply: &mut Value, binds: &HashMap<&str, &str>) {
    fn rename(value: &mut Value, binds: &HashMap<&str, &str>, own: &HashSet<String>) {
        match value {
            Value::Object(fields) if crate::expression::is_reference(fields) => {
                let op_id = fields
                    .get("var")
                    .and_then(Value::as_str)
                    .filter(|name| !own.contains(*name))
                    .and_then(|name| binds.get(name));
                if let Some(op_id) = op_id {
                    fields.insert("var".into(), json!(op_id));
                }
            }
            Value::Object(fields) => fields.values_mut().for_each(|v| rename(v, binds, own)),
            Value::Array(items) => items.iter_mut().for_each(|v| rename(v, binds, own)),
            _ => {}
        }
    }
    let own: HashSet<String> = do_nodes(&reply["rtdl"])
        .iter()
        .filter_map(|node| node["bind"].as_str().map(String::from))
        .collect();
    rename(reply, binds, &own);
}

/// The ids of the objects the finished steps in `outputs` returned: every
/// string `id` in their outputs, such as find's objects.
pub(crate) fn returned(outputs: &HashMap<String, String>) -> HashSet<String> {
    fn collect(value: &Value, ids: &mut HashSet<String>) {
        match value {
            Value::Object(fields) => {
                if let Some(id) = fields.get("id").and_then(Value::as_str) {
                    ids.insert(id.to_string());
                }
                fields.values().for_each(|v| collect(v, ids));
            }
            Value::Array(items) => items.iter().for_each(|v| collect(v, ids)),
            _ => {}
        }
    }
    let mut ids = HashSet::new();
    for output in outputs.values() {
        if let Ok(value) = serde_json::from_str::<Value>(output) {
            collect(&value, &mut ids);
        }
    }
    ids
}

/// Whether JSON `text` has `id` as a whole string value.
pub(crate) fn names(text: &str, id: &str) -> bool {
    text.contains(&format!("\"{id}\""))
}

/// Cut `tree`, a sequence, before its first top-level node that names an
/// object in `moved`, and return how many nodes are left. `None`, leaving
/// `tree` whole, unless what is left calls something outside `reads`.
fn cut(tree: &mut Value, moved: &[(String, String)], reads: &HashSet<String>) -> Option<usize> {
    if tree["op"] != "sequence" {
        return None;
    }
    let naming = |node: &Value| {
        let text = node.to_string();
        moved.iter().any(|(id, _)| names(&text, id))
    };
    let kept = tree["children"].as_array()?.iter().position(naming)?;
    let mut left = tree.clone();
    left["children"].as_array_mut()?.truncate(kept);
    if !dispatches(&left) || reads_only(&left, reads) {
        return None;
    }
    *tree = left;
    Some(kept)
}

/// Whether a prepared reply declined to plan without the real outputs.
fn needs_results(reply: &str) -> bool {
    reply.contains(NEEDS_RESULTS)
}

/// A prepared reply as the stream a planning request would have returned.
pub(crate) fn replay(reply: String) -> BoxStream<'static, Result<VlmStreamItem>> {
    futures_util::stream::iter([Ok(VlmStreamItem::TextDelta(reply))]).boxed()
}

/// The user message that states one outcome of `tree` as already reported,
/// with its steps `listed`; with `situations`, it asks for a reply per
/// situation the outcome could show. With `returned`, `listed` gives what each
/// step returned when it was run ahead, so nothing about them is left to guess.
/// With `long`, the tree leaves time to prepare a bold course and a careful
/// one, so its success is not to be answered with a refusal to plan, unless
/// `length` asks for the short form.
fn hypothesis(
    tree: &str,
    listed: &str,
    outcome: &Outcome,
    situations: bool,
    returned: bool,
    long: bool,
    length: Length,
) -> String {
    let ended = match outcome {
        Outcome::Succeeded => "finished successfully".to_string(),
        Outcome::Failed(op_id) => format!(
            "ended because step op_id={op_id} failed (its error is not known yet); every step \
             that ran before it succeeded, and nothing after it ran"
        ),
        Outcome::Stopped => "been stopped by Pilot before it finished, because something it \
            relies on changed since it was written: Pilot reads Scene each second while a plan \
            runs and stops it once, on two readings, an object or person it relies on is no \
            longer among Scene's objects or a goal it navigates to is no longer clear on the \
            map and Navigation's costmap. Pilot's note will say which, and which steps finished \
            first"
            .to_string(),
    };
    let assume_nothing = "Do not assume any output value, and do not state one in `content`.";
    let beyond_listed = "Beyond the outputs listed, do not assume any output value, and do not \
                         state one in `content`.";
    let (ask, assume) = match outcome {
        _ if !situations => (
            "Write the reply you would give once this outcome is reported.",
            if returned {
                beyond_listed
            } else {
                assume_nothing
            },
        ),
        Outcome::Succeeded if returned => (
            "Answer {\"situations\": [{\"when\": \"\", \"reply\": ...}]}, where `reply` is the \
             complete reply you would give once these outputs are reported.",
            beyond_listed,
        ),
        Outcome::Failed(_) => (
            "Name one to three situations that could have caused this failure and call for \
             different next moves. Answer {\"situations\": [{\"when\": ..., \"reply\": ...}]}: \
             `when` says in one sentence what the failed step's error message would show in that \
             situation, and `reply` is the complete reply you would give once that failure is \
             reported. If the next move is the same whatever the error shows, give one situation \
             with `when` empty.",
            assume_nothing,
        ),
        Outcome::Stopped => (
            "Name one to three situations, one per change to what it relies on, listed above, \
             that calls for a different next move (for example, the object it acts on is gone, or its navigation goal is \
             blocked). Answer {\"situations\": [{\"when\": ..., \"reply\": ...}]}: `when` \
             names that change as Pilot's note would, and `reply` is the complete reply you \
             would give once that stop is reported, planned from the state without that object \
             or goal: look for a gone object again where the command places it, or report that \
             it is not there; reach the place of a blocked goal another way. The decision model \
             picks the situation from Pilot's note, so do not answer NEEDS_RESULTS.",
            assume_nothing,
        ),
        Outcome::Succeeded if long && length != Length::Short => (
            "This plan runs long enough to prepare more than one course, so prepare two or \
             three situations rather than decline. First the bold one: what the outputs most \
             likely show, with a reply that carries the task as far from there as one tree can. \
             Then the careful one: the outputs show otherwise, or too little to act on, with a \
             reply that still moves the task forward without relying on them: acting on an \
             object the environment state already lists that fits the task and is in the place \
             the command names, if it names one and there is such an object; else looking again \
             in that place from another viewpoint; else, if the command names no place, \
             searching the next likely place. Neither reply may give the \
             task up or report that it cannot be done: where that is the only course, that \
             situation's reply asks for the results instead. Reporting the task done is the \
             bold course when this plan's success completes it. Answer {\"situations\": \
             [{\"when\": ..., \"reply\": ...}]}: `when` says in one sentence what the outputs \
             would show in that situation, and `reply` is the complete reply you would give once \
             those outputs are reported. A `when` may rest only on what the outputs say as text, \
             never on what an image shows: the situation is picked without seeing images.",
            "Beyond what a situation's `when` says, do not assume any output value, and do not \
             state one in its reply's `content`.",
        ),
        Outcome::Succeeded => (
            "Name one to three situations that the steps' outputs could show and that call for \
             different next moves. Answer {\"situations\": [{\"when\": ..., \"reply\": ...}]}: \
             `when` says in one sentence what the outputs would show in that situation, and \
             `reply` is the complete reply you would give once those outputs are reported. A \
             `when` may rest only on what the outputs say as text, never on what an image \
             shows: the situation is picked without seeing images. If the next move is the same \
             whatever the outputs show, give one situation with `when` empty.",
            "Beyond what a situation's `when` says, do not assume any output value, and do not \
             state one in its reply's `content`.",
        ),
    };
    let known = if returned {
        "Each step is listed with what it returned when Pilot ran it just now; Pilot uses this \
         reply only if the steps return the same when the plan runs in its turn, so plan on \
         them as listed. The live state above was captured before these plans ran."
    } else {
        "The steps' outputs are not known yet, and the live state above was captured before \
         this plan ran."
    };
    let choose = if situations { CHOOSE_IN_REPLY } else { "" };
    let places = NAMED_PLACES;
    let needs = match outcome {
        Outcome::Stopped => String::new(),
        _ => format!(
            "If that cannot express what the next step needs, reply with `content` exactly \
             \"{NEEDS_RESULTS}\" and an empty sequence. "
        ),
    };
    // Fewer situations make a shorter reply, but never none. A stop keeps up to
    // three, one per kind of change it may be.
    let (ask, brief) = match (length, outcome) {
        (Length::Full, _) => (ask.to_string(), ""),
        (_, Outcome::Stopped) => (ask.to_string(), BRIEF),
        (Length::Brief, _) => (
            ask.replace("one to three situations", "one or two situations")
                .replace("two or three situations", "two situations"),
            BRIEF,
        ),
        (Length::Short, _) => (
            ask.replace("one to three situations", "only the likeliest situation"),
            SHORT,
        ),
    };
    format!(
        "Pilot speculation request (an assumption, not a new user message): assume {tree} has \
         just {ended}. Its steps:{listed}\n\
         {known} {ask} {assume} {brief}Where the next step depends on an output of these \
         steps, refer to it as {{\"var\": \"<op_id>\", \"path\": [\"<field>\"]}} and decide \
         with `if`. {places}{choose}{needs}Pilot uses a reply only if the real outcome matches its \
         assumption."
    )
}

/// What the requests of one speculation share.
struct Request {
    /// The planning model.
    vlm: VlmClient,
    /// The shape every reply is asked in.
    shape: ReplyShape,
    /// The running tree the speculation started from, which its log records name.
    plan_id: String,
    /// Longest wait for the stream to open or to send its next item.
    idle_timeout: Duration,
    /// The task's read-only capabilities, by the name after the provider's.
    reads: Arc<HashSet<String>>,
    /// Runs a prepared tree of those capabilities before its turn.
    reader: Reader,
    /// Whether trees are timed from experience, the task's `experience`.
    experienced: bool,
    /// Whether requests prepared ahead start only once due, by the time their
    /// reply is needed, the task's `margin`.
    margin: bool,
    /// Whether a read-set stop is prepared for, as [`Speculation::start`]
    /// decides for the tree it starts from.
    stops: bool,
    /// The objects Scene knew, by region, in the state the requests are sent with.
    objects: Arc<Value>,
    /// The task whose prepared requests are counted against a budget, the
    /// budget, and how many of it to hold back for the task's later trees.
    budget: Option<(String, usize, usize)>,
}

impl Request {
    /// How much of a reply a request prepared ahead asks for.
    fn length(&self) -> Length {
        if self.margin {
            Length::Brief
        } else {
            Length::Full
        }
    }

    /// Whether one more prepared request fits the task's budget, taking it if so.
    fn afford(&self) -> bool {
        self.budget
            .as_ref()
            .is_none_or(|(task, cap, keep)| spend(task, 1, *cap, *keep) == 1)
    }
}

/// When a request prepared ahead is due to start, and what wakes it sooner:
/// the tree before it being dispatched.
type Wait = (Instant, tokio::sync::watch::Receiver<bool>);

/// Return once `wait` is due or woken.
async fn until_due((at, mut go): Wait) {
    while !*go.borrow() {
        tokio::select! {
            _ = tokio::time::sleep_until(at.into()) => break,
            changed = go.changed() => if changed.is_err() { break },
        }
    }
}

/// Whether a reply's tree calls something and only capabilities in `reads`.
fn reads_only(tree: &Value, reads: &HashSet<String>) -> bool {
    let nodes = do_nodes(tree);
    let read = |node: &&Value| {
        let name = node["cap"].as_str().and_then(|cap| cap.rsplit_once('.'));
        name.is_some_and(|(_, name)| reads.contains(name))
    };
    !nodes.is_empty() && nodes.iter().all(read)
}

/// Whether two outputs say the same, allowing numbers the drift of a repeated measurement.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (
                a.as_f64().unwrap_or(f64::NAN),
                b.as_f64().unwrap_or(f64::NAN),
            );
            (a - b).abs() <= 0.1_f64.max(0.2 * a.abs().max(b.abs()))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| same(a, b)))
        }
        _ => a == b,
    }
}

/// What the id of the plan a tree is read ahead as begins with.
pub(crate) const READ_AHEAD: &str = "read-ahead-";

/// The plan for a reply's tree that Pilot runs for itself as `plan_id`, outside
/// any planning round. `None` if the tree does not parse or is a plan-control op.
pub(crate) fn own_plan(
    targets: &CapabilityTargetMap,
    reply: &Value,
    plan_id: String,
) -> Option<Plan> {
    let mut parser =
        RtdlIncrementalParser::new(targets.clone(), Default::default(), plan_id.clone(), 0);
    parser.push(&reply.to_string()).ok()?;
    let (_, None) = parser.finish().ok()? else {
        return None;
    };
    let mut plan = parser.plan;
    plan.plan_id = plan_id;
    let calls = plan.nodes.iter_mut().filter_map(|node| node.call.as_mut());
    for (index, call) in calls.enumerate() {
        call.call_id = format!("{}:{index}", plan.plan_id);
    }
    Some(plan)
}

/// Run a reply's tree now and return what each of its steps returned, in step
/// order. `None` unless every step succeeded with text: a reply that names an
/// output not known yet does not parse, and an image cannot be compared later.
async fn read_ahead(reader: &Reader, reply: &Value) -> Option<Vec<Value>> {
    let plan_id = format!("{READ_AHEAD}{}", uuid::Uuid::new_v4());
    let plan = own_plan(&reader.targets, reply, plan_id)?;
    let steps: Vec<u32> = (0..plan.nodes.len() as u32)
        .filter(|&index| plan.nodes[index as usize].node_kind == RTDL_DO)
        .collect();
    let mut graph = reader.graph.clone();
    let run = async move {
        let mut events = graph
            .execute(tonic::Request::new(plan))
            .await
            .ok()?
            .into_inner();
        let mut returned = HashMap::new();
        while let Some(event) = events.message().await.ok()? {
            let Some(node) = event.node_state else {
                continue;
            };
            let state = RtdlNodeStateEnum::try_from(node.state as i32).ok()?;
            match (state, node.leaf_result) {
                (RtdlNodeStateEnum::Succeeded, Some(result)) => {
                    if crate::history::is_image_output(&result.output) {
                        return None;
                    }
                    let output = serde_json::from_str(&result.output)
                        .unwrap_or_else(|_| Value::from(result.output));
                    returned.insert(node.node_index, output);
                }
                (
                    RtdlNodeStateEnum::Failed
                    | RtdlNodeStateEnum::Canceled
                    | RtdlNodeStateEnum::Timeout,
                    _,
                ) => return None,
                _ => {}
            }
        }
        Some(returned)
    };
    let mut returned = tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .ok()??;
    steps.iter().map(|index| returned.remove(index)).collect()
}

/// Write the reply for the outcome `label` names, asked at `length`, once
/// `wait` lets it start, then, while `ahead` trees further are allowed, the
/// replies after the trees that reply would dispatch, which start from `from`
/// as far as is known, once the tree this reply follows ends, expected by `due`.
#[allow(clippy::too_many_arguments)] // Each says something different about one request.
fn prepare(
    request: Arc<Request>,
    messages: Vec<Message>,
    label: String,
    length: Length,
    ahead: u64,
    from: Option<(f64, f64)>,
    wait: Option<Wait>,
    due: Option<Instant>,
) -> BoxFuture<'static, Result<Prepared, String>> {
    async move {
        if let Some(wait) = wait {
            until_due(wait).await;
        }
        let text = generate(&request, messages.clone(), &label, length)
            .await
            .map_err(|error| {
                warn!(
                    "[pilot/segue] plan_id={} {label} request failed: {error:#}",
                    request.plan_id
                );
                "request failed".to_string()
            })?;
        let next = match ahead {
            0 => Vec::new(),
            _ => look_ahead(&request, messages, &text, &label, ahead - 1, from, due),
        };
        Ok(Prepared {
            text,
            next,
            read: None,
        })
    }
    .boxed()
}

/// The `do` nodes of a reply's RTDL tree, in the order its steps are numbered.
pub(crate) fn do_nodes(node: &Value) -> Vec<&Value> {
    if node["op"] == "do" {
        return vec![node];
    }
    let children = node["children"].as_array().into_iter().flatten();
    let branches = ["then", "else", "body"]
        .into_iter()
        .filter_map(|key| node.get(key));
    children.chain(branches).flat_map(do_nodes).collect()
}

/// The `do` nodes of a reply's tree whose failure fixes what else ran, as
/// [`steps_in_order`] finds them once the tree is dispatched.
fn straight(tree: &Value) -> Vec<&Value> {
    fn walk<'a>(node: &'a Value, steps: &mut Vec<&'a Value>) -> bool {
        match node["op"].as_str() {
            Some("do") => {
                steps.push(node);
                true
            }
            Some("sequence") => {
                let children = node["children"].as_array().into_iter().flatten();
                children.into_iter().all(|child| walk(child, steps))
            }
            Some("if") => {
                let branches = ["then", "else"].into_iter().filter_map(|key| node.get(key));
                branches.into_iter().all(|branch| walk(branch, steps))
            }
            _ => false,
        }
    }
    let mut steps = Vec::new();
    walk(tree, &mut steps);
    steps
}

/// The `do` steps `tree` runs on its shortest way to end without failing: an
/// `if` may take neither branch (the one that `cost`s less if it has an `else`), a
/// `while` may run its body no time, a `fallback` may end with its first child,
/// and a `repeat` runs its body once unless its count is zero.
fn least_steps<'a>(tree: &'a Value, cost: &dyn Fn(&[&Value]) -> f64) -> Vec<&'a Value> {
    let children = tree["children"].as_array().into_iter().flatten();
    match tree["op"].as_str() {
        Some("do") => vec![tree],
        Some("sequence" | "parallel") => children
            .flat_map(|child| least_steps(child, cost))
            .collect(),
        Some("fallback") => children
            .take(1)
            .flat_map(|child| least_steps(child, cost))
            .collect(),
        Some("if") => match (tree.get("then"), tree.get("else")) {
            (Some(then), Some(other)) => {
                let (then, other) = (least_steps(then, cost), least_steps(other, cost));
                if cost(&then) <= cost(&other) {
                    then
                } else {
                    other
                }
            }
            _ => Vec::new(),
        },
        Some("repeat") if tree["count"].as_u64().unwrap_or(0) > 0 => {
            least_steps(&tree["body"], cost)
        }
        _ => Vec::new(),
    }
}

/// For each reply in `text`, start preparing what could not be written in
/// time once the tree it dispatches runs: the reply after that tree, if the
/// tree may end before a reply could be written (by the soonest it can end:
/// an `if` whose condition does not hold skips its steps), and the reply
/// after the failure of each step that fails often enough and would fail
/// that early. `messages` is the request `text` answered; the trees start
/// from `from` as far as is known.
fn look_ahead(
    request: &Arc<Request>,
    messages: Vec<Message>,
    text: &str,
    label: &str,
    ahead: u64,
    from: Option<(f64, f64)>,
    due: Option<Instant>,
) -> Vec<Option<Ahead>> {
    let Ok(written) = serde_json::from_str::<Value>(text) else {
        return Vec::new();
    };
    // Without a decision model the reply is one envelope rather than situations.
    let replies: Vec<(&Value, &Value)> = match written["situations"].as_array() {
        Some(situations) => situations
            .iter()
            .map(|s| (&s["when"], &s["reply"]))
            .collect(),
        None => vec![(&Value::Null, &written)],
    };
    let prepare_for = |(index, (when, reply)): (usize, (&Value, &Value))| {
        let nodes = do_nodes(&reply["rtdl"]);
        let names = nodes.iter().map(|node| node["cap"].as_str().unwrap_or(""));
        if nodes.is_empty() {
            return None;
        }
        // A tree that only reads is short whatever was timed, and can run now.
        let readable = reads_only(&reply["rtdl"], &request.reads);
        // Beyond a failure's or stop's reply only the success of the tree it
        // dispatches is prepared: a further failure or stop is rarer still.
        let branch = !label.starts_with(Outcome::Succeeded.label().as_str());
        // A stop comes once the robot sees the change, often while the tree's
        // first navigation runs, before a reply asked for at its dispatch is written.
        let stop = !branch && request.stops && request.margin && !readable;
        let ((run, end), first, write, early, soonest) = {
            let timings = timings();
            let write = timings.write_time(request.margin);
            let steps = reply_steps(do_nodes(&reply["rtdl"]));
            let expected = |steps| timings.expected(steps, from, request.experienced);
            let straight = straight(&reply["rtdl"]);
            let fails_early = |position: usize| {
                let node = nodes[position];
                let rate = timings
                    .experience
                    .failure_rate(node["cap"].as_str().unwrap_or(""));
                let before = expected(&steps[..position]).0;
                let early = straight.iter().any(|step| std::ptr::eq(*step, node))
                    && rate >= MIN_FAILURE_RATE
                    && before.zip(write).is_some_and(|(run, write)| run < write);
                early.then_some((position, before))
            };
            let early: Vec<(usize, Option<Duration>)> = (0..nodes.len())
                .filter(|_| !branch)
                .filter_map(fails_early)
                .take(MAX_BRANCHES - 1 - usize::from(stop))
                .collect();
            let run = expected(&steps);
            // With margin scheduling a tree is timed as long as recent trees ran
            // against what their steps were expected to take.
            let first = match request.margin {
                true => timings.calibrated(run.0),
                false => run.0,
            };
            // A tree may end long before all its steps would have run: an `if`
            // whose condition does not hold skips its steps. Its next reply is
            // needed by the soonest it can end.
            let cost = |nodes: &[&Value]| {
                let steps = reply_steps(nodes.to_vec());
                let took = timings.expected(&steps, from, request.experienced).0;
                took.map_or(f64::MAX, |took| took.as_secs_f64())
            };
            let least = reply_steps(least_steps(&reply["rtdl"], &cost));
            let soonest = match (request.margin, expected(&least).0) {
                (true, Some(least)) => Some(first.map_or(least, |first| first.min(least))),
                _ => first,
            };
            (run, first, write, early, soonest)
        };
        let short = soonest.zip(write).is_some_and(|(run, write)| run < write);
        // A request is due to start its write time before its reply is needed,
        // `needed` after the tree this reply follows ends; it starts sooner if
        // that tree is dispatched sooner.
        let (go, wake) = tokio::sync::watch::channel(false);
        let start = |needed: Option<Duration>| -> Option<Wait> {
            let at = (due? + needed?).checked_sub(write? + MARGIN_SLACK)?;
            (request.margin && at > Instant::now()).then(|| (at, wake.clone()))
        };
        // A tree that only reads is short whatever was timed, and can run now.
        let readable = reads_only(&reply["rtdl"], &request.reads);
        info!(
            "[pilot/segue] {}",
            json!({
                "event": "ahead",
                "plan_id": request.plan_id,
                "outcome": format!("{label}/{index}"),
                "expected_ms": run.map(|run| run.as_millis() as u64),
                "reply_ms": write.map(|write| write.as_millis() as u64),
                "reads_only": readable,
                "sent": short || readable,
                "early_failures": early.len(),
                "stop": stop,
                "margin": request.margin,
                "calibrated_ms": first.map(|first| first.as_millis() as u64),
                "soonest_ms": soonest.map(|soonest| soonest.as_millis() as u64),
                "start_in_ms": start(soonest).map(|(at, _)| (at - Instant::now()).as_millis() as u64),
            })
        );
        if !(short || readable) && early.is_empty() && !stop {
            return None;
        }
        let steps: Vec<(String, String)> = names.map(|name| (next_op_id(), name.into())).collect();
        let described: Vec<String> = steps
            .iter()
            .zip(&nodes)
            .map(|((op_id, _), node)| {
                let description = node["description"].as_str().unwrap_or("");
                format!("\n- op_id={op_id}: {description}")
            })
            .collect();
        let plan = reply["rtdl"]["description"].as_str().unwrap_or("");
        let tree = match when.as_str().map(str::trim).filter(|when| !when.is_empty()) {
            Some(when) => format!(
                "the outputs showed the situation {when:?}, Pilot used that situation's reply \
                 above, and the RTDL plan it dispatched ({plan:?})"
            ),
            None => {
                format!("Pilot used the reply above, and the RTDL plan it dispatched ({plan:?})")
            }
        };
        let mut messages = messages.clone();
        messages.push(Message::assistant(text));
        let label = format!("{label}/{index}");
        let mut branches = Vec::new();
        for (position, before) in early {
            if !request.afford() {
                break;
            }
            let outcome = Outcome::Failed(steps[position].0.clone());
            let ask = hypothesis(
                &tree,
                &described.concat(),
                &outcome,
                DECISION_MODEL.is_some(),
                false,
                false,
                request.length(),
            );
            let mut messages = messages.clone();
            messages.push(Message::user(&ask));
            let label = format!("{label}/{}", outcome.label());
            let wait = start(before);
            branches.push(Branch {
                reply: tokio::spawn(prepare(
                    request.clone(),
                    messages,
                    label,
                    request.length(),
                    0,
                    end,
                    wait,
                    None,
                )),
                outcome,
                next: None,
                objects: request.objects.clone(),
            });
        }
        if stop && request.afford() {
            let args: String = nodes.iter().map(|node| node["args"].to_string()).collect();
            let navigations = steps
                .iter()
                .filter(|(_, cap)| cap.ends_with("navigate"))
                .map(|(op_id, _)| op_id.as_str());
            let relied = relied_on(&args, navigations, &request.objects).join("; ");
            let ask = hypothesis(
                &tree,
                &format!("{}\nIt relies on: {relied}.", described.concat()),
                &Outcome::Stopped,
                DECISION_MODEL.is_some(),
                false,
                false,
                request.length(),
            );
            let mut messages = messages.clone();
            messages.push(Message::user(&ask));
            let label = format!("{label}/{}", Outcome::Stopped.label());
            let wait = start(Some(Duration::ZERO));
            branches.push(Branch {
                reply: tokio::spawn(prepare(
                    request.clone(),
                    messages,
                    label,
                    request.length(),
                    0,
                    end,
                    wait,
                    None,
                )),
                outcome: Outcome::Stopped,
                next: None,
                objects: request.objects.clone(),
            });
        }
        if (short || readable) && request.afford() {
            let objects = request.objects.clone();
            let (request, reply) = (request.clone(), reply.clone());
            // A tree read ahead runs now, whenever its reply is due.
            let wait = start(soonest).filter(|_| !readable);
            let due = due.zip(soonest).map(|(due, soonest)| due + soonest);
            let reply = tokio::spawn(async move {
                let read = match readable {
                    true => read_ahead(&request.reader, &reply).await,
                    false => None,
                };
                if readable {
                    info!(
                        "[pilot/segue] {}",
                        json!({"event": "read", "plan_id": request.plan_id, "outcome": label,
                               "returned": read.is_some()})
                    );
                }
                let listed: String = match &read {
                    Some(read) => described
                        .iter()
                        .zip(read)
                        .map(|(step, output)| format!("{step}; returned {output}"))
                        .collect(),
                    None => described.concat(),
                };
                let ask = hypothesis(
                    &tree,
                    &listed,
                    &Outcome::Succeeded,
                    DECISION_MODEL.is_some(),
                    read.is_some(),
                    false,
                    request.length(),
                );
                messages.push(Message::user(&ask));
                let length = request.length();
                let prepared =
                    prepare(request, messages, label, length, ahead, end, wait, due).await?;
                Ok(Prepared { read, ..prepared })
            });
            branches.push(Branch {
                outcome: Outcome::Succeeded,
                reply,
                next: None,
                objects,
            });
        }
        Some(Ahead {
            steps,
            branches,
            started: Instant::now(),
            go,
        })
    };
    // With margin scheduling only the first, likeliest situation is prepared beyond.
    let replies = replies.into_iter().enumerate();
    replies
        .map(|(index, reply)| match request.margin && index > 0 {
            true => None,
            false => prepare_for((index, reply)),
        })
        .collect()
}

/// Run one background request to completion and return its text.
async fn generate(
    request: &Request,
    messages: Vec<Message>,
    outcome: &str,
    length: Length,
) -> Result<String> {
    let Request {
        vlm,
        shape,
        plan_id,
        idle_timeout,
        ..
    } = request;
    let idle_timeout = *idle_timeout;
    let requested = Instant::now();
    let _slot = SLOTS.acquire().await?;
    let started = Instant::now();
    let mut stream = tokio::time::timeout(
        idle_timeout,
        vlm.chat_stream(&messages, &[], Some(vlm.prompt_cache_key()), *shape),
    )
    .await??;
    let mut text = String::new();
    let mut first_token = None;
    let mut usage = None;
    while let Some(item) = tokio::time::timeout(idle_timeout, stream.next()).await? {
        match item? {
            VlmStreamItem::TextDelta(delta) => {
                first_token.get_or_insert_with(|| started.elapsed());
                text.push_str(&delta);
            }
            VlmStreamItem::Usage(value) => usage = Some(value),
            VlmStreamItem::ToolCall(call) => bail!("tool call {}", call.function.name),
            VlmStreamItem::ReasoningDelta(_) | VlmStreamItem::Finish => {}
        }
    }
    // A reply that declines to plan is quick to write and says nothing about one that plans.
    if !needs_results(&text) {
        let smooth = |seen: &mut Option<Duration>, new: Duration| {
            *seen = Some(seen.map_or(new, |old| old.mul_f64(0.7) + new.mul_f64(0.3)));
        };
        let mut timings = timings();
        if let Some(first) = first_token {
            smooth(&mut timings.first_text, first);
        }
        // A short reply says nothing about how long a full one takes.
        if length != Length::Short {
            smooth(&mut timings.reply, started.elapsed());
            timings.wrote(requested.elapsed());
        }
    }
    // How closely the reply kept to the length it was asked in.
    let written: Value = serde_json::from_str(&text).unwrap_or_default();
    let situations = written["situations"].as_array();
    info!(
        "[pilot/segue] {}",
        json!({
            "event": "ready",
            "plan_id": plan_id,
            "outcome": outcome,
            "depth": outcome.matches('/').count() + 1,
            "latency_ms": started.elapsed().as_millis() as u64,
            "first_token_ms": first_token.map(|t| t.as_millis() as u64),
            "input_tokens": usage.as_ref().map(|u| u.prompt_tokens),
            "cached_input_tokens": usage.as_ref().and_then(|u| u.cached_tokens),
            "output_tokens": usage.as_ref().map(|u| u.completion_tokens),
            "needs_results": needs_results(&text),
            "length": length.label(),
            "situations": situations.map(Vec::len),
            "steps": situations
                .and_then(|s| s.first())
                .map(|first| do_nodes(&first["reply"]["rtdl"]).len()),
        })
    );
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{Branch, Length, Outcome, Prepared, Speculation};
    use crate::pb::pilot::rtdl_node_state::RtdlNodeStateEnum;
    use crate::pb::pilot::{CapabilityCall, CapabilityCallResult, Plan, RtdlNode, RtdlNodeState};
    use crate::planner::{RTDL_DO, RTDL_FALLBACK, RTDL_IF, RTDL_PARALLEL, RTDL_SEQUENCE};
    use std::collections::HashMap;
    use std::time::{Duration, Instant};
    use tokio_util::task::AbortOnDropHandle;

    /// A sequence `0` of three `do` steps `1..=3`, with one branch per outcome.
    fn three_steps() -> Speculation {
        let op = |index: u32| (index, format!("p-{index}"));
        let outcomes = [
            Outcome::Succeeded,
            Outcome::Failed("p-1".into()),
            Outcome::Failed("p-2".into()),
            Outcome::Failed("p-3".into()),
        ];
        let step = |index: u32| RtdlNode {
            node_kind: RTDL_DO,
            op_id: format!("p-{index}"),
            call: Some(CapabilityCall {
                contract_id: "robonix/service/map/get_pose".into(),
                args_json: "{}".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let root = RtdlNode {
            node_kind: RTDL_SEQUENCE,
            children: vec![1, 2, 3],
            ..Default::default()
        };
        Speculation {
            plan_id: "p".into(),
            steps: (1..=3).map(op).collect(),
            nodes: std::iter::once(root).chain((1..=3).map(step)).collect(),
            branches: outcomes
                .into_iter()
                .map(|outcome| Branch {
                    reply: tokio::spawn(std::future::ready(Ok(Prepared {
                        text: outcome.label(),
                        next: Vec::new(),
                        read: None,
                    }))),
                    outcome,
                    next: None,
                    objects: Default::default(),
                })
                .collect(),
            messages_seen: 1,
            ended: None,
            outputs: HashMap::new(),
            report: Vec::new(),
            task: String::new(),
            tau_choice: super::TAU_CHOICE,
            tau_success: super::TAU_CHOICE,
            tau_done: super::TAU_DONE,
            started: Instant::now(),
            ahead: Vec::new(),
            renames: Vec::new(),
            reads: Default::default(),
            read_set: true,
            stop: None,
            go: None,
            expected: None,
            dispatched: Instant::now(),
            short: false,
            decide_early: true,
            foresight: Vec::new(),
            follows_memory: false,
            early: None,
            succeeded: HashMap::new(),
            early_taken: false,
            early_off: false,
            category_priors: std::sync::Arc::new(HashMap::new()),
        }
    }

    /// The success reply of `three_steps`, decided on early with `answer`, its
    /// steps in `assumed` reported as succeeded while they still ran.
    fn early(answer: Result<(usize, String), String>, assumed: Vec<u32>) -> super::Early {
        super::Early {
            reply: Prepared {
                text: r#"{"content": "early"}"#.into(),
                next: Vec::new(),
                read: None,
            },
            then: Default::default(),
            assumed,
            asking: None,
            answer: Some(answer),
        }
    }

    #[tokio::test]
    async fn a_reply_decided_on_early_is_used_only_if_the_tree_succeeds() {
        use RtdlNodeStateEnum::{Failed, Succeeded};
        let settled = |last: RtdlNodeStateEnum| {
            let mut spec = three_steps();
            spec.early = Some(early(Ok((0, String::new())), vec![3]));
            let results: Vec<_> = (0..=3)
                .map(|index| state(index, if index == 3 { last } else { Succeeded }))
                .collect();
            spec.ended("p", &results, last == Failed, false);
            let branch = spec.settle(Vec::new()).unwrap();
            (spec.early_taken(), branch)
        };
        let (taken, mut succeeded) = settled(Succeeded);
        assert!(taken);
        assert_eq!(
            succeeded.reply().await.unwrap().text,
            r#"{"content": "early"}"#
        );
        // A failure settles its own reply: here an outcome label, which no reply parses as.
        let (taken, mut failed) = settled(Failed);
        assert!(!taken);
        assert!(
            failed
                .reply()
                .await
                .is_err_and(|why| why.starts_with("reply rejected"))
        );
    }

    #[test]
    fn an_early_answer_stands_only_if_every_step_it_assumed_succeeded() {
        let ran = |indices: &[u32]| -> HashMap<u32, CapabilityCallResult> {
            indices
                .iter()
                .map(|&index| (index, Default::default()))
                .collect()
        };
        // An `if` whose condition fails skips the step the answer assumed would succeed.
        assert!(!super::stands(&[2, 3], &ran(&[1, 2])));
        assert!(super::stands(&[2, 3], &ran(&[1, 2, 3])));
    }

    #[tokio::test]
    async fn a_reply_for_after_memorys_tree_goes_on_to_that_tree_unsettled() {
        use RtdlNodeStateEnum::Succeeded;
        let mut spec = three_steps();
        spec.foresight = vec!["kept-1".into(), "kept-2".into()];
        let results: Vec<_> = (0..=3).map(|index| state(index, Succeeded)).collect();
        spec.ended("p", &results, false, false);
        assert!(spec.foresees());
        // Not settled for this tree: it was written for after the next one.
        let succeeded = spec.settle(Vec::new()).unwrap();
        let follows = spec.follow_memory(succeeded).unwrap();
        assert!(!follows.foresees() && follows.awaits_success());
        // It meets a tree of as many steps, whatever they call; their op_ids stand in.
        let mut two = three_steps().nodes;
        two.truncate(3);
        let plan = Plan {
            plan_id: "m".into(),
            nodes: two,
            ..Default::default()
        };
        let met = follows.adopt(&plan, 1).unwrap();
        assert_eq!(
            met.renames,
            [
                ("kept-1".into(), "p-1".into()),
                ("kept-2".into(), "p-2".into())
            ]
        );
        let mut spec = three_steps();
        spec.foresight = vec!["kept-1".into()];
        spec.ended("p", &results, false, false);
        let succeeded = spec.settle(Vec::new()).unwrap();
        assert!(
            spec.follow_memory(succeeded)
                .unwrap()
                .adopt(&plan, 1)
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_stop_settles_the_stop_reply_not_the_one_decided_on_early() {
        use RtdlNodeStateEnum::Succeeded;
        let mut spec = three_steps();
        spec.branches.push(Branch {
            reply: tokio::spawn(std::future::ready(Ok(Prepared {
                text: r#"{"content": "stopped"}"#.into(),
                next: Vec::new(),
                read: None,
            }))),
            outcome: Outcome::Stopped,
            next: None,
            objects: Default::default(),
        });
        spec.early = Some(early(Ok((0, String::new())), vec![3]));
        // The read set stopped the tree: what it saw gone is the stop's situation.
        spec.stopped("p", vec!["the cup is gone".into()]);
        let results: Vec<_> = (0..=2).map(|index| state(index, Succeeded)).collect();
        spec.ended("p", &results, false, true);
        let mut stop = spec.settle(Vec::new()).unwrap();
        assert!(!spec.early_taken());
        assert_eq!(
            stop.reply().await.unwrap().text,
            r#"{"content": "stopped"}"#
        );
    }

    #[tokio::test]
    async fn a_reply_decided_on_early_goes_with_a_user_message_or_the_turn() {
        use RtdlNodeStateEnum::Succeeded;
        let mut spec = three_steps();
        let (mut asked, answer) = tokio::sync::oneshot::channel::<()>();
        let mut pending = early(Err("not yet".into()), vec![3]);
        // The decision model has not answered yet.
        pending.answer = None;
        pending.asking = Some(AbortOnDropHandle::new(tokio::spawn(async move {
            let _ = answer.await;
            Ok((0, String::new()))
        })));
        spec.early = Some(pending);
        let results: Vec<_> = (0..=3).map(|index| state(index, Succeeded)).collect();
        spec.ended("p", &results, false, false);
        let seen = spec.messages_seen;
        assert_eq!(
            spec.settle_now(seen + 1, false, &[]).err(),
            Some("user message arrived")
        );
        assert_eq!(
            spec.settle_now(seen, true, &[]).err(),
            Some("trees in flight")
        );
        // Dropped with its speculation, as when the user spoke or the turn ended,
        // the question still asked is abandoned.
        drop(spec);
        let abandoned = tokio::time::timeout(Duration::from_secs(1), asked.closed()).await;
        assert!(abandoned.is_ok());
    }

    #[test]
    fn a_tree_may_end_after_only_the_steps_no_condition_can_skip() {
        use serde_json::json;
        let call = |cap: &str| json!({"op": "do", "cap": cap});
        let tree = json!({"op": "sequence", "children": [
            call("goal_near"),
            {"op": "if", "condition": true, "then": {"op": "sequence", "children": [
                call("navigate"), call("pick")]}},
            {"op": "fallback", "children": [call("find"), call("snapshot")]},
            {"op": "if", "condition": true, "then": call("navigate"),
             "else": {"op": "sequence", "children": [call("speak"), call("speak")]}},
            {"op": "while", "condition": true, "max_iterations": 3, "body": call("find")},
            {"op": "repeat", "count": 2, "body": call("place")},
        ]});
        // A navigate costs ten of anything else.
        let cost = |nodes: &[&serde_json::Value]| -> f64 {
            nodes
                .iter()
                .map(|node| if node["cap"] == "navigate" { 10.0 } else { 1.0 })
                .sum()
        };
        let caps: Vec<&str> = super::least_steps(&tree, &cost)
            .into_iter()
            .map(|node| node["cap"].as_str().unwrap())
            .collect();
        assert_eq!(caps, ["goal_near", "find", "speak", "speak", "place"]);
    }

    #[test]
    fn a_step_still_running_is_reported_as_it_returns_once_it_succeeds() {
        let step = |contract: &str, args: &str| RtdlNode {
            node_kind: RTDL_DO,
            call: Some(CapabilityCall {
                contract_id: contract.into(),
                args_json: args.into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let reported =
            |node: &RtdlNode| super::report_step(node, true, &super::acted(node).unwrap());
        let pick = reported(&step(
            "robonix/skill/manipulation/pick",
            r#"{"object":"cup"}"#,
        ));
        assert_eq!(pick["status"], "succeeded");
        assert_eq!(pick["output"], serde_json::json!({"object": "cup"}));
        let navigate = reported(&step("robonix/service/navigation/navigate", "{}"));
        assert_eq!(navigate["output"]["state"], "SUCCEEDED");
        // An argument bound as the tree runs is not known before it ends.
        let bound = step(
            "robonix/skill/manipulation/place",
            r#"{"target":{"var":"near"}}"#,
        );
        assert_eq!(
            reported(&bound)["output"],
            serde_json::json!({"target": null})
        );
        // A step whose output may decide what comes next is not one that only acts.
        assert!(super::acted(&step("robonix/system/scene/find", "{}")).is_none());
    }

    #[tokio::test]
    async fn answers_asked_early_check_only_the_reply_they_were_asked_for() {
        use serde_json::json;
        let reply = json!({"content": "", "rtdl": fetch()}).to_string();
        let then = objects(&[("kitchen", &["o1"])]);
        let spec = three_steps();
        let asked = |reply: &str| super::Checked {
            reply: reply.to_string(),
            answers: Ok((HashMap::new(), vec!["cup in kitchen".to_string()])),
        };
        // Asked of this reply, a newly listed object that ends its search stands...
        let found = spec
            .validate(reply.clone(), &then, &then, Some(asked(&reply)))
            .await;
        assert!(found.is_err_and(|why| why.starts_with("read set changed")));
        // ...but answers asked of another reply are not this one's.
        let other = spec
            .validate(reply.clone(), &then, &then, Some(asked("{}")))
            .await;
        assert_eq!(other.unwrap(), (reply, None));
    }

    #[tokio::test]
    async fn a_reply_is_decided_on_early_only_while_the_steps_left_only_act() {
        let (spec, navigate) = (three_steps(), "robonix/service/navigation/navigate");
        let mut nodes = spec.nodes.clone();
        let acting = |nodes: &mut Vec<RtdlNode>, index: usize| {
            nodes[index].call.as_mut().unwrap().contract_id = navigate.into();
        };
        let done = |indices: &[u32]| -> HashMap<u32, CapabilityCallResult> {
            indices
                .iter()
                .map(|&index| (index, Default::default()))
                .collect()
        };
        acting(&mut nodes, 3);
        assert_eq!(
            super::only_acting_left(&spec.steps, &nodes, &done(&[1])),
            None
        );
        assert_eq!(
            super::only_acting_left(&spec.steps, &nodes, &done(&[1, 2])),
            Some(1)
        );
        assert_eq!(
            super::only_acting_left(&spec.steps, &nodes, &done(&[1, 2, 3])),
            None
        );
        acting(&mut nodes, 2);
        assert_eq!(
            super::only_acting_left(&spec.steps, &nodes, &done(&[1])),
            Some(2)
        );
        // A step outside the order steps_in_order follows may report anything.
        assert_eq!(
            super::only_acting_left(&spec.steps[..2], &nodes, &done(&[1])),
            None
        );
    }

    #[tokio::test]
    async fn no_reply_is_decided_on_early_with_steps_left_on_both_sides_of_an_if() {
        let node = |node_kind: u32, children: Vec<u32>, contract: &str| RtdlNode {
            node_kind,
            children,
            call: (!contract.is_empty()).then(|| CapabilityCall {
                contract_id: contract.into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let navigate = "robonix/service/navigation/navigate";
        // An if whose then navigates and whose else speaks.
        let nodes = vec![
            node(RTDL_IF, vec![1, 2], ""),
            node(RTDL_DO, vec![], navigate),
            node(RTDL_DO, vec![], "robonix/service/speech/speak"),
        ];
        let steps = vec![(1, "p-1".to_string()), (2, "p-2".to_string())];
        assert_eq!(
            super::only_acting_left(&steps, &nodes, &HashMap::new()),
            None
        );
        let then_only = vec![node(RTDL_IF, vec![1], ""), node(RTDL_DO, vec![], navigate)];
        let steps = vec![(1, "p-1".to_string())];
        assert_eq!(
            super::only_acting_left(&steps, &then_only, &HashMap::new()),
            Some(1)
        );
    }

    #[tokio::test]
    async fn a_refusal_asked_early_refuses_the_reply() {
        let spec = three_steps();
        let then = objects(&[("kitchen", &["o1"])]);
        let refused = super::Checked::refused_for_test();
        let checked = spec
            .validate("{}".into(), &then, &then, Some(refused))
            .await;
        assert!(checked.is_err_and(|why| why.starts_with("decision model: ")));
    }

    fn state(node_index: u32, state: RtdlNodeStateEnum) -> RtdlNodeState {
        RtdlNodeState {
            plan_id: "p".into(),
            node_index,
            state: state as u32,
            leaf_result: Some(CapabilityCallResult {
                output: format!(r#"{{"step":{node_index}}}"#),
                error: if state == RtdlNodeStateEnum::Succeeded {
                    String::new()
                } else {
                    format!("step {node_index} failed")
                },
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn the_branch_for_the_real_outcome_is_taken() {
        use RtdlNodeStateEnum::{Canceled, Failed, Succeeded, Timeout};
        let cases = [
            (
                vec![
                    (0, Succeeded),
                    (1, Succeeded),
                    (2, Succeeded),
                    (3, Succeeded),
                ],
                false,
                "succeeded",
                &["p-1", "p-2", "p-3"][..],
            ),
            (
                vec![(0, Failed), (1, Succeeded), (2, Failed), (3, Canceled)],
                true,
                "failed:p-2",
                &["p-1"],
            ),
            (vec![(0, Failed), (1, Timeout)], true, "failed:p-1", &[]),
            // Step 2 sat in an `if` branch that was not taken, so it reports nothing.
            (
                vec![(0, Failed), (1, Succeeded), (3, Failed)],
                true,
                "failed:p-3",
                &["p-1"],
            ),
        ];
        for (states, any_failed, expected, finished) in cases {
            let mut spec = three_steps();
            let results: Vec<_> = states.into_iter().map(|(i, s)| state(i, s)).collect();
            spec.ended("p", &results, any_failed, false);
            let mut branch = spec.take_branch().unwrap();
            assert_eq!(branch.reply().await.unwrap().text, expected);
            let mut outputs: Vec<_> = spec.outputs().keys().map(String::as_str).collect();
            outputs.sort();
            assert_eq!(outputs, finished);
        }
    }

    #[test]
    fn the_report_lists_finished_steps_in_plan_order() {
        use RtdlNodeStateEnum::{Canceled, Failed, Succeeded};
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let mut spec = three_steps();
        let results = [
            state(3, Canceled),
            state(2, Failed),
            state(0, Failed),
            state(1, Succeeded),
        ];
        spec.ended("p", &results, true, false);
        let report = serde_json::to_value(spec.report()).unwrap();
        assert_eq!(
            report,
            serde_json::json!([
                {"op": "p-1", "capability": "robonix/service/map/get_pose", "args": {},
                 "status": "succeeded", "output": {"step": 1}},
                {"op": "p-2", "capability": "robonix/service/map/get_pose", "args": {},
                 "status": "failed", "error": "step 2 failed"},
            ])
        );
    }

    #[test]
    fn the_report_leaves_image_data_out() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let mut spec = three_steps();
        let mut snapshot = state(1, RtdlNodeStateEnum::Succeeded);
        snapshot.leaf_result.as_mut().unwrap().output =
            r#"{"width": 640, "height": 480, "encoding": "jpeg", "data": "/9j/4AAQ"}"#.into();
        spec.ended("p", &[snapshot], false, false);
        assert_eq!(spec.report()[0]["output"], "[image, not shown]");
    }

    #[test]
    fn endings_no_reply_was_written_for_take_no_branch() {
        use RtdlNodeStateEnum::{Canceled, Failed, Succeeded};
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let mut spec = three_steps();
        spec.ended("other", &[], false, false);
        assert_eq!(spec.take_branch().err(), Some("tree has not ended"));
        spec.ended("p", &[state(0, Canceled)], false, true);
        assert_eq!(spec.take_branch().err(), Some("outcome not speculated"));
        // A step that never ran cannot be the one that failed.
        let results = [state(0, Failed), state(1, Succeeded), state(2, Canceled)];
        spec.ended("p", &results, true, false);
        assert_eq!(spec.take_branch().err(), Some("outcome not speculated"));
    }

    #[test]
    fn a_tree_the_read_set_stopped_takes_the_reply_prepared_for_a_stop() {
        use RtdlNodeStateEnum::{Canceled, Succeeded};
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let _guard = runtime.enter();
        let mut spec = three_steps();
        let stop = || Branch {
            outcome: Outcome::Stopped,
            reply: tokio::spawn(std::future::ready(Ok(Prepared {
                text: "stopped".into(),
                next: Vec::new(),
                read: None,
            }))),
            next: None,
            objects: Default::default(),
        };
        spec.branches.push(stop());
        spec.stopped("other", vec!["o9".into()]);
        spec.stopped(
            "p",
            vec!["o1 (cornflakes in living room when the tree was written)".into()],
        );
        let results = [state(1, Succeeded), state(2, Canceled), state(0, Canceled)];
        spec.ended("p", &results, false, true);
        assert_eq!(
            spec.take_branch().ok().map(|branch| branch.outcome.clone()),
            Some(Outcome::Stopped)
        );
        // The decision model reads what changed beside the steps that finished.
        assert_eq!(
            spec.report().last().unwrap()["changed"][0],
            "o1 (cornflakes in living room when the tree was written)"
        );
        // A cancellation the read set did not ask for is no stop.
        let mut spec = three_steps();
        spec.branches.push(stop());
        spec.ended("p", &[state(0, Canceled)], false, true);
        assert_eq!(spec.take_branch().err(), Some("outcome not speculated"));
    }

    #[test]
    fn margin_scheduling_times_a_reply_by_its_slow_writes() {
        let mut timings = super::Timings {
            reply: Some(std::time::Duration::from_secs(10)),
            ..Default::default()
        };
        assert_eq!(timings.write_time(true), timings.reply);
        // The 90th percentile of ten is the ninth, of three the longest.
        timings.writes = (1..=10).map(std::time::Duration::from_secs).collect();
        assert_eq!(
            timings.write_time(true),
            Some(std::time::Duration::from_secs(9))
        );
        timings.writes = (1..=3).map(std::time::Duration::from_secs).collect();
        assert_eq!(
            timings.write_time(true),
            Some(std::time::Duration::from_secs(3))
        );
        assert_eq!(timings.write_time(false), timings.reply);
    }

    #[tokio::test]
    async fn a_request_prepared_ahead_waits_until_due_or_its_tree_is_dispatched() {
        let ms = std::time::Duration::from_millis;
        let (go, wake) = tokio::sync::watch::channel(false);
        let waiting = tokio::spawn(super::until_due((Instant::now() + ms(10_000), wake)));
        tokio::time::sleep(ms(50)).await;
        assert!(!waiting.is_finished());
        go.send_replace(true);
        tokio::time::timeout(ms(1_000), waiting)
            .await
            .unwrap()
            .unwrap();
        // Unwoken, it starts when due.
        let (_go, wake) = tokio::sync::watch::channel(false);
        let started = Instant::now();
        super::until_due((started + ms(200), wake)).await;
        assert!(started.elapsed() >= ms(190));
    }

    #[test]
    fn a_stops_request_names_the_objects_and_goals_the_tree_relies_on() {
        let args = r#"{"goal": {}}{"object": "cornflakes"}"#;
        let objects = serde_json::json!({"living room": [
            {"id": "o1", "label": "cornflakes"}, {"id": "o2", "label": "sofa"}]});
        assert_eq!(
            super::relied_on(args, ["p-2"].into_iter(), &objects),
            [
                "o1 (cornflakes in living room)",
                "the goal step op_id=p-2 navigates to"
            ]
        );
    }

    #[tokio::test]
    async fn a_lone_situation_without_when_is_used_without_asking() {
        let reply = r#"{"situations": [{"when": " ", "reply": {"content": "x"}}]}"#;
        let settled = super::situation(
            "p",
            reply,
            serde_json::json!({}),
            1.0,
            &Default::default(),
            None,
        )
        .await;
        assert_eq!(settled, Ok((r#"{"content":"x"}"#.to_string(), 0, false)));
    }

    #[test]
    fn allocation_ranks_outcomes_by_the_wait_their_replies_save() {
        let s = Duration::from_secs;
        let candidates = || {
            vec![
                (Outcome::Succeeded, 0.8),
                (Outcome::Failed("p-1".into()), 0.15),
                (Outcome::Failed("p-2".into()), 0.01),
            ]
        };
        // Ten seconds left and a reply writes in eight: each saves its
        // probability times the round's own nine seconds, the rarest too little.
        let roomy = super::allocate(candidates(), s(10), s(9), s(8));
        let labels: Vec<_> = roomy.iter().map(|(o, _)| o.label()).collect();
        assert_eq!(labels, ["succeeded", "failed:p-1"]);
        assert!((roomy[0].1 - 7.2).abs() < 1e-9);
        // Two seconds left: the reply would be ready 6 s after the tree, three
        // before the own request.
        let tight = super::allocate(candidates(), s(2), s(9), s(8));
        assert!((tight[0].1 - 0.8 * 3.0).abs() < 1e-9);
        // A reply that cannot beat the own request saves nothing and is not sent.
        assert!(super::allocate(candidates(), s(0), s(3), s(20)).is_empty());
    }

    #[test]
    fn a_task_spends_at_most_its_budget_and_holds_back_for_later_trees() {
        assert_eq!(super::spend("task-a", 2, 4, 0), 2);
        // With one request held back, one of the three asked for fits.
        assert_eq!(super::spend("task-a", 3, 4, 1), 1);
        assert_eq!(super::spend("task-a", 1, 4, 0), 1);
        assert_eq!(super::spend("task-a", 1, 4, 0), 0);
        assert_eq!(super::spend("task-b", 2, 4, 0), 2);
        // After a task of three trees, a task one tree in holds back two.
        let mut spending = super::Spending::default();
        spending.of("a").trees = 3;
        spending.of("b").trees = 1;
        assert_eq!(spending.per_task, Some((3.0, 1)));
        assert_eq!(spending.reserve(), 2);
    }

    #[test]
    fn the_short_form_asks_for_one_situation_naming_what_its_plan_relies_on() {
        let short = |outcome, long| {
            super::hypothesis("plan p", "", &outcome, true, false, long, Length::Short)
        };
        for long in [false, true] {
            let ask = short(Outcome::Succeeded, long);
            assert!(ask.contains("only the likeliest situation") && ask.contains(super::SHORT));
            assert!(!ask.contains("bold"));
        }
        // A stop keeps one situation per kind of change.
        let stop = short(Outcome::Stopped, false);
        assert!(stop.contains("one to three situations") && !stop.contains(super::SHORT));
        let context = serde_json::json!({"margin_policy": "adaptive"});
        assert_eq!(super::Policy::of(&context), super::Policy::Adaptive);
        assert_eq!(
            super::Policy::of(&serde_json::json!({})),
            super::Policy::Current
        );
    }

    #[tokio::test]
    async fn a_bare_reply_envelope_counts_as_a_lone_situation() {
        let reply = r#"{"content": "x", "rtdl": {"nodes": []}}"#;
        let settled = super::situation(
            "p",
            reply,
            serde_json::json!({}),
            1.0,
            &Default::default(),
            None,
        )
        .await;
        assert_eq!(
            settled,
            Ok((
                r#"{"content":"x","rtdl":{"nodes":[]}}"#.to_string(),
                0,
                false
            ))
        );
        for empty in [r#"{"content": "x"}"#, r#"{"content": "x", "rtdl": null}"#] {
            let settled = super::situation(
                "p",
                empty,
                serde_json::json!({}),
                1.0,
                &Default::default(),
                None,
            )
            .await;
            assert!(settled.is_err());
        }
    }

    #[tokio::test]
    async fn situations_nested_in_an_envelopes_text_are_unwrapped() {
        let inner = r#"{"situations": [{"when": "", "reply": {"content": "y"}}]}"#;
        let reply = serde_json::json!({"content": inner, "rtdl": null}).to_string();
        let settled = super::situation(
            "p",
            &reply,
            serde_json::json!({}),
            1.0,
            &Default::default(),
            None,
        )
        .await;
        assert_eq!(settled, Ok((r#"{"content":"y"}"#.to_string(), 0, false)));
    }

    #[test]
    fn with_a_decision_model_every_outcome_asks_for_situations() {
        for outcome in [Outcome::Succeeded, Outcome::Failed("p-0".into())] {
            let ask = |situations| {
                super::hypothesis(
                    "plan p",
                    "",
                    &outcome,
                    situations,
                    false,
                    false,
                    Length::Full,
                )
            };
            assert!(ask(true).contains(r#"{"situations""#));
            assert!(!ask(false).contains("situations"));
        }
        let read = super::hypothesis(
            "plan p",
            "",
            &Outcome::Succeeded,
            true,
            true,
            false,
            Length::Full,
        );
        assert!(read.contains(r#"{"when": "", "reply": ...}"#) && !read.contains("not known yet"));
    }

    #[test]
    fn a_long_tree_is_asked_for_a_bold_and_a_careful_course_on_success_only() {
        let ask = |outcome, long| {
            super::hypothesis("plan p", "", &outcome, true, false, long, Length::Full)
        };
        assert!(ask(Outcome::Succeeded, true).contains("First the bold one"));
        assert!(!ask(Outcome::Succeeded, false).contains("First the bold one"));
        assert!(!ask(Outcome::Failed("p-0".into()), true).contains("First the bold one"));
        // Margin scheduling asks for replies short enough to be written in time,
        // with one or two situations, never none.
        let brief = super::hypothesis(
            "plan p",
            "",
            &Outcome::Succeeded,
            true,
            false,
            false,
            Length::Brief,
        );
        assert!(brief.contains("one or two situations") && brief.contains("in a few words"));
        assert!(ask(Outcome::Succeeded, false).contains("one to three situations"));
        // A stop keeps one situation per kind of change it may be.
        let stop = super::hypothesis(
            "plan p",
            "",
            &Outcome::Stopped,
            true,
            false,
            false,
            Length::Brief,
        );
        assert!(stop.contains("one to three situations") && stop.contains("in a few words"));
    }

    #[test]
    fn a_tree_reads_only_if_every_call_is_a_listed_capability() {
        use serde_json::json;
        let reads = ["scene_find".to_string()].into();
        let call = |cap: &str| json!({"op": "do", "cap": cap});
        let tree = |calls: Vec<serde_json::Value>| json!({"op": "sequence", "children": calls});
        assert!(super::reads_only(
            &tree(vec![call("scene.scene_find"), call("b.scene_find")]),
            &reads
        ));
        assert!(!super::reads_only(
            &tree(vec![call("scene.scene_find"), call("arm.arm_pick")]),
            &reads
        ));
        assert!(!super::reads_only(&tree(vec![]), &reads));
    }

    #[test]
    fn an_object_is_chosen_only_in_the_rooms_the_command_names() {
        use serde_json::json;
        let objects = json!({"bedroom": [], "laundry": [], "living room": [], "kitchen": [], "elsewhere": []});
        let named = |task: &str| -> Vec<String> {
            let mut rooms: Vec<String> = super::named_rooms(task, &objects)
                .into_iter()
                .cloned()
                .collect();
            rooms.sort();
            rooms
        };
        let preamble =
            "You are at the instruction point. Adel, the operator, gives you this command:\n";
        assert_eq!(
            named(&format!(
                "{preamble}Go to the bedroom then meet Robin and tell the time"
            )),
            ["bedroom"]
        );
        assert_eq!(
            named("Locate a milk in the kitchen then give it to Simone in the living room"),
            ["kitchen", "living room"]
        );
        assert_eq!(
            named("Give me a black shirt from the laundry table"),
            ["laundry"]
        );
        assert!(named("Find a person and tell them the time").is_empty());
        // "room" alone names no room.
        assert!(named("Tell me how many people are in the room").is_empty());
    }

    #[test]
    fn each_object_left_to_choose_is_asked_for_once_and_filled_in_everywhere() {
        use serde_json::json;
        let mut tree = json!({"op": "sequence", "children": [
            {"op": "do", "cap": "scene_goal_near", "args": {"object_id": {"choose": "a fruit"}}},
            {"op": "do", "cap": "arm_pick", "args": {"object_id": {"choose": "a fruit"}, "keep": {"choose": 1}}},
            {"op": "do", "cap": "arm_place", "args": {"on": {"choose": "the table", "x": 1}}}]});
        let mut wanted = Vec::new();
        super::to_choose(&tree, &mut wanted);
        assert_eq!(wanted, ["a fruit"]);
        let picks = [("a fruit".to_string(), "apple_3".to_string())].into();
        super::fill(&mut tree, &picks);
        assert_eq!(tree["children"][0]["args"]["object_id"], "apple_3");
        assert_eq!(tree["children"][1]["args"]["object_id"], "apple_3");
        assert_eq!(tree["children"][1]["args"]["keep"], json!({"choose": 1}));
        assert_eq!(
            tree["children"][2]["args"]["on"],
            json!({"choose": "the table", "x": 1})
        );
    }

    #[test]
    fn a_reply_may_not_repeat_a_call_that_came_back_the_same_twice() {
        use serde_json::json;
        let ask = json!({"op": "sequence", "children": [
            {"op": "do", "cap": "people.people_ask_name", "args": {}}]});
        let step = |contract: &str, result: serde_json::Value| {
            let mut step = json!({"capability": contract, "args": {}});
            step.as_object_mut()
                .unwrap()
                .extend(result.as_object().unwrap().clone());
            step
        };
        let named = |name: &str| {
            step(
                "robonix/skill/people/ask_name",
                json!({"output": {"name": name}}),
            )
        };
        let none = Default::default();
        let vain = |steps: serde_json::Value| super::repeated_in_vain(&ask, &steps, &none);
        assert!(!vain(json!([named("Jules")])));
        assert!(vain(json!([named("Jules"), named("Jules")])));
        assert!(!vain(json!([named("Jules"), named("Simone")])));
        // Only the latest results count, and an error is a result as well.
        assert!(!vain(json!([
            named("Jules"),
            named("Jules"),
            named("Simone")
        ])));
        let failed = || {
            step(
                "robonix/skill/people/ask_name",
                json!({"error": "nobody answered"}),
            )
        };
        assert!(vain(json!([failed(), failed()])));
        // An image is not compared, and a lookup may be asked the same again.
        let shot = || {
            step(
                "robonix/skill/people/ask_name",
                json!({"output": super::IMAGE_NOT_SHOWN}),
            )
        };
        assert!(!vain(json!([shot(), shot()])));
        let lookups = ["people_ask_name".to_string()].into();
        let twice = json!([named("Jules"), named("Jules")]);
        assert!(!super::repeated_in_vain(&ask, &twice, &lookups));
    }

    #[test]
    fn a_replys_steps_whose_failure_can_be_prepared_for_match_the_dispatched_trees() {
        use serde_json::json;
        let call = |cap: &str| json!({"op": "do", "cap": cap});
        let tree = json!({"op": "sequence", "children": [
            call("a"),
            {"op": "if", "then": {"op": "sequence", "children": [call("b"), call("c")]}, "else": call("d")},
            {"op": "fallback", "children": [call("e")]},
            call("f"),
        ]});
        let caps: Vec<&str> = super::straight(&tree)
            .into_iter()
            .map(|node| node["cap"].as_str().unwrap())
            .collect();
        assert_eq!(caps, ["a", "b", "c", "d"]);
    }

    #[test]
    fn a_reply_may_not_search_a_third_time_for_what_came_back_empty_twice() {
        use serde_json::json;
        let search = |label: &str| {
            json!({"op": "sequence", "children": [
                {"op": "do", "cap": "scene.scene_find", "args": {"label": label}}]})
        };
        let found = |label: &str, objects: serde_json::Value| {
            json!({"capability": "robonix/system/scene/find", "args": {"label": label},
                   "status": "succeeded", "output": {"objects": objects}})
        };
        let once = json!([found("Red Bull", json!([]))]);
        assert!(!super::searched_in_vain(&search("red_bull"), &once));
        let twice = json!([found("Red Bull", json!([])), found("red bull", json!([]))]);
        assert!(super::searched_in_vain(&search("red_bull"), &twice));
        assert!(!super::searched_in_vain(&search("cup"), &twice));
        let seen = json!([
            found("cup", json!([])),
            found("cup", json!([{"id": "cup_1"}]))
        ]);
        assert!(!super::searched_in_vain(&search("cup"), &seen));
    }

    #[test]
    fn outputs_are_the_same_up_to_the_drift_of_a_repeated_measurement() {
        use serde_json::json;
        let seen = json!({"objects": [{"id": "o1", "x": 1.52, "last_seen_unix": 1794297111.4, "count": 40}], "detail": ""});
        let again = json!({"objects": [{"id": "o1", "x": 1.49, "last_seen_unix": 1794297150.9, "count": 44}], "detail": ""});
        assert!(super::same(&seen, &again));
        assert!(!super::same(
            &seen,
            &json!({"objects": [], "detail": "no object matches"})
        ));
        let moved = json!({"objects": [{"id": "o1", "x": 2.9, "last_seen_unix": 1794297150.9, "count": 44}], "detail": ""});
        assert!(!super::same(&seen, &moved));
        let other = json!({"objects": [{"id": "o2", "x": 1.52, "last_seen_unix": 1794297111.4, "count": 40}], "detail": ""});
        assert!(!super::same(&seen, &other));
    }

    #[tokio::test]
    async fn a_reply_written_from_results_read_ahead_needs_the_same_results() {
        use RtdlNodeStateEnum::Succeeded;
        let written = |read: Vec<serde_json::Value>| {
            let mut spec = three_steps();
            spec.branches[0].reply = tokio::spawn(std::future::ready(Ok(Prepared {
                text: r#"{"content": "x"}"#.into(),
                next: Vec::new(),
                read: Some(read),
            })));
            let results: Vec<_> = (0..=3).map(|index| state(index, Succeeded)).collect();
            spec.ended("p", &results, false, false);
            spec.settle(Vec::new()).unwrap()
        };
        let step = |index: u32| serde_json::json!({"step": index});
        let reply = written(vec![step(1), step(2), step(3)]).reply().await;
        assert_eq!(reply.unwrap().text, r#"{"content": "x"}"#);
        let changed = written(vec![step(1), step(2), step(9)]).reply().await;
        assert_eq!(
            changed.err().unwrap(),
            "results differ from those read ahead"
        );
        assert!(written(vec![step(1)]).reply().await.is_err());
    }

    #[test]
    fn without_experience_a_tree_takes_its_calls_longest_times_once_all_were_seen() {
        let seconds = std::time::Duration::from_secs;
        let timings = super::Timings {
            calls: HashMap::from([("a".into(), seconds(1)), ("b".into(), seconds(30))]),
            ..Default::default()
        };
        let steps = |names: &[&str]| -> Vec<(String, serde_json::Value)> {
            names
                .iter()
                .map(|name| (name.to_string(), serde_json::Value::Null))
                .collect()
        };
        let longest = |names: &[&str]| timings.expected(&steps(names), None, false).0;
        assert_eq!(longest(&["a", "b", "a"]), Some(seconds(32)));
        assert_eq!(longest(&["a", "never seen"]), None);
    }

    #[test]
    fn only_the_failures_of_steps_that_fail_often_enough_are_prepared_for() {
        let step = |contract: &str| RtdlNode {
            node_kind: RTDL_DO,
            call: Some(CapabilityCall {
                provider_id: "x".into(),
                contract_id: contract.into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let plan = Plan {
            nodes: vec![
                RtdlNode::default(),
                step("robonix/system/scene/find"),
                step("robonix/service/navigation/navigate"),
                step("robonix/skill/manipulation/pick"),
            ],
            ..Default::default()
        };
        let steps: Vec<(u32, String)> = (1..=3).map(|i| (i, format!("p-{i}"))).collect();
        // find never failed in 20 calls, navigate once in 10, and pick was never seen.
        let mut timings = super::Timings::default();
        for call in 0..20 {
            timings.experience.finished("x.scene_find", false);
            if call < 10 {
                timings
                    .experience
                    .finished("x.navigation_navigate", call == 0);
            }
        }
        let picked = |budget| -> Vec<String> {
            super::failures_to_prepare(&timings, &plan, &steps, budget, &HashMap::new())
                .into_iter()
                .map(|(op_id, _)| op_id)
                .collect()
        };
        assert_eq!(picked(true), ["p-3", "p-2"]);
        assert_eq!(picked(false), ["p-1", "p-2", "p-3"]);
    }

    #[test]
    fn a_failure_can_be_prepared_for_under_an_if_but_not_past_a_fallback() {
        let node = |node_kind: u32, children: &[u32]| RtdlNode {
            node_kind,
            children: children.to_vec(),
            ..Default::default()
        };
        let steps = |nodes: Vec<RtdlNode>| -> Vec<u32> {
            let plan = Plan {
                nodes,
                ..Default::default()
            };
            let steps = super::steps_in_order(&plan);
            steps.into_iter().map(|(index, _)| index).collect()
        };
        let step = || node(RTDL_DO, &[]);
        // do, then `if` over a sequence of two: the shape of "approach it only if reachable".
        let under_if = vec![
            node(RTDL_SEQUENCE, &[1, 2]),
            step(),
            node(RTDL_IF, &[3]),
            node(RTDL_SEQUENCE, &[4, 5]),
            step(),
            step(),
        ];
        assert_eq!(steps(under_if), [1, 4, 5]);
        // A fallback may absorb a failure, so what follows it is not known to have failed the tree.
        let past_fallback = vec![
            node(RTDL_SEQUENCE, &[1, 2, 4]),
            step(),
            node(RTDL_FALLBACK, &[3]),
            step(),
            step(),
        ];
        assert_eq!(steps(past_fallback), [1]);
        assert_eq!(steps(vec![node(RTDL_PARALLEL, &[1]), step()]), [0; 0]);
    }

    #[tokio::test]
    async fn a_step_that_succeeded_has_no_failure_left_to_prepare_for() {
        let mut spec = three_steps();
        spec.progressed("other", &state(1, RtdlNodeStateEnum::Succeeded));
        spec.progressed("p", &state(2, RtdlNodeStateEnum::Running));
        assert_eq!(spec.branches.len(), 4);
        spec.progressed("p", &state(1, RtdlNodeStateEnum::Succeeded));
        let left: Vec<_> = spec.branches.iter().map(|b| b.outcome.label()).collect();
        assert_eq!(left, ["succeeded", "failed:p-2", "failed:p-3"]);
    }

    /// The reply a test prepares ahead: two calls under a fallback, then a third.
    fn nested_reply() -> serde_json::Value {
        let call = |name: &str| {
            serde_json::json!({"op": "do", "op_id": 0, "description": name,
                               "cap": format!("x.t_{name}"), "args": {}})
        };
        serde_json::json!({"content": "", "message_updates": [], "rtdl_parent_task_id": null,
        "rtdl_description": "d", "task_updates": [],
        "rtdl": {"op": "sequence", "op_id": 0, "description": "d", "children": [
            {"op": "fallback", "op_id": 0, "description": "f",
             "children": [call("a"), call("b")]},
            call("c"),
        ]}})
    }

    /// `nested_reply` as the planner parses it when it is dispatched.
    fn nested_plan() -> Plan {
        let targets = ["a", "b", "c"].map(|n| (format!("x.t_{n}"), ("x".into(), format!("t/{n}"))));
        let mut parser = crate::rtdl_stream::RtdlIncrementalParser::new(
            HashMap::from(targets),
            Default::default(),
            "session".into(),
            0,
        );
        parser.push(&nested_reply().to_string()).unwrap();
        parser.finish().unwrap();
        parser.plan
    }

    #[tokio::test]
    async fn a_speculation_prepared_ahead_meets_only_the_tree_it_named() {
        let reply = nested_reply();
        let named: Vec<(String, String)> = super::do_nodes(&reply["rtdl"])
            .iter()
            .zip(["m-1", "m-2", "m-3"])
            .map(|(node, op_id)| (op_id.into(), node["cap"].as_str().unwrap().into()))
            .collect();
        let ahead = |named: &[(String, String)]| Speculation {
            plan_id: String::new(),
            nodes: Vec::new(),
            ahead: named.to_vec(),
            ..three_steps()
        };
        let plan = nested_plan();
        let met = ahead(&named).adopt(&plan, 1).unwrap();
        let got: Vec<&str> = super::calls(&plan)
            .map(|(node, _)| node.op_id.as_str())
            .collect();
        let renames: Vec<(&str, &str)> = met
            .renames
            .iter()
            .map(|(made_up, op_id)| (made_up.as_str(), op_id.as_str()))
            .collect();
        assert_eq!(renames, [("m-1", got[0]), ("m-2", got[1]), ("m-3", got[2])]);
        assert_eq!(met.plan_id, plan.plan_id);

        assert!(ahead(&named).adopt(&plan, 2).is_none());
        assert!(ahead(&named[..2]).adopt(&plan, 1).is_none());
        let mut other = named.clone();
        other.swap(0, 2);
        assert!(ahead(&other).adopt(&plan, 1).is_none());
    }

    #[tokio::test]
    async fn a_failure_prepared_ahead_is_taken_under_the_op_id_its_step_got() {
        use RtdlNodeStateEnum::{Failed, Succeeded};
        let dispatched = three_steps();
        let plan = Plan {
            plan_id: "p".into(),
            nodes: dispatched.nodes.clone(),
            ..Default::default()
        };
        let outcome = Outcome::Failed("m-2".into());
        let prepared = Prepared {
            text: outcome.label(),
            next: Vec::new(),
            read: None,
        };
        let ahead = Speculation {
            plan_id: String::new(),
            steps: Vec::new(),
            nodes: Vec::new(),
            branches: vec![Branch {
                reply: tokio::spawn(std::future::ready(Ok(prepared))),
                outcome,
                next: None,
                objects: Default::default(),
            }],
            ahead: (1..=3)
                .map(|i| (format!("m-{i}"), ".map_get_pose".into()))
                .collect(),
            ..dispatched
        };
        let mut met = ahead.adopt(&plan, 1).unwrap();
        assert!(!met.awaits_success());
        let results = [state(0, Failed), state(1, Succeeded), state(2, Failed)];
        met.ended("p", &results, true, false);
        let mut branch = met.take_branch().unwrap();
        assert_eq!(branch.outcome.label(), "failed:p-2");
        assert_eq!(branch.reply().await.unwrap().text, "failed:m-2");
    }

    #[test]
    fn a_made_up_op_id_is_replaced_only_where_it_is_the_whole_id() {
        let reply = r#"{"a":{"var":"m-1","path":["x"]},"b":{"var":"m-10"}}"#;
        let renames = [("m-1".to_string(), "r-7".to_string())];
        assert_eq!(
            super::renamed(reply.into(), &renames),
            r#"{"a":{"var":"r-7","path":["x"]},"b":{"var":"m-10"}}"#
        );
    }

    #[test]
    fn a_tree_dispatches_if_any_node_is_a_do() {
        use serde_json::json;
        let nested =
            json!({"op": "sequence", "children": [{"op": "fallback", "children": [{"op": "do"}]}]});
        assert!(super::dispatches(&nested));
        let branch =
            json!({"op": "if", "then": {"op": "sequence", "children": []}, "else": {"op": "do"}});
        assert!(super::dispatches(&branch));
        assert!(super::dispatches(
            &json!({"op": "while", "body": {"op": "do"}})
        ));
        assert!(!super::dispatches(
            &json!({"op": "sequence", "children": []})
        ));
        assert!(!super::dispatches(&serde_json::Value::Null));
    }

    /// Scene's objects by region, as `state_context` lists them.
    fn objects(regions: &[(&str, &[&str])]) -> serde_json::Value {
        let listed = |ids: &[&str]| -> serde_json::Value {
            ids.iter()
                .map(|id| serde_json::json!({"id": id, "label": "toothpaste"}))
                .collect()
        };
        regions
            .iter()
            .map(|(region, ids)| (region.to_string(), listed(ids)))
            .collect()
    }

    /// Go to the kitchen, approach object `o1`, pick it up.
    fn fetch() -> serde_json::Value {
        use serde_json::json;
        let call =
            |cap: &str, args: serde_json::Value| json!({"op": "do", "cap": cap, "args": args});
        json!({"op": "sequence", "children": [
            call("nav2.navigation_navigate", json!({"goal": {"x": 1.0}})),
            call("scene.scene_goal_near", json!({"object_id": "o1"})),
            call("manipulation.manipulation_pick", json!({"object": "toothpaste"})),
        ]})
    }

    #[test]
    fn a_tree_relies_only_on_the_objects_it_names_staying_in_their_region() {
        let then = objects(&[("kitchen", &["o1", "o2"]), ("elsewhere", &[])]);
        let tree = fetch();
        let none = Default::default();
        assert!(super::moved(&tree, &then, &then, &none).is_empty());
        // Another object moving, or one appearing, changes nothing the tree read.
        let others = objects(&[("kitchen", &["o1", "o3"]), ("elsewhere", &["o2"])]);
        assert!(super::moved(&tree, &then, &others, &none).is_empty());
        let gone = objects(&[("kitchen", &["o2"]), ("elsewhere", &[])]);
        let moved = super::moved(&tree, &then, &gone, &none);
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].0, "o1");
        let elsewhere = objects(&[("kitchen", &["o2"]), ("bedroom", &["o1"])]);
        assert_eq!(super::moved(&tree, &then, &elsewhere, &none).len(), 1);
        // With no objects known now, Scene's state is unknown rather than changed.
        assert!(super::moved(&tree, &then, &serde_json::Value::Null, &none).is_empty());
        // An id inside a longer string is not a name.
        let tree = serde_json::json!({"op": "do", "cap": "x", "args": {"note": "near o1 here"}});
        assert!(super::moved(&tree, &then, &gone, &none).is_empty());
    }

    #[tokio::test]
    async fn an_object_reached_through_an_earlier_steps_output_is_checked_too() {
        use serde_json::json;
        // The search found o7, which the state the reply was written from did not list yet.
        let found = json!({"objects": [{"id": "o7", "label": "apple"}]}).to_string();
        let spec = Speculation {
            outputs: [("p-1".to_string(), found)].into(),
            ..three_steps()
        };
        let apple = json!({"var": "p-1", "path": ["objects", 0, "id"]});
        let call =
            |cap: &str, args: serde_json::Value| json!({"op": "do", "cap": cap, "args": args});
        let fetch = json!({"op": "sequence", "children": [
            call("scene.scene_goal_near", json!({"object_id": apple})),
            call("manipulation.manipulation_pick", json!({"object": "apple"})),
        ]});
        let reply = json!({"content": "", "rtdl": fetch}).to_string();
        let then = objects(&[("kitchen", &["o1"])]);
        let still = objects(&[("kitchen", &["o1", "o7"])]);
        let gone = objects(&[("kitchen", &["o1"])]);
        let (kept, note) = spec
            .validate(reply.clone(), &then, &still, None)
            .await
            .unwrap();
        assert_eq!((kept, note), (reply.clone(), None));
        let why = spec
            .validate(reply.clone(), &then, &gone, None)
            .await
            .unwrap_err();
        assert!(why.contains("o7, which an earlier step found"), "{why}");
        // A reference the outputs cannot answer, or one the tree binds itself, is left alone.
        assert_eq!(
            super::resolved(&json!({"var": "p-9", "path": ["x"]}), &spec.outputs)["var"],
            "p-9"
        );
        let bound = json!({"op": "sequence", "children": [
            {"op": "do", "cap": "x", "bind": "p-1", "args": {}},
            call("y", json!({"object_id": apple}))]});
        assert_eq!(
            super::resolved(&bound, &spec.outputs)["children"][1]["args"]["object_id"]["var"],
            "p-1"
        );
    }

    #[test]
    fn a_tree_is_cut_before_the_node_that_names_a_moved_object() {
        let moved = [("o1".to_string(), "o1 is gone".to_string())];
        let mut tree = fetch();
        assert_eq!(super::cut(&mut tree, &moved, &Default::default()), Some(1));
        assert_eq!(tree["children"].as_array().unwrap().len(), 1);
        assert_eq!(tree["children"][0]["cap"], "nav2.navigation_navigate");
        // What is left only reads, so the tree stays whole and is not used.
        let reads = ["navigation_navigate".to_string()].into_iter().collect();
        let mut tree = fetch();
        assert_eq!(super::cut(&mut tree, &moved, &reads), None);
        assert_eq!(tree, fetch());
        // Nothing is left before the first node that names it.
        let mut tree = fetch();
        tree["children"].as_array_mut().unwrap().remove(0);
        assert_eq!(super::cut(&mut tree, &moved, &Default::default()), None);
        let mut lone = fetch()["children"][1].clone();
        assert_eq!(super::cut(&mut lone, &moved, &Default::default()), None);
    }

    #[test]
    fn an_object_answers_a_search_as_scenes_find_matches_it() {
        assert!(super::answers("red_bull", "red bull"));
        assert!(!super::answers("red_bell_pepper", "red bull"));
        assert!(super::answers("red_bell_pepper", "pepper"));
        assert!(super::answers("trash_bin", "kitchen trash bin"));
        assert!(!super::answers("hand_towel", "fabric"));
        assert!(!super::answers("hand_towel", ""));
    }

    #[tokio::test]
    async fn a_search_planned_before_scene_listed_more_objects_is_not_used() {
        use serde_json::json;
        let listed = |labels: &[(&str, &str)]| -> serde_json::Value {
            let mut regions = serde_json::Map::new();
            for (region, label) in labels {
                let entry = regions.entry(region.to_string()).or_insert(json!([]));
                let id = format!("o{}", entry.as_array().unwrap().len());
                entry
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"id": id, "label": label}));
            }
            regions.into()
        };
        let then = listed(&[("laundry", "washing_machine")]);
        let now = listed(&[("laundry", "washing_machine"), ("laundry", "hand_towel")]);
        assert_eq!(super::listed_since(&then, &now), ["hand_towel in laundry"]);
        // A new id for an object listed before is not a new object.
        let again = json!({"laundry": [{"id": "o9", "label": "washing_machine"}]});
        assert!(super::listed_since(&then, &again).is_empty());
        let call = |cap: &str| json!({"op": "do", "cap": cap, "args": {}});
        let search = json!({"op": "sequence", "children": [
            call("nav2.navigation_navigate"), call("scene.scene_find"), call("tiago_camera.camera_snapshot")]});
        let deliver = json!({"op": "sequence", "children": [call("nav2.navigation_navigate")]});
        let reply = |tree: &serde_json::Value| json!({"content": "", "rtdl": tree}).to_string();
        let spec = three_steps();
        assert!(
            spec.validate(reply(&search), &then, &now, None)
                .await
                .is_err()
        );
        let delivered = spec.validate(reply(&deliver), &then, &now, None).await;
        assert_eq!(delivered.unwrap().1, None);
        let off = Speculation {
            read_set: false,
            ..spec
        };
        assert!(
            off.validate(reply(&search), &then, &now, None)
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn a_reply_naming_a_moved_object_is_cut_only_with_read_set_on() {
        let reply = serde_json::json!({"content": "", "rtdl": fetch()}).to_string();
        let then = objects(&[("kitchen", &["o1"])]);
        let gone = objects(&[("kitchen", &["o2"])]);
        let spec = three_steps();
        let (kept, note) = spec
            .validate(reply.clone(), &then, &then, None)
            .await
            .unwrap();
        assert_eq!((kept.as_str(), note), (reply.as_str(), None));
        let (cut, note) = spec
            .validate(reply.clone(), &then, &gone, None)
            .await
            .unwrap();
        let cut: serde_json::Value = serde_json::from_str(&cut).unwrap();
        assert_eq!(cut["rtdl"]["children"].as_array().unwrap().len(), 1);
        assert!(note.is_some());
        let off = Speculation {
            read_set: false,
            ..spec
        };
        assert_eq!(
            off.validate(reply.clone(), &then, &gone, None)
                .await
                .unwrap(),
            (reply, None)
        );
    }

    /// A sequence of a `find` bound as `found` and a `say`, for `inline_next`.
    fn found_then_say() -> (Plan, crate::pb::pilot::Task) {
        let step = |index: u32, bind: &str| RtdlNode {
            node_kind: RTDL_DO,
            op_id: format!("p-{index}"),
            bind: bind.into(),
            call: Some(CapabilityCall {
                contract_id: "robonix/system/scene/find".into(),
                args_json: "{}".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let root = RtdlNode {
            node_kind: RTDL_SEQUENCE,
            children: vec![1, 2],
            ..Default::default()
        };
        let plan = Plan {
            plan_id: "p".into(),
            nodes: vec![root, step(1, "found"), step(2, "")],
            ..Default::default()
        };
        let task = crate::pb::pilot::Task {
            text: "bring the cup".into(),
            context_json: r#"{"speculate": true, "inline_next": true}"#.into(),
            ..Default::default()
        };
        (plan, task)
    }

    #[test]
    fn inline_situations_name_the_tree_outputs_by_op_id() {
        use serde_json::json;
        let (plan, _) = found_then_say();
        let reference = |name: &str| json!({"var": name, "path": ["objects"]});
        let next = json!([
            {"when": "", "reply": {"content": "", "rtdl": {"op": "do", "description": "pick",
                "cap": "pick", "args": {"object": reference("found")}}}},
            // A reply that binds `found` itself means its own step by it.
            {"when": "again", "reply": {"content": "", "rtdl": {"op": "sequence", "children": [
                {"op": "do", "description": "look", "cap": "find", "args": {}, "bind": "found"},
                {"op": "do", "description": "pick", "cap": "pick",
                 "args": {"object": reference("found")}}]}}},
        ]);
        let situations = super::inline_situations(&plan, &next).unwrap();
        assert_eq!(
            situations[0]["reply"]["rtdl"]["args"]["object"],
            reference("p-1")
        );
        assert_eq!(
            situations[1]["reply"]["rtdl"]["children"][1]["args"]["object"],
            reference("found")
        );
    }

    #[test]
    fn inline_next_prepares_nothing_without_situations_or_a_decision_model() {
        let (plan, task) = found_then_say();
        for next in [serde_json::json!([]), serde_json::Value::Null] {
            assert!(super::inline_situations(&plan, &next).is_none());
        }
        // The tests run with no decision model, which alone can pick a situation.
        let next = serde_json::json!([{"when": "", "reply": {"content": ""}}]);
        assert!(Speculation::inline(&plan, &task, 1, &next, Default::default(), None).is_none());
    }

    #[test]
    fn memory_risk_floor_promotes_low_global_failure_step_into_d3_budget() {
        let mut timings = super::Timings::default();
        for _ in 0..20 {
            timings.experience.finished("x.manipulation_place", false);
        }
        assert!(timings.experience.failure_rate("x.manipulation_place") < super::MIN_FAILURE_RATE);
        let plan = Plan {
            plan_id: "p1".into(),
            nodes: vec![RtdlNode {
                node_kind: RTDL_DO,
                op_id: "op-place".into(),
                description: "place on cooking table".into(),
                call: Some(CapabilityCall {
                    provider_id: "x".into(),
                    contract_id: "robonix/skill/manipulation/place".into(),
                    args_json: r#"{"target":"cooking table"}"#.into(),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let steps = super::steps_in_order(&plan);
        assert!(
            super::failures_to_prepare(&timings, &plan, &steps, true, &HashMap::new()).is_empty(),
            "without memory floor, place should be below budget threshold"
        );
        let floors = HashMap::from([("op-place".to_string(), 0.375)]);
        let boosted = super::failures_to_prepare(&timings, &plan, &steps, true, &floors);
        assert_eq!(boosted.len(), 1);
        assert_eq!(boosted[0].0, "op-place");
        assert!((boosted[0].1 - 0.375).abs() < 1e-6);
    }

    #[test]
    fn narrow_choose_criteria_disambiguates_category_siblings() {
        let listed = vec![
            (
                "id0".into(),
                "tv stand in living room (on the saved map, not seen since)".into(),
            ),
            (
                "id1".into(),
                "cornflakes in living room (on the saved map, not seen since)".into(),
            ),
            ("id2".into(), "instant_noodles in living room".into()),
            ("id3".into(), "cornflakes in living room".into()),
        ];
        let priors = HashMap::from([("food".to_string(), "cornflakes".to_string())]);
        let narrowed =
            super::narrow_choose_criteria("a food item in the living room", &listed, &priors)
                .expect("should narrow to freshly seen cornflakes");
        assert_eq!(narrowed.len(), 2);
        assert!(
            narrowed.contains_key("3"),
            "prefers freshly seen index 3 over restored index 1"
        );
        assert!(narrowed.contains_key("none"));

        let unrelated = super::narrow_choose_criteria("a drink in the kitchen", &listed, &priors);
        assert!(unrelated.is_none());
    }

    #[tokio::test]
    async fn adopted_speculation_detects_missing_risky_failure_branch() {
        let mut spec = three_steps();
        spec.branches
            .retain(|b| matches!(b.outcome, Outcome::Succeeded | Outcome::Stopped));
        let mut g = super::D3MemoryGuidance::default();
        assert!(!spec.missing_risky_failure(&g));
        // p-2 is in spec.steps (1..=3 -> p-1, p-2, p-3)
        g.op_failure_floors.insert("p-2".into(), 0.5);
        assert!(spec.missing_risky_failure(&g));
        // three_steps() includes Failed("p-2"), so nothing is missing there.
        let with_fail = three_steps();
        assert!(!with_fail.missing_risky_failure(&g));
    }

    #[tokio::test]
    async fn decision_model_post_retries_once_on_transient_drop() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            // 1st connection: drop immediately before sending HTTP response.
            if let Ok((stream, _)) = listener.accept().await {
                drop(stream);
            }
            // 2nd connection: return valid decision JSON.
            if let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).await;
                let body = r#"{"answers":{"q":{"type":"choice","choice":"0","probabilities":{"0":0.95,"none":0.05}}}}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });

        let model = super::DecisionModel {
            http: reqwest::Client::new(),
            url: format!("http://{addr}/decide"),
            model: "test".into(),
            key: None,
        };
        let ans = model
            .post(&serde_json::json!({"model": "test", "state": {}, "questions": {"q": {}}}))
            .await
            .expect("retry should recover from immediate drop");
        assert_eq!(ans["choice"], "0");
        let _ = server.await;
    }
}
