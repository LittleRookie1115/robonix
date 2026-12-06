//! Task memory (`"task_memory"` in a task's `context_json`; the README says
//! what it keeps and when a kept reply serves). A kept reply holds what its run
//! found out: the objects it met, goals worked out from places, values it then
//! said. Each is bound to this run or refuses the reply, since a stale one is a
//! wrong action or a wrong answer.

use crate::experience::distance;
use crate::pb::pilot::rtdl_node_state::RtdlNodeStateEnum;
use crate::pb::pilot::{Plan, RtdlNodeState};
use crate::planner::{ExecutorConn, RTDL_DO};
use crate::state_context::{self, SceneProviders};
use crate::tasks::{DONE, TaskTable};
use crate::watch::position;
use robonix_scribe::{info, warn};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

mod clauses;
mod curation;
mod subtasks;
use clauses::Clause;
use curation::{Lesson, Recovery};
use subtasks::{Subtask, SubtaskProgram};

/// A point on the map.
type Point = (f64, f64);
/// Spans of a kept command and what a new one has in their place.
type Spans = Vec<(String, String)>;
/// T1 goal choices made ahead of time, by phase key: the candidate descriptions
/// they were made for, and the chosen index or why none was.
type SubtaskChoices = HashMap<String, (Vec<String>, Result<usize, String>)>;

/// At most this many spans may differ between a kept command and a new one.
const MAX_SPANS: usize = 3;
/// A differing span has at most this many words on either side.
const MAX_SPAN_WORDS: usize = 4;
/// Kept runs per command; older ones are dropped.
const KEEP: usize = 3;
/// Kept runs in all; the oldest are dropped.
const MAX_RUNS: usize = 200;
/// A navigation goal this close to a place's goal goes to that place.
const SAME_GOAL_M: f64 = 0.3;
/// A navigation goal this close to where the kept task began returns there.
const HOME_M: f64 = 0.5;
/// Words a differing span may not hold: a changed action or relation is
/// another task, not the same one with other entities.
const NOT_ENTITIES: &[&str] = &[
    "a",
    "an",
    "the",
    "it",
    "me",
    "him",
    "her",
    "them",
    "and",
    "then",
    "to",
    "from",
    "in",
    "into",
    "on",
    "onto",
    "at",
    "of",
    "for",
    "with",
    "take",
    "grasp",
    "get",
    "fetch",
    "bring",
    "give",
    "deliver",
    "put",
    "place",
    "throw",
    "find",
    "locate",
    "look",
    "meet",
    "say",
    "tell",
    "greet",
    "introduce",
    "follow",
    "guide",
    "lead",
    "go",
    "navigate",
    "count",
    "answer",
    "ask",
    "salute",
    "describe",
];
/// Keys of arguments whose text is said to a person.
const SAID: &[&str] = &["text", "message", "say", "speech", "utterance"];
/// Words a count may be said in ("one" is left out: "the red one").
const NUMBERS: &[&str] = &[
    "zero", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve",
];
/// Keys whose values name parts of the tree rather than the world, which
/// spans are not put into.
const STRUCTURE: &[&str] = &["op", "cap", "bind", "var", "op_id"];
/// Hypernym category words that Scene `find` does not match directly.
const CATEGORY_WORDS: &[&str] = &[
    "food",
    "foods",
    "drink",
    "drinks",
    "beverage",
    "beverages",
    "snack",
    "snacks",
    "fabric",
    "fabrics",
    "clothing",
    "clothes",
    "toy",
    "toys",
    "fruit",
    "fruits",
    "cleaning supply",
    "cleaning supplies",
    "dish",
    "dishes",
    "cutlery",
    "kitchenware",
    "tableware",
];

/// What the decision model is asked where programs for a clause fared alike
/// but do different steps.
const CHOOSE_PROGRAM: &str = "A robot is to carry out one clause of a command (\"clause\") with steps it \
ran for such a clause before. Each option lists such steps, in order, by their kind. Which option is the \
most likely to carry the clause out?";

/// Serialises saving across a process's turns, each of which reads the store,
/// adds its run and writes it back.
static SAVING: Mutex<()> = Mutex::new(());

/// Which memory a task uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// One kept run's replies, as long as each tree ends as it did there and
    /// without a failure.
    Paths,
    /// Any kept run's next reply where its trees so far ran the same steps as
    /// this run's and ended as they did, failures included.
    Programs,
    /// As [`Mode::Programs`], without a kept run's trees in which a step
    /// failed, and where no kept run serves the whole command, the steps a
    /// kept run made for a clause serve that clause of this one.
    Clauses,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Paths => "paths",
            Self::Programs => "programs",
            Self::Clauses => "clauses",
        }
    }
}

/// Template-free subtask abstraction mode (`"memory_subtasks"` in `context_json`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum SubtaskMode {
    /// Disabled: use `clauses.rs` only (identical to m86s2).
    #[default]
    Off,
    /// Use fast-path `clauses.rs` first; fall back to template-free subtasks on free-form commands.
    Fallback,
    /// Bypass `clauses.rs` and `align()` completely; route strictly through template-free subtasks.
    Only,
}

impl SubtaskMode {
    fn parse(val: &Value) -> Self {
        match val {
            Value::Bool(true) => Self::Fallback,
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "fallback" | "auto" | "true" => Self::Fallback,
                "only" | "strict" => Self::Only,
                _ => Self::Off,
            },
            _ => Self::Off,
        }
    }
}

/// One tree a task dispatched, as kept.
#[derive(Serialize, Deserialize, Clone, Default, Debug, PartialEq)]
struct Segment {
    /// The reply that dispatched it, as replayed.
    reply: String,
    /// Its `do` steps' op_ids, in node order.
    op_ids: Vec<String>,
    /// Their capabilities.
    contracts: Vec<String>,
    /// How each `do` step ended: ok, empty (a find that found nothing), failed,
    /// canceled or skipped; empty until the tree ends.
    signature: Vec<String>,
    /// Names its steps heard (`name` fields): a replay must hear the same, and
    /// a later reply saying one would repeat it from this run.
    heard: Vec<String>,
    /// Labels its steps found, which a later reply saying them would repeat.
    found: Vec<String>,
    /// Scene object ids the state view or earlier steps had listed, with labels.
    labels: HashMap<String, String>,
    /// Place and region names (lower case) with their goal on the map.
    places: HashMap<String, Point>,
    /// Where the robot was on the map when the tree went out, if the state view knew.
    robot: Option<Point>,
    /// Whether the reply came from memory.
    #[serde(default)]
    reused: bool,
    /// Its plan's id and the node indices of its `do` steps.
    #[serde(skip)]
    plan: Option<(String, Vec<u32>)>,
}

/// A finished task's trees, as kept.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct Episode {
    /// The command, as the task's first message gave it.
    command: String,
    /// Its trees, in the order they went out.
    segments: Vec<Segment>,
    /// When it was kept, in Unix seconds, so that runs found broken afterwards
    /// can be told apart.
    when: f64,
    /// Template-free parameterized subtasks abstracted during curation (optional
    /// for backward compatibility with older stores).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    subtasks: Vec<Subtask>,
}

/// The kept runs of one mode, as saved in the sessions root.
#[derive(Serialize, Deserialize, Default)]
struct Store {
    /// Oldest first.
    episodes: Vec<Episode>,
    /// Clause programs served whose steps failed, oldest first, kept or not
    /// ([`Mode::Clauses`]): a program that keeps failing is no longer served.
    #[serde(default)]
    failed: Vec<Failed>,
    /// Distilled environment/skill lessons from post-task curation.
    #[serde(default)]
    lessons: Vec<Lesson>,
    /// Verified failure-recovery segments from post-task curation.
    #[serde(default)]
    recoveries: Vec<Recovery>,
    /// Per-(contract, place) execution failure/stop counters for D3 branch risk budgeting.
    #[serde(default)]
    step_risks: Vec<RiskStat>,
}

/// Per-(contract, place) failure or read-set stop statistics stored across turns
/// so D3 can boost branch budget for locally risky actions (e.g. `place` on a full table).
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
struct RiskStat {
    /// Short capability name (`"place"`, `"pick"`, `"navigate"`, `"goal_near"`, or `"stop"`).
    contract: String,
    /// Normalized target placement, room, or object name.
    place: String,
    /// Number of failed (or stopped) attempts observed.
    failures: u32,
    /// Total attempts observed.
    total: u32,
}

/// A served clause program whose steps failed.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Failed {
    /// What the program does ([`Program::shape`]), which every program doing
    /// the same shares its record by.
    shape: String,
    /// The places its clauses named where it failed ([`place_of`]), which
    /// its record there is kept by too; empty for none.
    #[serde(default)]
    place: String,
    /// When, in Unix seconds.
    when: f64,
}

/// How programs of one shape fared: kept runs that made one, and served ones that failed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Record {
    /// Kept runs whose steps for the clauses make a program of this shape (each ended well).
    kept: u32,
    /// Served programs of this shape whose steps failed.
    failed: u32,
}

impl Record {
    /// How likely a program of this shape is to end well, the kept runs and
    /// failures counted with one of each added.
    fn score(self) -> f64 {
        (self.kept as f64 + 1.0) / ((self.kept + self.failed) as f64 + 2.0)
    }

    /// Whether programs of this shape are no longer served: they failed at
    /// least twice and more often than kept runs made them.
    fn retired(self) -> bool {
        self.failed >= 2 && self.failed > self.kept
    }

    /// How likely a program of this shape is to end well at a place where
    /// `local` is its record: the counts there, with this record (the shape's
    /// anywhere) weighing as much as two runs there.
    fn score_at(self, local: Record) -> f64 {
        (local.kept as f64 + 2.0 * self.score()) / ((local.kept + local.failed) as f64 + 2.0)
    }
}

/// The key of a shape's record at a place.
fn at_place(shape: &str, place: &str) -> String {
    format!("{shape} @ {place}")
}

/// The places clauses `range` of `clauses` name, as `places` knows them
/// ("dishwasher", "kitchen"), joined; empty where they name none.
fn place_of(
    clauses: &[Clause],
    range: std::ops::RangeInclusive<usize>,
    places: &HashMap<String, Point>,
) -> String {
    let mut named: Vec<&str> = range
        .filter_map(|k| clauses.get(k))
        .flat_map(|c| c.names().iter())
        .filter(|name| places.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    named.sort();
    named.dedup();
    named.join(" + ")
}

/// A kept run that can serve this command, with the spans to put in.
#[derive(Clone, Debug)]
struct Aligned {
    /// The kept run.
    episode: Episode,
    /// Each span of its command and what this command has there instead.
    spans: Vec<(String, String)>,
}

/// What a served tree is made from.
struct Source<'a> {
    /// The kept run.
    episode: &'a Episode,
    /// The kept tree it comes from, an index into the run's segments.
    segment: usize,
    /// The reply to bind: the kept tree's, or a tree of its steps for one clause.
    reply: Value,
    /// The spans to put in.
    spans: Vec<(String, String)>,
    /// Whether it is the kept tree whole, which may name earlier kept steps.
    whole: bool,
    /// The kept steps it names outside itself, each with this run's step in its place.
    ops: HashMap<String, String>,
    /// Extra allowed map places (e.g. dynamically mapped trash bin) accepted by `Places::named` and `own_names`.
    extra_places: Vec<String>,
}

/// A kept run's steps for a run of clauses of its command (one, or several the
/// planner wrote together), which can serve those clauses of another command.
#[derive(Clone, Debug)]
struct Program {
    /// The kept run, an index into `TaskMemory::kept`.
    episode: usize,
    /// Its first clause, an index into the kept command's clauses.
    clause: usize,
    /// Its last clause; the number of the kept command's clauses for its return.
    last: usize,
    /// Its steps, tree by tree: each tree's index in the run and the steps of
    /// it (numbered as in the tree) that served the clauses. Each part is
    /// served as a tree of its own ([`clauses::slice`]), the next only if the
    /// last ended as it did in the kept run.
    parts: Vec<(usize, Vec<usize>)>,
    /// For each part, the first and last kept clause its steps served: a
    /// clause counts as served once the part doing it is, so that what a
    /// program stopped before is left to other programs.
    covers: Vec<(usize, usize)>,
    /// What it does: its clauses' kinds of action and its steps' kinds, in
    /// order. Programs of one shape share their [`Record`].
    shape: String,
    /// The places its kept clauses named ([`place_of`]), where its kept run
    /// counts to its shape's record too.
    place: String,
}

/// The tree task memory will serve after the one just dispatched, where the
/// clause after it has no program: the planner's reply for that clause can be
/// asked for now, while both trees run ([`crate::speculation::Speculation::start`]).
pub(crate) struct Foresight {
    /// What the planner is told of that tree, to write its reply for after it.
    pub(crate) note: String,
    /// The op_ids its steps had in the kept run, in order, standing for those
    /// they will get.
    pub(crate) op_ids: Vec<String>,
}

/// A task's memory while its turn runs.
pub(crate) struct TaskMemory {
    /// Which memory the task uses.
    mode: Mode,
    /// The task's command, which this run is kept under.
    command: String,
    /// The task the command's message is filed under, which served replies name.
    task_id: String,
    /// The session's user messages when the turn began; another one stops memory.
    messages: usize,
    /// The decision model's threshold for picking an object (`tau_choice`).
    tau: f64,
    /// The kept runs that can serve this command, best first.
    aligned: Vec<Aligned>,
    /// This run's trees so far.
    run: Vec<Segment>,
    /// Every step's output this turn, by op_id.
    outputs: HashMap<String, String>,
    /// The label each object word of this command stands for this turn
    /// ([`TaskMemory::label_for`]), with the picked object's id where the
    /// decision model picked one, so that every tree takes the same.
    labels_for: HashMap<String, (Option<String>, String)>,
    /// The kept runs' Scene object ids bound this turn to this run's (keyed by
    /// the kept run and the id), so that every tree binds them alike and no two
    /// of one kept run become one.
    bound: HashMap<String, String>,
    /// Every kept run, for their clauses ([`Mode::Clauses`]; else none).
    kept: Vec<Episode>,
    /// The kept runs' steps for their clauses, which can serve clauses of this command.
    programs: Vec<Program>,
    /// How programs fared, by shape.
    records: HashMap<String, Record>,
    /// For each clause whose best programs fared alike but do different steps,
    /// the shape the decision model chose, if it chose one; asked once a turn.
    chosen: HashMap<usize, Option<String>>,
    /// The program whose part was served and not dispatched yet, with the
    /// places this command's clauses it serves name.
    serving_program: Option<(usize, String)>,
    /// This run's trees served by clause programs: the tree, the program and
    /// the places its clauses here name.
    served_programs: Vec<(usize, usize, String)>,
    /// Whether a reply was served and not dispatched yet.
    serving: bool,
    /// Whether the reply served last was a kept run's whole tree.
    served_whole: bool,
    /// Why memory stopped serving this run, once it has.
    stopped: Option<String>,
    /// Why memory stopped serving whole kept runs, where it may still serve clauses.
    whole_stopped: Option<String>,
    /// The clauses of this command memory refused this turn, logged once each.
    refused: HashSet<usize>,
    /// The programs served this turn, not served again.
    tried: HashSet<usize>,
    /// The clauses a program was served for this turn: another is not, for
    /// what the first left undone is the planner's.
    served_clauses: HashSet<usize>,
    /// The program being served part by part: its index, its next part, the
    /// clause of this command it serves, and its spans.
    in_clause: Option<(usize, usize, usize, Spans)>,
    /// The clauses of this command the reply served last serves, until Scene's check passes it.
    serving_clauses: Vec<usize>,
    /// Where this run's robot was when the task began, if the state view knew.
    began_at: Option<Point>,
    /// Whether post-task slow-model curation and strict serving guards are active.
    curate: bool,
    /// Whether state-view efficiency and Tree 0 cold-start/cross-domain gates are active.
    state_gate: bool,
    /// Whether adjacent bindable single-part clause programs are merged into one tree.
    merge_clauses: bool,
    /// Whether distilled lessons are injected into slow-model and D3 context (Orbit B).
    use_lessons: bool,
    /// Whether curated failure recoveries are served after a failed tree.
    use_recovery: bool,
    /// Recovery indices already tried this turn.
    tried_recoveries: HashSet<usize>,
    /// Whether ready D3 replies take precedence over memory on Tree 1+.
    after_d3: bool,
    /// Whether memory T1 screening overlaps with tree execution and reuses fresh state objects.
    overlap: bool,
    /// Background task pre-computing T1 shape choices (`self.chosen`) while a tree executes.
    prefetch: Option<tokio::task::JoinHandle<HashMap<usize, Option<String>>>>,
    /// Distilled lessons loaded from the store.
    lessons: Vec<Lesson>,
    /// Curated failure recoveries loaded from the store.
    recoveries: Vec<Recovery>,
    /// Skip memory/recovery fallback right after a tree that had physical `failed`/`canceled` steps.
    skip_after_fail: bool,
    /// Feed per-(contract, place) memory risk into D3 failure/stop branch budgeting.
    d3_risk: bool,
    /// Append compact memory hints to D3 success and failure/stop hypothesis prompts.
    d3_hints: bool,
    /// Pass verified concrete category priors from memory to D3's `choose_objects`.
    d3_choose: bool,
    /// Per-(contract, place) failure/stop stats loaded from the store.
    step_risks: Vec<RiskStat>,
    /// Normalized places where served clause programs previously failed.
    failed_places: HashSet<String>,
    /// Template-free subtask engine mode (`"memory_subtasks"`).
    subtask_mode: SubtaskMode,
    /// Executable subtask programs indexed from `kept` episodes.
    subtask_programs: Vec<SubtaskProgram>,
    /// Subtask program indices already tried this turn.
    tried_subtasks: HashSet<usize>,
    /// Execution phases already served by template-free subtasks this turn.
    served_subtask_phases: HashSet<String>,
    /// Pending subtask phase awaiting Scene check before committing to `served_subtask_phases`.
    serving_subtask_phase: Option<String>,
    /// Pending subtask `(shape, place)` awaiting dispatch to track failure records.
    serving_subtask_shape: Option<(String, String)>,
    /// Dispatched subtask trees `(run_index, shape, place)` for failure accounting.
    served_subtask_shapes: Vec<(usize, String, String)>,
    /// Background task pre-computing upcoming `SubtaskMode::Only` T1 goal choices.
    subtask_prefetch: Option<tokio::task::JoinHandle<SubtaskChoices>>,
    /// Harvested `SubtaskMode::Only` T1 goal choices keyed by `phase.key()`.
    prefetched_subtasks: SubtaskChoices,
}

fn log(event: Value) {
    info!(
        "[pilot/segue] {}",
        json!({"event": "task_memory", "detail": event})
    );
}

impl TaskMemory {
    /// The memory a task's `context_json` asks for, if any, with the kept runs
    /// that can serve `command`, best first: the same command, then fewer
    /// differing spans, then the newest. `tasks` has the command's message.
    pub(crate) fn of(context_json: &str, command: &str, tasks: &TaskTable) -> Option<Self> {
        let context: Value = serde_json::from_str(context_json).unwrap_or_default();
        let mode = match context["task_memory"].as_str()? {
            "paths" => Mode::Paths,
            "programs" => Mode::Programs,
            "clauses" => Mode::Clauses,
            _ => return None,
        };
        let store = load(&path(mode)).unwrap_or_else(|why| {
            warn!("[pilot/segue] task memory not read: {why}");
            Store::default()
        });
        let kept = store.episodes.len();
        let all = if mode == Mode::Clauses {
            store.episodes.clone()
        } else {
            Vec::new()
        };
        let curate = context["curate_memory"].as_bool().unwrap_or(false);
        let state_gate = context["memory_state_gate"].as_bool().unwrap_or(false);
        let merge_clauses = context["memory_merge_clauses"].as_bool().unwrap_or(false);
        let use_lessons = context["memory_lessons"].as_bool().unwrap_or(false);
        let use_recovery = context["memory_recovery"].as_bool().unwrap_or(false);
        let after_d3 = context["memory_after_d3"].as_bool().unwrap_or(false);
        let overlap = context["memory_overlap"].as_bool().unwrap_or(false);
        let skip_after_fail = context["memory_skip_after_fail"].as_bool().unwrap_or(false);
        let d3_risk = context["memory_d3_risk"].as_bool().unwrap_or(false);
        let d3_hints = context["memory_d3_hints"].as_bool().unwrap_or(false);
        let d3_choose = context["memory_d3_choose"].as_bool().unwrap_or(false);
        let subtask_mode = SubtaskMode::parse(&context["memory_subtasks"]);
        let lessons = store.lessons;
        let recoveries = store.recoveries;
        let step_risks = store.step_risks;
        let failed_places: HashSet<String> = store
            .failed
            .iter()
            .map(|f| norm_label(&f.place))
            .filter(|p| !p.is_empty())
            .collect();
        let programs = programs(&all);
        let subtask_programs = if subtask_mode != SubtaskMode::Off {
            subtasks::index_programs(&all)
        } else {
            Vec::new()
        };
        let records = records(&programs, &subtask_programs, &store.failed);
        let mut aligned: Vec<(usize, Aligned)> = store
            .episodes
            .into_iter()
            .enumerate()
            .filter_map(|(at, episode)| {
                let spans = align(&episode.command, command)?;
                handled(&episode, &spans).then_some((at, Aligned { episode, spans }))
            })
            .collect();
        aligned.sort_by_key(|(at, a)| (a.spans.len(), Reverse(*at)));
        let aligned: Vec<Aligned> = aligned.into_iter().map(|(_, a)| a).collect();
        log(json!({
            "what": "lookup", "mode": mode.label(), "kept": kept,
            "aligned": aligned.iter().map(|a| json!({"spans": a.spans, "segments": a.episode.segments.len()}))
                .collect::<Vec<_>>(),
            "clause_programs": programs.len(),
            "subtask_programs": subtask_programs.len(),
            "failed": store.failed.len(),
            "retired": records.iter().filter(|(_, r)| r.retired()).map(|(shape, _)| shape).collect::<Vec<_>>(),
        }));
        Some(Self {
            mode,
            command: command.to_string(),
            task_id: tasks
                .messages
                .last()
                .map(|m| m.task.clone())
                .unwrap_or_default(),
            messages: tasks.messages.len(),
            tau: context["tau_choice"]
                .as_f64()
                .unwrap_or(crate::speculation::TAU_CHOICE),
            aligned,
            run: Vec::new(),
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: all,
            programs,
            records,
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: Vec::new(),
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: Vec::new(),
            began_at: None,
            curate,
            state_gate,
            merge_clauses,
            use_lessons,
            use_recovery,
            tried_recoveries: HashSet::new(),
            after_d3,
            overlap,
            prefetch: None,
            lessons,
            recoveries,
            skip_after_fail,
            d3_risk,
            d3_hints,
            d3_choose,
            step_risks,
            failed_places,
            subtask_mode,
            subtask_programs,
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        })
    }

    /// Every step's output this turn, by op_id, for filling in references.
    fn skip_after_fail_triggered(&self) -> bool {
        if !self.skip_after_fail {
            return false;
        }
        // Look back past any trailing read-only diagnostic tree (e.g. snapshot / get_pose)
        // so D3 does not hijack a multi-step failure diagnosis & recovery flow.
        let is_diag = |c: &str| {
            matches!(
                short_contract(c),
                "snapshot"
                    | "depth_snapshot"
                    | "get_pose"
                    | "get_object_context"
                    | "get_robot_context"
                    | "list_objects"
                    | "list_regions"
                    | "get_scene_graph"
            )
        };
        let last_acting = self
            .run
            .iter()
            .rev()
            .find(|seg| seg.contracts.is_empty() || !seg.contracts.iter().all(|c| is_diag(c)));
        last_acting.is_some_and(|seg| {
            seg.signature
                .iter()
                .any(|s| s == "failed" || s == "canceled")
        })
    }

    pub(crate) fn outputs(&self) -> &HashMap<String, String> {
        &self.outputs
    }

    /// Whether ready D3 prepared replies take precedence over memory on Tree 1+.
    pub(crate) fn after_d3(&self) -> bool {
        self.after_d3
    }

    /// Opportunistically harvest finished background T1 choices without waiting.
    pub(crate) fn try_harvest_prefetch(&mut self) {
        if self.prefetch.as_ref().is_some_and(|h| h.is_finished())
            && let Some(handle) = self.prefetch.take()
            && let Ok(Some(choices)) = futures_util::FutureExt::now_or_never(handle).transpose()
        {
            for (k, v) in choices {
                self.chosen.entry(k).or_insert(v);
            }
        }
        if self
            .subtask_prefetch
            .as_ref()
            .is_some_and(|h| h.is_finished())
            && let Some(handle) = self.subtask_prefetch.take()
            && let Ok(Some(choices)) = futures_util::FutureExt::now_or_never(handle).transpose()
        {
            for (k, v) in choices {
                self.prefetched_subtasks.insert(k, v);
            }
        }
    }

    /// Pre-compute T1 shape selections (`choose`) 鈥?or multi-candidate `SubtaskMode::Only`
    /// goal selections 鈥?in the background while the currently dispatched tree executes.
    pub(crate) fn start_prefetch(&mut self, state: &Value) {
        if !self.overlap || self.mode != Mode::Clauses || self.stopped.is_some() {
            return;
        }
        self.try_harvest_prefetch();
        if self.subtask_mode == SubtaskMode::Only {
            if self.subtask_prefetch.is_some() || self.subtask_programs.is_empty() {
                return;
            }
            let entities =
                subtasks::extract_entities(&self.command, state, &self.kept, &self.lessons);
            let mut jobs: Vec<(subtasks::Phase, Vec<subtasks::GoalCandidate>)> = Vec::new();
            for upcoming in [subtasks::Phase::AfterPick, subtasks::Phase::AfterFind] {
                if entities.asks_qa || entities.objects.is_empty() {
                    continue;
                }
                if self.served_subtask_phases.contains(upcoming.key())
                    || self.prefetched_subtasks.contains_key(upcoming.key())
                {
                    continue;
                }
                let cands = subtasks::build_candidates_for_run(
                    &self.command,
                    upcoming,
                    &entities,
                    &self.subtask_programs,
                    state,
                    &self.served_subtask_phases,
                    &self.run,
                    &self.outputs,
                );
                // Single-candidate phases use `can_fast_select_single` in 0ms; only
                // prefetch genuinely multi-candidate T1 choices.
                if cands.len() >= 2 {
                    jobs.push((upcoming, cands));
                }
            }
            if jobs.is_empty() {
                return;
            }
            let cmd = self.command.clone();
            let run_snap = self.run.clone();
            let tau = self.tau;
            log(json!({
                "what": "subtask_prefetch_start",
                "tree": self.run.len(),
                "phases": jobs.iter().map(|(p, _)| p.key()).collect::<Vec<_>>(),
            }));
            self.subtask_prefetch = Some(tokio::spawn(async move {
                let mut out = HashMap::new();
                for (phase, cands) in jobs {
                    let descs: Vec<String> = cands.iter().map(|c| c.description.clone()).collect();
                    let res =
                        subtasks::select_goal_with_t1(&cmd, &run_snap, phase, &cands, tau).await;
                    out.insert(phase.key().to_string(), (descs, res));
                }
                out
            }));
            return;
        }
        if self.prefetch.is_some() {
            return;
        }
        let clauses = clauses::split(&self.command);
        if clauses.is_empty() {
            return;
        }
        let places = self.places_now(state);
        let done = clauses::done(&clauses, &self.run, &places, self.began_at);
        let mut jobs: Vec<(usize, String, Vec<String>)> = Vec::new();
        for at in 0..=clauses.len() {
            if done.get(at).copied().unwrap_or(false)
                || self.served_clauses.contains(&at)
                || self.chosen.contains_key(&at)
            {
                continue;
            }
            let ranked = self.programs_for(&clauses, at, &places);
            let open = |p: usize| {
                let program = &self.programs[p];
                !self.tried.contains(&p)
                    && !(at..=at + program.last - program.clause)
                        .any(|k| self.served_clauses.contains(&k))
            };
            let fared = |p: usize| {
                let len = self.programs[p].last - self.programs[p].clause;
                (
                    len,
                    self.fared(p, &place_of(&clauses, at..=at + len, &places)).0,
                )
            };
            let mut open_ranked = ranked.iter().map(|(p, _)| *p).filter(|&p| open(p));
            let Some(best) = open_ranked.next() else {
                continue;
            };
            let mut shapes = vec![self.programs[best].shape.clone()];
            for p in open_ranked.take_while(|&p| fared(p) == fared(best)) {
                if !shapes.contains(&self.programs[p].shape) {
                    shapes.push(self.programs[p].shape.clone());
                }
            }
            if shapes.len() >= 2 {
                let clause_text = clauses
                    .get(at)
                    .map_or("going back", |c| c.text.as_str())
                    .to_string();
                jobs.push((at, clause_text, shapes));
            }
        }
        if jobs.is_empty() {
            return;
        }
        let cmd = clauses::command_line(&self.command).to_string();
        let tau = self.tau;
        log(json!({
            "what": "prefetch_start", "tree": self.run.len(),
            "clauses": jobs.iter().map(|(at, _, _)| *at).collect::<Vec<_>>(),
        }));
        self.prefetch = Some(tokio::spawn(async move {
            let mut out = HashMap::new();
            for (at, clause_text, shapes) in jobs {
                let steps = |shape: &str| {
                    shape
                        .split_once(": ")
                        .map_or(shape, |(_, kinds)| kinds)
                        .to_string()
                };
                let criteria: serde_json::Map<String, Value> = shapes
                    .iter()
                    .enumerate()
                    .map(|(k, shape)| (k.to_string(), json!(steps(shape))))
                    .collect();
                let state = json!({"command": cmd, "clause": clause_text});
                let question = json!({
                    "type": "choice",
                    "instructions": CHOOSE_PROGRAM,
                    "criteria": criteria,
                });
                let answer =
                    crate::speculation::decide("task-memory-prefetch", state, question, |_| tau)
                        .await;
                let pick = answer
                    .as_ref()
                    .ok()
                    .and_then(|key| key.parse::<usize>().ok())
                    .and_then(|k| shapes.get(k).cloned());
                out.insert(at, pick);
            }
            out
        }));
    }

    async fn drain_prefetch(&mut self) {
        if let Some(handle) = self.subtask_prefetch.take() {
            let started = std::time::Instant::now();
            let was_finished = handle.is_finished();
            if let Ok(Ok(choices)) =
                tokio::time::timeout(std::time::Duration::from_millis(1200), handle).await
            {
                let count = choices.len();
                for (k, v) in choices {
                    self.prefetched_subtasks.insert(k, v);
                }
                log(json!({
                    "what": "subtask_prefetch_used",
                    "tree": self.run.len(),
                    "count": count,
                    "was_finished": was_finished,
                    "waited_ms": started.elapsed().as_millis() as u64,
                }));
            }
        }
        let Some(handle) = self.prefetch.take() else {
            return;
        };
        let started = std::time::Instant::now();
        let was_finished = handle.is_finished();
        if let Ok(Ok(choices)) =
            tokio::time::timeout(std::time::Duration::from_millis(1500), handle).await
        {
            let count = choices.len();
            for (k, v) in choices {
                self.chosen.entry(k).or_insert(v);
            }
            log(json!({
                "what": "prefetch_used", "tree": self.run.len(),
                "count": count, "was_finished": was_finished,
                "waited_ms": started.elapsed().as_millis() as u64,
            }));
        }
    }

    fn stop(&mut self, why: String) {
        if self.stopped.is_none() {
            log(json!({"what": "stop", "tree": self.run.len(), "why": why}));
            self.stopped = Some(why);
        }
    }

    /// Memory serves no more whole kept runs this turn; with [`Mode::Clauses`]
    /// it may still serve clauses.
    fn stop_whole(&mut self, why: String) {
        if self.mode != Mode::Clauses {
            return self.stop(why);
        }
        if self.whole_stopped.is_none() {
            log(json!({"what": "stop", "tree": self.run.len(), "why": why, "clauses_go_on": true}));
            self.whole_stopped = Some(why);
        }
    }

    /// The trees of kept run `a` this run follows, in order: with
    /// [`Mode::Clauses`] all but those in which a step failed, or a look found
    /// nothing and the next tree looked again the same way (this run goes on
    /// to what was done after them), else all.
    fn followed(&self, a: &Aligned) -> Vec<usize> {
        let trees = &a.episode.segments;
        let failed = |s: usize| trees[s].signature.iter().any(|step| step == "failed");
        // A look that found nothing, looked again the same way in the next tree.
        let repeated = |s: usize| {
            trees[s].signature.iter().any(|step| step == "empty")
                && trees
                    .get(s + 1)
                    .is_some_and(|next| next.contracts == trees[s].contracts)
        };
        (0..trees.len())
            .filter(|&s| self.mode != Mode::Clauses || !(failed(s) || repeated(s)))
            .collect()
    }

    /// Whether the trees of kept run `a` this run follows ([`Self::followed`])
    /// ran, as far as this run's go, the steps this run's did and, where this
    /// run's have ended, ended as they did and heard the same names, the
    /// command's spans put in (another person answering is another run).
    fn fits(&self, a: &Aligned) -> bool {
        let heard = |names: &[String], spans: &[(String, String)]| {
            let mut heard: Vec<String> = names
                .iter()
                .map(|name| replace_spans(name, spans).to_lowercase())
                .collect();
            heard.sort();
            heard
        };
        let followed = self.followed(a);
        followed.len() >= self.run.len()
            && followed.iter().zip(&self.run).all(|(&s, now)| {
                let kept = &a.episode.segments[s];
                kept.contracts == now.contracts
                    && (now.signature.is_empty()
                        || kept.signature == now.signature
                            && heard(&kept.heard, &a.spans) == heard(&now.heard, &[]))
            })
    }

    /// The kept runs that fit this one and have a tree after it; for
    /// [`Mode::Paths`] only the best, and only while no step failed.
    fn candidates(&self) -> Vec<usize> {
        let goes_on = |a: &Aligned| self.followed(a).len() > self.run.len() && self.fits(a);
        match self.mode {
            Mode::Paths => {
                let clean = self
                    .run
                    .iter()
                    .all(|s| !s.signature.iter().any(|step| step == "failed"));
                let best = self.aligned.first().filter(|a| clean && goes_on(a));
                best.map(|_| vec![0]).unwrap_or_default()
            }
            Mode::Programs | Mode::Clauses => (0..self.aligned.len())
                .filter(|&at| goes_on(&self.aligned[at]))
                .collect(),
        }
    }

    /// Where the tree just dispatched is a clause program's and memory will
    /// serve the next tree too (that program's next part, or the one program
    /// for the next clause), but has no program for the clause after that:
    /// that next tree, for the planner to write its reply for after it.
    pub(crate) fn foresee(&self, state: &Value) -> Option<Foresight> {
        let last = self.run.last()?;
        if self.mode != Mode::Clauses || self.stopped.is_some() || !last.reused || self.served_whole
        {
            return None;
        }
        let clauses = clauses::split(&self.command);
        let places = self.places_now(state);
        let (p, part, at, spans) = match &self.in_clause {
            Some((p, part, at, spans)) => (*p, *part, *at, spans.clone()),
            None => {
                let served = self.served_clauses.iter().chain(&self.serving_clauses);
                let next = served.max()? + 1;
                let open = |p: usize| {
                    let program = &self.programs[p];
                    !self.tried.contains(&p)
                        && program.parts.len() == 1
                        && !(next..=next + program.last - program.clause)
                            .any(|k| self.served_clauses.contains(&k))
                };
                let (p, spans) = self
                    .programs_for(&clauses, next, &places)
                    .into_iter()
                    .find(|(p, _)| open(*p))?;
                (p, 0, next, spans)
            }
        };
        let program = &self.programs[p];
        if part + 1 != program.parts.len() {
            return None; // memory serves the tree after it too
        }
        let after = at + program.last - program.clause + 1;
        if after > clauses.len() || !self.programs_for(&clauses, after, &places).is_empty() {
            return None;
        }
        let episode = &self.kept[program.episode];
        let (segment, steps) = &program.parts[part];
        let kept = &episode.segments[*segment];
        let reply: Value = serde_json::from_str(&kept.reply).ok()?;
        let mut tree = clauses::slice(&reply["rtdl"], steps)?;
        put_in(&mut tree, &spans);
        let op_ids: Vec<String> = steps
            .iter()
            .filter_map(|&i| kept.op_ids.get(i).cloned())
            .collect();
        if op_ids.len() != steps.len() {
            return None;
        }
        let listed: Vec<String> = crate::speculation::do_nodes(&tree)
            .iter()
            .zip(&op_ids)
            .map(|(node, op_id)| {
                format!(
                    "op_id={op_id}: {} {}",
                    node["cap"].as_str().unwrap_or_default(),
                    node["args"]
                )
            })
            .collect();
        let (first, last) = program.covers[part];
        let text: Vec<&str> = (at + first - program.clause..=at + last - program.clause)
            .map(|k| clauses.get(k).map_or("going back", |c| c.text.as_str()))
            .collect();
        let note = format!(
            "Then task memory, not you, dispatches one more tree for \"{}\", with these steps:\n- {}\n\
             Assume that tree also finishes successfully, and write your reply for what the command still \
             needs after it; do not repeat its steps. Its op_ids above stand for those its steps will get.",
            text.join(", then "),
            listed.join("\n- ")
        );
        Some(Foresight { note, op_ids })
    }

    /// Whether memory may serve the round after the tree just dispatched if it
    /// succeeds, so that no reply need be prepared for its success. Never with
    /// [`Mode::Clauses`]: there a kept run often stops fitting after a tree
    /// (a look this run made found nothing), and the round would then wait
    /// for a request of its own.
    pub(crate) fn expects_more(&self) -> bool {
        if self.mode == Mode::Clauses {
            return false;
        }
        let whole = self.stopped.is_none() && self.whole_stopped.is_none();
        if !whole || !self.run.last().is_some_and(|s| s.reused) {
            return false;
        }
        let k = self.run.len();
        self.candidates().first().is_some_and(|&at| {
            let episode = &self.aligned[at].episode;
            let followed = self.followed(&self.aligned[at]);
            // The kept run went on after a tree that ended well, as this one is asked to.
            let well = episode.segments[followed[k - 1]]
                .signature
                .iter()
                .all(|step| step == "ok" || step == "empty");
            let next = serde_json::from_str(&episode.segments[followed[k]].reply);
            well && next.is_ok_and(|next| stale(episode, followed[k], &next).is_empty())
        })
    }

    /// The reply memory serves for the next tree, if it can, with a note for
    /// the planner where Scene's check cut it ([`premises_hold`]). `None`
    /// leaves the round to the planner; none while the task is closed. `tasks`
    /// are the session's tasks now.
    pub(crate) async fn reply(
        &mut self,
        state: &Value,
        tasks: &TaskTable,
        executor: &ExecutorConn,
        scene: Option<&SceneProviders>,
    ) -> Option<(String, Option<String>)> {
        // A served reply may have closed the task: the rest is the planner's to say.
        if !tasks.is_open(&self.task_id) {
            return None;
        }
        // Physical step failures or read-set stops indicate an unexpected world
        // exception where replaying cached clauses/recoveries repeatedly fails
        // (69% in memory-curate-formal); leave recovery to D3 or the slow planner.
        if self.skip_after_fail_triggered() {
            log(json!({
                "what": "refuse",
                "tree": self.run.len(),
                "why": "previous tree failed or canceled; leaving recovery to D3/planner",
            }));
            return None;
        }
        if !self.run.is_empty()
            && state["scene"]["state"].is_object()
            && state["scene"]["state"]["pose_known"] == false
        {
            log(json!({
                "what": "refuse",
                "tree": self.run.len(),
                "why": "robot localization unavailable (pose_known=false); leaving recovery to planner",
            }));
            return None;
        }
        if self.overlap {
            self.drain_prefetch().await;
        }
        let reply = self.next(state, tasks.messages.len()).await?;
        if self.curate && self.repeats_empty_find(&reply["rtdl"], state) {
            self.serving_clauses.clear();
            self.in_clause = None;
            self.serving = false;
            self.serving_program = None;
            self.serving_subtask_phase = None;
            self.serving_subtask_shape = None;
            log(
                json!({"what": "refuse", "tree": self.run.len(), "why": "repeats last empty find without moving"}),
            );
            return None;
        }
        let cached_listed: Option<HashSet<String>> = self.overlap.then(|| {
            let mut m = labels_listed(&state["objects"]);
            for output in self.outputs.values() {
                m.extend(labels_listed(
                    &serde_json::from_str(output).unwrap_or_default(),
                ));
            }
            m.into_keys().collect()
        });
        match premises_hold_with(reply, executor, scene, cached_listed).await {
            Ok(checked) => {
                self.served_clauses
                    .extend(std::mem::take(&mut self.serving_clauses));
                if let Some(ph) = self.serving_subtask_phase.take() {
                    self.served_subtask_phases.insert(ph);
                }
                Some(checked)
            }
            Err(why) => {
                self.serving_clauses.clear();
                self.in_clause = None;
                self.serving = false;
                self.serving_program = None;
                self.serving_subtask_phase = None;
                self.serving_subtask_shape = None;
                if self.served_whole {
                    self.stop_whole(why);
                } else {
                    log(json!({"what": "refuse", "tree": self.run.len(), "why": why}));
                }
                None
            }
        }
    }

    /// The next tree memory serves, bound to this run, before Scene's check: a
    /// whole kept run's next tree, else ([`Mode::Clauses`]) the steps a kept run
    /// made for the clause this run is at.
    async fn next(&mut self, state: &Value, messages: usize) -> Option<Value> {
        if std::mem::take(&mut self.serving) {
            // Its replay failed or its round was cut short: served again, it would be again.
            self.stop("the reply served last was not dispatched".into());
        }
        if messages != self.messages {
            self.stop("a new message came".into());
        }
        if self.stopped.is_some() {
            return None;
        }
        if self.run.is_empty() || self.began_at.is_none() {
            // Where the state view does not know the robot's pose, a task begins
            // at the instruction point.
            let point = places_listed(&state["places"])
                .get("instruction point")
                .copied();
            self.began_at = self.began_at.or(robot_at(state)).or(point);
        }
        if self
            .run
            .last()
            .is_some_and(|last| last.signature.is_empty())
        {
            return None;
        }
        if self.use_recovery
            && let Some(reply) = self.next_recovery(state).await
        {
            return Some(reply);
        }
        if self.mode == Mode::Clauses && self.subtask_mode == SubtaskMode::Only {
            return self.next_subtask(state).await;
        }
        if self.whole_stopped.is_none() && !self.aligned.is_empty() {
            if let Some(reply) = self.next_whole(state).await {
                return Some(reply);
            }
        } else if self.whole_stopped.is_none() {
            self.stop_whole("no kept run of this command".into());
        }
        if self.mode == Mode::Clauses && self.stopped.is_none() {
            if let Some(reply) = self.next_clause(state).await {
                return Some(reply);
            }
            if self.subtask_mode == SubtaskMode::Fallback && self.stopped.is_none() {
                return self.next_subtask(state).await;
            }
        }
        None
    }

    /// The next tree of the best kept run that fits this one.
    async fn next_whole(&mut self, state: &Value) -> Option<Value> {
        let k = self.run.len();
        if let Some(last) = self.run.last()
            && !last.reused
        {
            self.stop_whole(format!("tree {} was the planner's", k - 1));
            return None;
        }
        let Some(&at) = self.candidates().first() else {
            let ended_here = self
                .aligned
                .iter()
                .any(|a| self.followed(a).len() == k && self.fits(a));
            let why = match self.mode {
                _ if ended_here => "the kept run ended here",
                Mode::Paths => "the kept run does not go on this way",
                Mode::Programs | Mode::Clauses => "no kept run went on from here",
            };
            self.stop_whole(why.into());
            return None;
        };
        let aligned = self.aligned[at].clone();
        let followed = self.followed(&aligned);
        let s = followed[k];
        let kept: Value =
            serde_json::from_str(&aligned.episode.segments[s].reply).unwrap_or_default();
        let kept_trees = followed
            .iter()
            .map(|&f| &aligned.episode.segments[f])
            .zip(&self.run);
        let ops = kept_trees
            .flat_map(|(kept, now)| kept.op_ids.iter().cloned().zip(now.op_ids.iter().cloned()))
            .collect();
        if self.state_gate
            && k == 0
            && let Some(why) = self.tree0_fast_gate(
                &kept["rtdl"],
                &aligned.spans,
                &aligned.episode,
                Some(self.room_episodes(state)),
                state,
            )
        {
            self.stop_whole(format!("tree 0: {why}"));
            return None;
        }
        let source = Source {
            episode: &aligned.episode,
            segment: s,
            reply: kept,
            spans: aligned.spans.clone(),
            whole: true,
            ops,
            extra_places: Vec::new(),
        };
        match self.instantiate(&source, state).await {
            Ok((reply, bound)) => {
                log(json!({
                    "what": "serve", "tree": k, "aligned": at, "kept_tree": s, "spans": aligned.spans,
                    "bound": bound, "steps": aligned.episode.segments[s].op_ids.len(),
                }));
                self.serving = true;
                self.serving_program = None;
                self.served_whole = true;
                Some(reply)
            }
            Err(why) => {
                self.stop_whole(format!("tree {k}: {why}"));
                None
            }
        }
    }

    /// The steps a kept run made for the first clause this run has not done
    /// (the return once every clause is), as a tree of their own: the next part
    /// of the program being served if its last part ended, and heard, as it did
    /// in the kept run; else the best program not served yet, from its first
    /// part this run has not already done.
    async fn next_clause(&mut self, state: &Value) -> Option<Value> {
        let clauses = clauses::split(&self.command);
        if clauses.is_empty() {
            return None;
        }
        if let Some((p, part, at, spans)) = self.in_clause.take() {
            let program = self.programs[p].clone();
            let (s, steps) = &program.parts[part - 1];
            let kept = &self.kept[program.episode].segments[*s];
            let last = self.run.last()?;
            let heard = |names: &[String], spans: &[(String, String)]| {
                let mut heard: Vec<String> = names
                    .iter()
                    .map(|name| replace_spans(name, spans).to_lowercase())
                    .collect();
                heard.sort();
                heard
            };
            let same = last.signature == part_signature(kept, steps)
                && heard(&kept.heard, &spans) == heard(&last.heard, &[]);
            if last.reused && same {
                if let Some(reply) = self.serve_part(&clauses, p, part, at, spans, state).await {
                    return Some(reply);
                }
            } else {
                log(json!({"what": "stop", "tree": self.run.len(), "program": p,
                    "why": "the part served last did not end as in the kept run"}));
            }
        }
        let places = self.places_now(state);
        let done = clauses::done(&clauses, &self.run, &places, self.began_at);
        let at = done.iter().position(|d| !d)?;
        if self.served_clauses.contains(&at) {
            return None;
        }
        // A program serves this clause and those after it it covers, none served already.
        // What this run already did for the clause, which a program need not do again.
        let owned = clauses::owners(&clauses, &self.run, &places, self.began_at);
        let did: Vec<&str> = owned
            .iter()
            .filter(|o| o.clause == at && o.step.ok)
            .map(|o| o.step.kind.as_str())
            .collect();
        let ending = clauses.get(at).map(Clause::ends_with);
        let mut tried = Vec::new();
        let ranked = self.programs_for(&clauses, at, &places);
        for (p, spans) in self.choose(&clauses, at, ranked, &places).await {
            if !self.tried.insert(p) {
                continue;
            }
            let program = &self.programs[p];
            let covers = at..=at + program.last - program.clause;
            if covers.clone().any(|k| self.served_clauses.contains(&k)) {
                continue;
            }
            let kept = &self.kept[program.episode];
            let first = program.parts.iter().position(|(s, steps)| {
                let kinds = clauses::acting_kinds(&kept.segments[*s], steps);
                kinds.iter().any(|k| Some(k.as_str()) == ending)
                    || !kinds.iter().all(|k| did.contains(&k.as_str()))
            });
            let Some(first) = first else {
                continue;
            };
            // Not a look this run just made the same way and that found nothing.
            let (s, steps) = &program.parts[first];
            let part_kinds: Vec<String> = steps
                .iter()
                .map(|&i| clauses::kind_of(&kept.segments[*s], i))
                .collect();
            if self.curate {
                let acting = clauses::acting_kinds(&kept.segments[*s], steps);
                if matches!(acting.first().map(String::as_str), Some("pick" | "place")) {
                    let navigated_here = did.contains(&"navigate");
                    let navigated_prev = self.run.last().is_some_and(|prev| {
                        prev.contracts.iter().enumerate().any(|(idx, _)| {
                            clauses::kind_of(prev, idx) == "navigate"
                                && prev.signature.get(idx).is_some_and(|st| st == "ok")
                        })
                    });
                    if !navigated_here && !navigated_prev {
                        tried.push(p);
                        continue;
                    }
                }
            }
            if let Some(last) = self.run.last()
                && last.signature.iter().any(|step| step == "empty")
                && (0..last.contracts.len())
                    .map(|i| clauses::kind_of(last, i))
                    .eq(part_kinds)
            {
                continue;
            }
            if self.state_gate && self.run.is_empty() {
                let kept_ep = &self.kept[program.episode];
                let place_key =
                    place_of(&clauses, at..=at + program.last - program.clause, &places);
                let local_kept = if place_key.is_empty() {
                    0
                } else {
                    self.records
                        .get(&at_place(&program.shape, &place_key))
                        .map_or(0, |r| r.kept)
                };
                if let Ok(seg_val) = serde_json::from_str::<Value>(&kept_ep.segments[*s].reply)
                    && let Some(why) = self.tree0_fast_gate(
                        &seg_val["rtdl"],
                        &spans,
                        kept_ep,
                        Some(local_kept),
                        state,
                    )
                {
                    tried.push(p);
                    log(json!({"what": "gate_skip", "tree": 0, "program": p, "why": why}));
                    continue;
                }
            }
            match self
                .serve_part_checked(&clauses, p, first, at, spans, state)
                .await
            {
                Ok(mut reply) => {
                    if self.merge_clauses && self.in_clause.is_none() {
                        self.try_merge_next_clause(&clauses, p, &mut reply, &places, state)
                            .await;
                    }
                    return Some(reply);
                }
                Err(why) => {
                    tried.push(p);
                    if self.curate
                        && (why.contains("is listed now") || why.contains("unresolved category"))
                    {
                        break;
                    }
                }
            }
        }
        if self.refused.insert(at) {
            log(json!({"what": "refuse", "tree": self.run.len(), "clause": at, "programs": tried}));
        }
        None
    }

    /// Template-free subtask retrieval & slot binding (`memory_subtasks`):
    /// extracts grounded entities from live Scene state, asks calibrated T1 to
    /// pick the single next subtask (or `"none"`), matches against indexed
    /// [`SubtaskProgram`]s by typed slots, and runs the full safety pipeline
    /// (`tree0_fast_gate`, `instantiate`, `premises_hold_with`).
    async fn next_subtask(&mut self, state: &Value) -> Option<Value> {
        if self.subtask_programs.is_empty() || self.stopped.is_some() {
            return None;
        }
        let phase = subtasks::infer_phase(&self.run, state, self.began_at);
        let entities = subtasks::extract_entities(&self.command, state, &self.kept, &self.lessons);
        let candidates = subtasks::build_candidates_for_run(
            &self.command,
            phase,
            &entities,
            &self.subtask_programs,
            state,
            &self.served_subtask_phases,
            &self.run,
            &self.outputs,
        );
        if candidates.is_empty() {
            return None;
        }
        self.try_harvest_prefetch();
        let descs: Vec<String> = candidates.iter().map(|c| c.description.clone()).collect();
        let mut fast_path = false;
        let mut prefetched = false;
        let selected = if let Some((cached_descs, cached_res)) =
            self.prefetched_subtasks.remove(phase.key())
            && cached_descs == descs
        {
            prefetched = true;
            cached_res
        } else if candidates.len() == 1
            && subtasks::can_fast_select_single(&self.command, phase, &entities, &candidates[0])
        {
            fast_path = true;
            Ok(0)
        } else {
            subtasks::select_goal_with_t1(&self.command, &self.run, phase, &candidates, self.tau)
                .await
        };
        let chosen_idx = match selected {
            Ok(idx) => {
                log(json!({
                    "what": "subtask_select",
                    "tree": self.run.len(),
                    "phase": phase.key(),
                    "goal": candidates[idx].description,
                    "family": candidates[idx].family.label(),
                    "object": candidates[idx].object,
                    "place": candidates[idx].place,
                    "candidates": candidates.len(),
                    "fast_path": fast_path,
                    "prefetched": prefetched,
                }));
                idx
            }
            Err(why) => {
                log(json!({
                    "what": "subtask_refuse",
                    "tree": self.run.len(),
                    "phase": phase.key(),
                    "why": why,
                    "candidates": candidates.len(),
                }));
                return None;
            }
        };
        let goal = candidates[chosen_idx].clone();
        let ranked = subtasks::rank_programs_for_goal(
            &goal,
            &self.subtask_programs,
            &self.kept,
            &self.records,
            state,
        );
        if let Some(reply) = self.serve_ranked_subtask(phase, &goal, ranked, state).await {
            return Some(reply);
        }
        // If a fused `PickDeliver`/`PickPlace` template failed instantiation (e.g.
        // destination pose missing from state view), fall back cleanly to standalone `Pick`.
        if matches!(
            goal.family,
            subtasks::IntentFamily::PickDeliver | subtasks::IntentFamily::PickPlace
        ) && let Some(obj) = goal.object.clone()
        {
            let fallback_goal = subtasks::GoalCandidate {
                family: subtasks::IntentFamily::Pick,
                description: format!("Approach and pick up the located '{obj}'"),
                object: Some(obj),
                place: entities.places.first().cloned(),
            };
            let fallback_ranked = subtasks::rank_programs_for_goal(
                &fallback_goal,
                &self.subtask_programs,
                &self.kept,
                &self.records,
                state,
            );
            return self
                .serve_ranked_subtask(phase, &fallback_goal, fallback_ranked, state)
                .await;
        }
        None
    }

    /// Map `op_id` references in a subtask slice (`{"var": "<old_op>", ...}`)
    /// to the latest matching `ok` step of the same capability kind in `self.run`
    /// (for example, rebinding Tree 1 `pick` to Tree 0's `find` result).
    fn subtask_ops(&self, episode: &Episode, tree: &Value) -> (HashMap<String, String>, Spans) {
        let mut out = HashMap::new();
        let mut looked: Spans = Vec::new();
        let names = nodes(tree).into_iter().filter_map(|v| {
            let fields = v.as_object()?;
            let name = fields.get("var")?.as_str()?;
            (crate::expression::is_reference(fields) && crate::rtdl_stream::is_op_id(name))
                .then(|| name.to_string())
        });
        let label_of = |segment: &Segment, index: usize| {
            let reply = serde_json::from_str::<Value>(&segment.reply).ok()?;
            let nodes = crate::speculation::do_nodes(&reply["rtdl"]);
            nodes.get(index)?["args"]["label"].as_str().map(norm_label)
        };
        for name in names {
            if out.contains_key(&name) {
                continue;
            }
            let kept = episode.segments.iter().enumerate().find_map(|(si, seg)| {
                seg.op_ids
                    .iter()
                    .position(|id| id == &name)
                    .map(|idx| (si, idx, clauses::kind_of(seg, idx)))
            });
            let Some((kept_si, kept_idx, kept_kind)) = kept else {
                continue;
            };
            let now = self.run.iter().enumerate().rev().find_map(|(si, seg)| {
                seg.op_ids
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(idx, op_id)| {
                        (clauses::kind_of(seg, idx) == kept_kind
                            && seg.signature.get(idx).is_some_and(|s| s == "ok"))
                        .then(|| (si, idx, op_id.clone()))
                    })
            });
            if let Some((now_si, now_idx, op_id)) = now {
                out.insert(name, op_id);
                if let (Some(old), Some(new)) = (
                    label_of(&episode.segments[kept_si], kept_idx),
                    label_of(&self.run[now_si], now_idx),
                ) && old != new
                {
                    looked.push((old, new));
                }
            }
        }
        (out, looked)
    }

    /// Instantiate the best valid candidate in `ranked` for `goal` (also usable
    /// directly in deterministic unit tests without calling external T1).
    async fn serve_ranked_subtask(
        &mut self,
        phase: subtasks::Phase,
        goal: &subtasks::GoalCandidate,
        ranked: Vec<(usize, Spans, Vec<String>)>,
        state: &Value,
    ) -> Option<Value> {
        let navigated_prev = self.run.last().is_some_and(|prev| {
            prev.contracts.iter().enumerate().any(|(idx, _)| {
                clauses::kind_of(prev, idx) == "navigate"
                    && prev.signature.get(idx).is_some_and(|st| st == "ok")
            })
        });
        for (prog_idx, spans, extra_places) in ranked {
            if !self.tried_subtasks.insert(prog_idx) {
                continue;
            }
            let prog = self.subtask_programs[prog_idx].clone();
            let Some(&(seg_idx, ref steps)) = prog.parts.first() else {
                continue;
            };
            let ep = self.kept[prog.episode].clone();
            let Some(kept_seg) = ep.segments.get(seg_idx) else {
                continue;
            };
            if self.curate {
                let acting = clauses::acting_kinds(kept_seg, steps);
                if matches!(acting.first().map(String::as_str), Some("pick" | "place"))
                    && !navigated_prev
                {
                    continue;
                }
            }
            let Ok(kept_val) = serde_json::from_str::<Value>(&kept_seg.reply) else {
                continue;
            };
            let Some(mut tree) = clauses::slice(&kept_val["rtdl"], steps) else {
                continue;
            };
            if tree["op"] != "sequence" {
                tree = json!({"op": "sequence", "children": [tree]});
            }
            adapt_subtask_tree_for_goal(&mut tree, goal);
            let run_fast_gate = !matches!(
                goal.family,
                subtasks::IntentFamily::Inspect | subtasks::IntentFamily::Meet
            );
            if self.state_gate && self.run.is_empty() && run_fast_gate {
                let local_rec = goal
                    .place
                    .as_deref()
                    .and_then(|pl| self.records.get(&at_place(&prog.shape, pl)))
                    .map_or(0, |r| r.kept);
                let local_kept = self.room_episodes(state).max(local_rec);
                if let Some(why) = self.tree0_fast_gate(&tree, &spans, &ep, Some(local_kept), state)
                {
                    log(json!({
                        "what": "gate_skip_subtask",
                        "tree": 0,
                        "program": prog_idx,
                        "why": why,
                    }));
                    continue;
                }
            }
            let reply_raw = json!({"content": "", "rtdl": tree, "task_updates": []});
            let (ops, looked) = self.subtask_ops(&ep, &reply_raw["rtdl"]);
            let mut spans = spans;
            for span in looked {
                if !spans.iter().any(|(old, _)| *old == span.0) {
                    spans.push(span);
                }
            }
            let source = Source {
                episode: &ep,
                segment: seg_idx,
                reply: reply_raw,
                spans: spans.clone(),
                whole: false,
                ops,
                extra_places,
            };
            match self.instantiate(&source, state).await {
                Ok((mut reply, bound)) => {
                    if goal.family == subtasks::IntentFamily::Inspect
                        && let Some(place) = goal.place.as_deref()
                    {
                        bind_inspect_nav_goal(&mut reply["rtdl"], place, state);
                    }
                    let stripped_redundant_nav =
                        matches!(
                            phase,
                            subtasks::Phase::AfterFind | subtasks::Phase::AfterPersonFind
                        ) && strip_redundant_leading_nav(&mut reply["rtdl"], state);
                    reply["content"] = json!(format!("Next: {}.", goal.description));
                    reply["rtdl_description"] = json!(goal.description);
                    reply["rtdl"]["description"] = json!(goal.description);
                    log(json!({
                        "what": "serve_subtask",
                        "tree": self.run.len(),
                        "phase": phase.key(),
                        "intent": prog.intent,
                        "goal": goal.description,
                        "program": prog_idx,
                        "kept_run": prog.episode,
                        "spans": spans,
                        "bound": bound,
                        "steps": steps.len(),
                        "stripped_redundant_nav": stripped_redundant_nav,
                    }));
                    self.serving = true;
                    self.served_whole = false;
                    self.serving_program = None;
                    self.serving_subtask_phase = Some(phase.key().to_string());
                    self.serving_subtask_shape =
                        Some((prog.shape, goal.place.clone().unwrap_or_default()));
                    return Some(reply);
                }
                Err(why) => {
                    log(json!({
                        "what": "refuse_subtask",
                        "tree": self.run.len(),
                        "program": prog_idx,
                        "why": why,
                    }));
                    if self.curate
                        && (why.contains("is listed now") || why.contains("unresolved category"))
                    {
                        break;
                    }
                }
            }
        }
        None
    }

    /// `ranked` (programs for clause `at`, best first) with, where the best
    /// ones not served yet are as long and fared alike but do different steps,
    /// those of the shape the decision model chooses first (asked once a turn);
    /// as it was where it chooses none.
    async fn choose(
        &mut self,
        clauses: &[Clause],
        at: usize,
        ranked: Vec<(usize, Spans)>,
        places: &HashMap<String, Point>,
    ) -> Vec<(usize, Spans)> {
        let open = |p: usize| {
            let program = &self.programs[p];
            !self.tried.contains(&p)
                && !(at..=at + program.last - program.clause)
                    .any(|k| self.served_clauses.contains(&k))
        };
        let fared = |p: usize| {
            let len = self.programs[p].last - self.programs[p].clause;
            (
                len,
                self.fared(p, &place_of(clauses, at..=at + len, places)).0,
            )
        };
        let mut open_ranked = ranked.iter().map(|(p, _)| *p).filter(|&p| open(p));
        let Some(best) = open_ranked.next() else {
            return ranked;
        };
        let mut shapes = vec![self.programs[best].shape.clone()];
        for p in open_ranked.take_while(|&p| fared(p) == fared(best)) {
            if !shapes.contains(&self.programs[p].shape) {
                shapes.push(self.programs[p].shape.clone());
            }
        }
        if shapes.len() < 2 {
            return ranked;
        }
        if !self.chosen.contains_key(&at) {
            let steps = |shape: &str| {
                shape
                    .split_once(": ")
                    .map_or(shape, |(_, kinds)| kinds)
                    .to_string()
            };
            let criteria: serde_json::Map<String, Value> = shapes
                .iter()
                .enumerate()
                .map(|(k, shape)| (k.to_string(), json!(steps(shape))))
                .collect();
            let clause = clauses.get(at).map_or("going back", |c| c.text.as_str());
            let state = json!({"command": clauses::command_line(&self.command), "clause": clause});
            let question =
                json!({"type": "choice", "instructions": CHOOSE_PROGRAM, "criteria": criteria});
            let tau = self.tau;
            let answer = crate::speculation::decide("task-memory", state, question, |_| tau).await;
            let pick = answer
                .as_ref()
                .ok()
                .and_then(|key| key.parse::<usize>().ok())
                .and_then(|k| shapes.get(k).cloned());
            log(
                json!({"what": "choose", "tree": self.run.len(), "clause": at, "shapes": shapes,
                "chosen": pick, "why": answer.err()}),
            );
            self.chosen.insert(at, pick);
        }
        let Some(Some(shape)) = self.chosen.get(&at).cloned() else {
            return ranked;
        };
        let (mut first, rest): (Vec<_>, Vec<_>) = ranked
            .into_iter()
            .partition(|(p, _)| self.programs[*p].shape == shape);
        first.extend(rest);
        first
    }

    /// Part `part` of program `p`, serving this command's clauses from `at`,
    /// bound to this run as a tree, if it can serve.
    async fn serve_part(
        &mut self,
        clauses: &[Clause],
        p: usize,
        part: usize,
        at: usize,
        spans: Vec<(String, String)>,
        state: &Value,
    ) -> Option<Value> {
        self.serve_part_checked(clauses, p, part, at, spans, state)
            .await
            .ok()
    }

    async fn serve_part_checked(
        &mut self,
        clauses: &[Clause],
        p: usize,
        part: usize,
        at: usize,
        spans: Vec<(String, String)>,
        state: &Value,
    ) -> Result<Value, String> {
        let program = self.programs[p].clone();
        let episode = self.kept[program.episode].clone();
        let (segment, steps) = &program.parts[part];
        let kept: Value = serde_json::from_str(&episode.segments[*segment].reply)
            .map_err(|e| format!("bad kept reply: {e}"))?;
        let mut tree =
            clauses::slice(&kept["rtdl"], steps).ok_or_else(|| "slice failed".to_string())?;
        if tree["op"] != "sequence" {
            tree = json!({"op": "sequence", "children": [tree]});
        }
        let reply = json!({"content": "", "rtdl": tree, "task_updates": []});
        let (ops, looked) = self.steps_by_role(&program, at, &reply["rtdl"], clauses, state);
        let mut spans = spans;
        for span in looked {
            if !spans.iter().any(|(old, _)| *old == span.0) {
                spans.push(span);
            }
        }
        let source = Source {
            episode: &episode,
            segment: *segment,
            reply,
            spans: spans.clone(),
            whole: false,
            ops,
            extra_places: Vec::new(),
        };
        let (first, last) = program.covers[part];
        let serves: Vec<usize> =
            (at + first - program.clause..=at + last - program.clause).collect();
        let serves_all = at..=at + program.last - program.clause;
        match self.instantiate(&source, state).await {
            Ok((mut reply, bound)) => {
                // What it says is this command's clauses, not the kept ones.
                let text = serves
                    .iter()
                    .map(|&k| clauses.get(k).map_or("going back", |c| c.text.as_str()))
                    .collect::<Vec<_>>()
                    .join(", then ");
                reply["content"] = json!(format!("Next: {text}."));
                reply["rtdl_description"] = json!(text);
                reply["rtdl"]["description"] = json!(text);
                log(json!({
                    "what": "serve", "tree": self.run.len(), "program": p, "part": part,
                    "clauses": serves, "text": text, "kept_run": program.episode,
                    "kept_clauses": [program.clause, program.last], "spans": spans,
                    "bound": bound, "steps": steps.len(),
                }));
                if part + 1 < program.parts.len() {
                    self.in_clause = Some((p, part + 1, at, spans));
                }
                let place = place_of(clauses, serves_all, &self.places_now(state));
                self.serving_program = Some((p, place));
                self.serving_clauses = serves;
                self.serving = true;
                self.served_whole = false;
                Ok(reply)
            }
            Err(why) => {
                log(
                    json!({"what": "refuse", "tree": self.run.len(), "program": p, "part": part, "why": why}),
                );
                Err(why)
            }
        }
    }

    /// The places this run knows with their goals: by name, from its trees'
    /// state views and this round's, and by Scene id from this round's.
    fn places_now(&self, state: &Value) -> HashMap<String, Point> {
        let mut places: HashMap<String, Point> =
            self.run.iter().flat_map(|s| s.places.clone()).collect();
        places.extend(places_listed(&state["places"]));
        let listed = state["places"].as_array().into_iter().flatten();
        places.extend(listed.filter_map(|place| {
            Some((place["id"].as_str()?.to_string(), position(&place["goal"])?))
        }));
        places
    }

    /// For each kept step `tree` names by op_id (an earlier tree's), this run's
    /// step of the same role: the last that ended well of the same kind, in the
    /// clause of this command at the same distance from `at` as the kept step's
    /// clause from the program's first. With, where such a step looked for
    /// something, what the kept one looked for and what this run's did, as a
    /// span: "it" is what this run found.
    fn steps_by_role(
        &self,
        program: &Program,
        at: usize,
        tree: &Value,
        clauses: &[Clause],
        state: &Value,
    ) -> (HashMap<String, String>, Spans) {
        let episode = &self.kept[program.episode];
        let kept_clauses = clauses::split(&episode.command);
        let kept_places: HashMap<String, Point> = episode
            .segments
            .iter()
            .flat_map(|s| s.places.clone())
            .collect();
        let kept_start = episode.segments[0]
            .robot
            .or_else(|| kept_places.get("instruction point").copied());
        let kept_owned =
            clauses::owners(&kept_clauses, &episode.segments, &kept_places, kept_start);
        let places = self.places_now(state);
        let now_owned = clauses::owners(clauses, &self.run, &places, self.began_at);
        let names = nodes(tree).into_iter().filter_map(|v| {
            let fields = v.as_object()?;
            let name = fields.get("var")?.as_str()?;
            (crate::expression::is_reference(fields) && crate::rtdl_stream::is_op_id(name))
                .then(|| name.to_string())
        });
        let mut out = HashMap::new();
        let mut looked: Spans = Vec::new();
        let label_of = |segment: &Segment, index: usize| {
            let reply = serde_json::from_str::<Value>(&segment.reply).ok()?;
            let nodes = crate::speculation::do_nodes(&reply["rtdl"]);
            nodes.get(index)?["args"]["label"].as_str().map(norm_label)
        };
        for name in names {
            let kept = kept_owned
                .iter()
                .find(|o| episode.segments[o.segment].op_ids.get(o.index) == Some(&name));
            let Some(kept) = kept else { continue };
            let clause = if kept.clause == kept_clauses.len() {
                Some(clauses.len())
            } else {
                (at + kept.clause).checked_sub(program.clause)
            };
            let now = now_owned
                .iter()
                .rev()
                .find(|o| Some(o.clause) == clause && o.step.kind == kept.step.kind && o.step.ok);
            if let Some(now) = now
                && let Some(op_id) = self.run[now.segment].op_ids.get(now.index)
            {
                out.insert(name, op_id.clone());
                let kept_label = label_of(&episode.segments[kept.segment], kept.index);
                let now_label = label_of(&self.run[now.segment], now.index);
                if let (Some(old), Some(new)) = (kept_label, now_label)
                    && old != new
                {
                    looked.push((old, new));
                }
            }
        }
        (out, looked)
    }

    /// How likely program `p` is to end well serving clauses that name
    /// `place` here ([`Record::score_at`]), and whether its shape is retired
    /// there (by its record there; by its record anywhere for clauses that
    /// name no place), so that failing at one place does not retire it at others.
    fn fared(&self, p: usize, place: &str) -> (f64, bool) {
        let shape = &self.programs[p].shape;
        let anywhere = self.records.get(shape).copied().unwrap_or_default();
        let here = match place {
            "" => Record::default(),
            _ => self
                .records
                .get(&at_place(shape, place))
                .copied()
                .unwrap_or_default(),
        };
        let retired = match place {
            "" => anywhere.retired(),
            _ => here.retired(),
        };
        (anywhere.score_at(here), retired)
    }

    /// The kept programs that may serve this command's clauses from `at` (the
    /// return for `clauses.len()`), with the spans to put in, best first: more
    /// clauses, then the better record of their shape where this command's
    /// clauses name places as `places` knows them ([`TaskMemory::fared`]), then
    /// fewer spans, then newer; none of a shape retired there. Each clause of a program aligns
    /// with this command's at the same place (its spans naming places, people or
    /// objects), and a program ending with the return ends this command too.
    /// The spans add those of the kept clauses before it that align with this
    /// command's, back from it ("it" is what an earlier clause found), but not
    /// against what the program's clauses keep or rename otherwise, nor two
    /// renamings of one word.
    fn programs_for(
        &self,
        clauses: &[Clause],
        at: usize,
        places: &HashMap<String, Point>,
    ) -> Vec<(usize, Spans)> {
        type Rank = (Reverse<usize>, Reverse<u64>, usize, usize);
        let mut out: Vec<(Rank, usize, Spans)> = Vec::new();
        for (p, program) in self.programs.iter().enumerate() {
            let len = program.last - program.clause + 1;
            let (score, retired) = self.fared(p, &place_of(clauses, at..=at + len - 1, places));
            if retired {
                continue;
            }
            let episode = &self.kept[program.episode];
            let kept = clauses::split(&episode.command);
            let ends_back = program.last == kept.len();
            if (program.clause == kept.len()) != (at == clauses.len())
                || (ends_back && at + len - 1 != clauses.len())
                || (!ends_back && at + len > clauses.len())
            {
                continue;
            }
            let mut own: Spans = Vec::new();
            let mut aligned = true;
            for d in 0..len {
                let (Some(k), Some(n)) = (kept.get(program.clause + d), clauses.get(at + d)) else {
                    continue; // the return
                };
                match clauses::align_clause(k, n) {
                    Some(spans) if handled(episode, &spans) => own.extend(spans),
                    _ => aligned = false,
                }
            }
            own.sort();
            own.dedup();
            if !aligned
                || own
                    .iter()
                    .any(|(o, n)| own.iter().any(|(o2, n2)| o == o2 && n != n2))
            {
                continue;
            }
            let mut context: Spans = Vec::new();
            let (mut i, mut j) = (program.clause.min(kept.len()), at.min(clauses.len()));
            while i > 0 && j > 0 {
                (i, j) = (i - 1, j - 1);
                match clauses::align_clause(&kept[i], &clauses[j]) {
                    Some(more) => context.extend(more),
                    None => break,
                }
            }
            let served: Vec<&str> = (program.clause..=program.last)
                .filter_map(|k| kept.get(k).map(|c| c.text.as_str()))
                .collect();
            let clashes: Vec<String> = context
                .iter()
                .filter(|(old, new)| context.iter().any(|(o, n)| o == old && n != new))
                .map(|(old, _)| old.clone())
                .collect();
            context.retain(|(old, new)| {
                let kept_here = served.iter().any(|text| contains_word(text, old))
                    && !own.contains(&(old.clone(), new.clone()));
                !clashes.contains(old) && !kept_here
            });
            let mut spans = own.clone();
            spans.extend(context);
            spans.sort();
            spans.dedup();
            let newer = usize::MAX - program.episode;
            let score = Reverse((score * 1e6) as u64);
            out.push(((Reverse(len), score, own.len(), newer), p, spans));
        }
        out.sort_by_key(|(rank, ..)| *rank);
        out.into_iter().map(|(_, p, s)| (p, s)).collect()
    }

    /// `source`'s tree for this run, with the bindings made, for the record; or
    /// why it cannot serve. Spans go into its text, with the rooms of renamed
    /// places ([`with_rooms`]); goals and place ids follow renamed places
    /// ([`goals`], [`place_ids`]); Scene objects are bound to this run's
    /// ([`TaskMemory::objects`]); a reference to a kept step names this run's
    /// step in its place; task ids become this task's.
    async fn instantiate(
        &mut self,
        source: &Source<'_>,
        state: &Value,
    ) -> Result<(Value, Value), String> {
        let (episode, kept) = (source.episode, &source.reply);
        let stale = stale(episode, source.segment, kept);
        if !stale.is_empty() {
            return Err(format!(
                "says what the kept run found out then: {}",
                stale.join(", ")
            ));
        }
        let (spans, mut rooms) = with_rooms(&source.spans, state, &episode.command, &self.command);
        for pl in &source.extra_places {
            if !rooms.iter().any(|r| r.eq_ignore_ascii_case(pl)) {
                rooms.push(pl.clone());
            }
        }
        // What the command names, without the scene its text first sets.
        let said = clauses::command_line(&self.command).to_string();
        let mut reply = kept.clone();
        put_in(&mut reply, &spans);
        if !source.whole {
            own_names(episode, &reply["rtdl"], &spans, &said, &source.extra_places)?;
        }
        let mut bound = serde_json::Map::new();
        let mut places = Places::of(episode, state, &spans, rooms);
        let start = (episode.segments[0].robot.or(self.began_at), self.began_at);
        places.start = self.began_at;
        let moves = goals(&places, &reply["rtdl"], &spans, &said, start, &mut bound)?;
        if places.changed
            && let Some(region) = regions(&reply["rtdl"])
                .into_iter()
                .find(|region| !places.named(&said, region))
        {
            return Err(format!(
                "searches the {region}, which this command does not name"
            ));
        }
        let mut ids = place_ids(&places, &reply["rtdl"], &spans, &said, &mut bound)?;
        let (objects, relabels) = self
            .objects(source, &spans, &places, state, &mut bound)
            .await?;
        ids.extend(objects);
        let ops = &source.ops;
        let binds: HashSet<String> = crate::speculation::do_nodes(&reply["rtdl"])
            .iter()
            .filter_map(|node| node["bind"].as_str().map(String::from))
            .collect();
        rewrite(&mut reply["rtdl"], &ids, ops, &moves, &binds)?;
        let mut picked: Vec<String> = relabels.iter().map(|(_, now)| norm_label(now)).collect();
        for (old, now) in relabels {
            put_in(&mut reply, &[(old.clone(), now.clone())]);
            bound.insert(old, json!(now));
        }
        // A kept object is this command's only where the command names it,
        // the decision model picked it, this run found it, or the kept
        // planner chose it for a kind of object this command names too: a
        // whole kept run's as much as a clause's.
        let mut now = labels_listed(&state["objects"]);
        for output in self.outputs.values() {
            now.extend(labels_listed(
                &serde_json::from_str(output).unwrap_or_default(),
            ));
        }
        if self.curate {
            let extra = self
                .finalize_curated_labels(&mut reply["rtdl"], &now, state)
                .await?;
            picked.extend(extra);
        }
        // What this run's own steps found is what "it" may be.
        let found: HashSet<String> = self
            .outputs
            .values()
            .flat_map(|o| labels_listed(&serde_json::from_str(o).unwrap_or_default()))
            .map(|(_, label)| norm_label(&label))
            .collect();
        // A label the kept planner chose for a kind of object this command names too.
        let kinds: Vec<String> = clauses::split(&episode.command)
            .iter()
            .flat_map(|c| c.names().to_vec())
            .chain(subtasks::subtask_names(episode))
            .filter(|name| !places.hold(name) && contains_word(&said, name))
            .collect();
        let chosen = |label: &str| {
            !kinds.is_empty() && !contains_word(clauses::command_line(&episode.command), label)
        };
        let foreign = labels_named(&reply, &now).into_iter().find(|label| {
            !label.is_empty()
                && label != "person"
                && !contains_word(&said, label)
                && !picked.contains(label)
                && !found.contains(label)
                && !chosen(label)
        });
        if let Some(label) = foreign {
            return Err(format!(
                "acts on the {label}, which this command does not name"
            ));
        }
        if self.curate {
            // Prevent a kept object ID from another room (e.g. a bedroom rubiks_cube)
            // sneaking into an unrelated command (e.g. a living room food task) when
            // `spans` was empty on a pronoun clause like "get it".
            for id in ids_in(&reply["rtdl"]) {
                let lbl = now.get(&id).map(|l| norm_label(l)).unwrap_or_default();
                if lbl.is_empty() || lbl == "person" {
                    continue;
                }
                let in_said = contains_word(&said, &lbl);
                let in_picked = picked.contains(&lbl);
                let in_found = found.contains(&lbl);
                let in_named_room = object_in_named_rooms(&id, &said, &state["objects"]);
                if !in_said && !in_picked && !in_found && !in_named_room {
                    return Err(format!(
                        "bound {id} ({lbl}) is not in this command's rooms or found objects"
                    ));
                }
            }
        }
        // Only the updates the kept planner made to the task its tree served.
        let kept_task = &kept["rtdl_parent_task_id"];
        if let Some(updates) = reply["task_updates"].as_array_mut() {
            updates.retain(|u| u["task_id"] == *kept_task || u["task_id"] == "new");
            updates
                .iter_mut()
                .for_each(|u| u["task_id"] = json!(self.task_id));
        }
        reply["rtdl_parent_task_id"] = json!(self.task_id);
        reply["message_updates"] = json!([]);
        Ok((reply, Value::Object(bound)))
    }

    /// Each Scene object id tree `kept` names, bound to this run's object: one
    /// bound so earlier this turn as before; the kept object itself where it is
    /// still listed as what the command names (not a person, where the command
    /// names another); else one of the label the spans give ([`bind_label`]).
    /// A word the command puts in for an object stands for the label
    /// [`TaskMemory::label_for`] gives: for a label the kept planner chose for
    /// a kind of object the command now names otherwise, and for an object the
    /// kept command named where this one names a kind ("food") that no object
    /// is listed by. Also those labels to put in for what they stand for. No two
    /// kept ids become one.
    async fn objects(
        &mut self,
        source: &Source<'_>,
        spans: &[(String, String)],
        places: &Places<'_>,
        state: &Value,
        bound: &mut serde_json::Map<String, Value>,
    ) -> Result<(HashMap<String, String>, Spans), String> {
        let (episode, kept) = (source.episode, &source.reply);
        let labels = &episode.segments[source.segment].labels;
        let listed = labels_listed(&state["objects"]);
        let found_now: HashMap<String, String> = self
            .outputs
            .values()
            .flat_map(|o| labels_listed(&serde_json::from_str(o).unwrap_or_default()))
            .collect();
        // Objects the kept run acted on, by id or by name; not words it only looked for.
        let acted: HashSet<String> = episode
            .segments
            .iter()
            .flat_map(|s| {
                let reply: Value = serde_json::from_str(&s.reply).unwrap_or_default();
                let named = nodes(&reply["rtdl"]).into_iter().filter_map(|v| match v {
                    Value::String(id) => s.labels.get(id).map(|l| norm_label(l)),
                    Value::Object(fields) => fields
                        .get("object")?
                        .as_str()
                        .filter(|l| !l.starts_with("scene.object."))
                        .map(norm_label),
                    _ => None,
                });
                named.collect::<Vec<_>>()
            })
            .collect();
        let is_object = |word: &str| !places.hold(word) && !names_person(word);
        let was_acted = |word: &str| acted.iter().any(|label| contains_word(label, word));
        // Kinds the command names otherwise that no label the kept run acted on holds.
        let kinds: Vec<&(String, String)> = spans
            .iter()
            .filter(|(old, _)| is_object(old) && !was_acted(old))
            .collect();
        let mut chosen: Vec<String> = labels_named(kept, labels)
            .into_iter()
            .filter(|label| {
                !kinds.is_empty()
                    && chosen_for_kind(label, &episode.command)
                    && replace_spans(label, spans) == *label
                    && !places.hold(label)
            })
            .collect();
        chosen.sort();
        // What each kept label (or word put in) stands for now: an object and its label, or a label to search.
        let mut stands: HashMap<String, (Option<String>, String)> = HashMap::new();
        let mut relabels: Spans = Vec::new();
        match (chosen.as_slice(), kinds.as_slice()) {
            ([], _) => {}
            ([label], [(_, new)]) => {
                let (id, now) = self.label_for_checked(new, state).await?;
                relabels.push((label.clone(), now.clone()));
                stands.insert(label.clone(), (id, now));
            }
            _ => {
                let new: Vec<&str> = kinds.iter().map(|(_, new)| new.as_str()).collect();
                return Err(format!(
                    "cannot tell which of {} the command's {} stands for",
                    chosen.join(", "),
                    new.join(", ")
                ));
            }
        }
        for (old, new) in spans
            .iter()
            .filter(|(old, _)| is_object(old) && was_acted(old))
        {
            let (id, now) = self.label_for_checked(new, state).await?;
            let changed = if self.curate {
                now != *new
            } else {
                now != norm_label(new)
            };
            if changed {
                relabels.push((new.clone(), now.clone()));
                stands.insert(norm_label(&replace_spans(old, spans)), (id, now));
            }
        }
        let person_changed = spans.iter().any(|(old, _)| names_person(old));
        // Ids are bound per kept run: two kept runs may know one object by two ids.
        let run_key = format!("{}|{}|", episode.when, episode.command);
        let mut ids = HashMap::new();
        for id in ids_in(&kept["rtdl"]) {
            if ids.contains_key(&id) {
                continue;
            }
            let key = format!("{run_key}{id}");
            let now = match self.bound.get(&key) {
                Some(now) => now.clone(),
                None => {
                    let label = norm_label(
                        labels
                            .get(&id)
                            .ok_or_else(|| format!("{id} has no kept label"))?,
                    );
                    let renamed = replace_spans(&label, spans);
                    let still = listed.get(&id).or(found_now.get(&id));
                    let now = match stands.get(&label).or(stands.get(&renamed)) {
                        Some((Some(picked), _)) => picked.clone(),
                        Some((None, now)) => bind_label(now, &found_now, &state["objects"])?,
                        None if renamed == label
                            && !(label == "person" && person_changed)
                            && still.is_some_and(|l| norm_label(l) == label) =>
                        {
                            id.clone()
                        }
                        None => bind_label(&renamed, &found_now, &state["objects"])?,
                    };
                    let mine = self.bound.iter().filter(|(k, _)| k.starts_with(&run_key));
                    if let Some((other, _)) = mine.into_iter().find(|(_, n)| **n == now) {
                        let other = other.trim_start_matches(&run_key);
                        return Err(format!("{id} and {other} would both be {now}"));
                    }
                    self.bound.insert(key, now.clone());
                    now
                }
            };
            bound.insert(id.clone(), json!(now));
            ids.insert(id, now);
        }
        Ok((ids, relabels))
    }

    /// The label this run's steps use for object word `word`: the word itself
    /// where Scene lists, or this run found, an object by it; else the label
    /// of the object of that kind the decision model picks among those listed,
    /// with its id; else the word, for a find to look for. Asked once a turn.
    async fn label_for(&mut self, word: &str, state: &Value) -> (Option<String>, String) {
        let word = norm_label(word);
        if let Some(known) = self.labels_for.get(&word) {
            return known.clone();
        }
        let mut listed = labels_listed(&state["objects"]);
        for output in self.outputs.values() {
            listed.extend(labels_listed(
                &serde_json::from_str(output).unwrap_or_default(),
            ));
        }
        let known = if listed.values().any(|label| norm_label(label) == word) {
            (None, word.clone())
        } else {
            let wanted = [word.clone()];
            let picks = crate::speculation::choose_objects(
                "task-memory",
                &self.command,
                self.tau,
                &wanted,
                &state["objects"],
            )
            .await;
            let picked = picks.as_ref().ok().and_then(|p| p.get(&word));
            match picked.and_then(|id| Some((id.clone(), norm_label(listed.get(id)?)))) {
                Some((id, label)) => (Some(id), label),
                None => {
                    log(json!({"what": "search", "word": word, "why": picks.err()}));
                    (None, word.clone())
                }
            }
        };
        self.labels_for.insert(word, known.clone());
        known
    }

    /// Strict label resolution when `curate_memory` is enabled: returns raw
    /// Scene underscore labels and refuses unresolved category words instead
    /// of passing hypernyms like `food` or `drink` to `scene/find`.
    async fn label_for_checked(
        &mut self,
        word: &str,
        state: &Value,
    ) -> Result<(Option<String>, String), String> {
        if !self.curate {
            return Ok(self.label_for(word, state).await);
        }
        let norm_word = norm_label(word);
        if let Some((id, label)) = self.labels_for.get(&norm_word).cloned() {
            if is_category_word(&norm_label(&label)) {
                return Err(format!("unresolved category word '{norm_word}'"));
            }
            return Ok((id, label));
        }
        let mut listed = labels_listed(&state["objects"]);
        for output in self.outputs.values() {
            listed.extend(labels_listed(
                &serde_json::from_str(output).unwrap_or_default(),
            ));
        }
        if let Some(raw) = listed.values().find(|l| norm_label(l) == norm_word) {
            let known = (None, raw.clone());
            self.labels_for.insert(norm_word, known.clone());
            return Ok(known);
        }
        if is_category_word(&norm_word)
            && let Some((id, raw)) = self.known_concrete_for_category(&norm_word, state)
        {
            log(json!({"what": "memory_category_bind", "word": norm_word, "label": raw, "id": id}));
            let known = (Some(id), raw);
            self.labels_for.insert(norm_word, known.clone());
            return Ok(known);
        }
        let wanted = [norm_word.clone()];
        let picks = crate::speculation::choose_objects(
            "task-memory",
            &self.command,
            self.tau,
            &wanted,
            &state["objects"],
        )
        .await;
        let picked = picks.as_ref().ok().and_then(|p| p.get(&norm_word));
        if let Some((id, raw)) = picked.and_then(|id| Some((id.clone(), listed.get(id)?.clone()))) {
            let known = (Some(id), raw);
            self.labels_for.insert(norm_word, known.clone());
            return Ok(known);
        }
        if is_category_word(&norm_word) {
            log(json!({"what": "refuse_category", "word": norm_word, "why": picks.err()}));
            self.labels_for
                .insert(norm_word.clone(), (None, norm_word.clone()));
            return Err(format!("unresolved category word '{norm_word}'"));
        }
        let canonical = norm_word.replace(' ', "_");
        let known = (None, canonical);
        self.labels_for.insert(norm_word, known.clone());
        Ok(known)
    }

    /// Walk `tree` and ensure every `find.args.label` and non-id `pick.args.object`
    /// uses a concrete raw Scene underscore label rather than a category word
    /// or space-separated phrase.
    async fn finalize_curated_labels(
        &mut self,
        tree: &mut Value,
        listed: &HashMap<String, String>,
        state: &Value,
    ) -> Result<Vec<String>, String> {
        let mut labels_to_resolve: Vec<String> = Vec::new();
        collect_label_args(tree, &mut labels_to_resolve);
        let mut map: HashMap<String, String> = HashMap::new();
        let mut extra_picked: Vec<String> = Vec::new();
        for raw in labels_to_resolve {
            if map.contains_key(&raw) {
                continue;
            }
            let nw = norm_label(&raw);
            if is_category_word(&nw) {
                let (_, resolved) = self.label_for_checked(&raw, state).await?;
                extra_picked.push(norm_label(&resolved));
                map.insert(raw, resolved);
            } else if let Some(scene_lbl) = listed.values().find(|l| norm_label(l) == nw) {
                if *scene_lbl != raw {
                    map.insert(raw, scene_lbl.clone());
                }
            } else if raw.contains(' ') {
                map.insert(raw, nw.replace(' ', "_"));
            }
        }
        if !map.is_empty() {
            rewrite_label_args(tree, &map);
        }
        Ok(extra_picked)
    }

    /// True if `tree`'s first `find` searches the exact same `(label, region)`
    /// that the immediately preceding tree returned `empty` on, without the
    /// robot having moved or `tree` navigating elsewhere (`> 0.5 m`) first.
    fn repeats_empty_find(&self, tree: &Value, state: &Value) -> bool {
        let Some(last) = self.run.last() else {
            return false;
        };
        let Ok(last_reply) = serde_json::from_str::<Value>(&last.reply) else {
            return false;
        };
        let last_dos = crate::speculation::do_nodes(&last_reply["rtdl"]);
        let mut empty_finds: Vec<(String, String)> = Vec::new();
        for (i, node) in last_dos.iter().enumerate() {
            if last.signature.get(i).is_some_and(|s| s == "empty")
                && clauses::kind_of(last, i) == "find"
                && let Some(lbl) = node["args"]["label"].as_str()
            {
                let reg = node["args"]["region"]
                    .as_str()
                    .unwrap_or_default()
                    .to_lowercase();
                empty_finds.push((norm_label(lbl), reg));
            }
        }
        if empty_finds.is_empty() {
            return false;
        }
        let now_robot = robot_at(state);
        if let (Some(prev_r), Some(now_r)) = (last.robot, now_robot)
            && distance(prev_r, now_r) > 0.5
        {
            return false;
        }
        let mut moved_before_find = false;
        for node in crate::speculation::do_nodes(tree) {
            let cap = node["cap"].as_str().unwrap_or_default();
            let short = cap.rsplit('/').next().unwrap_or(cap);
            if short == "navigate" {
                if let Some(goal) = crate::watch::position(&node["args"]["goal"]) {
                    if now_robot.is_none_or(|r| distance(r, goal) > 0.5) {
                        moved_before_find = true;
                    }
                } else {
                    moved_before_find = true;
                }
            } else if short == "find" {
                if moved_before_find {
                    return false;
                }
                if let Some(lbl) = node["args"]["label"].as_str() {
                    let reg = node["args"]["region"]
                        .as_str()
                        .unwrap_or_default()
                        .to_lowercase();
                    return empty_finds.contains(&(norm_label(lbl), reg));
                }
                return false;
            }
        }
        false
    }

    /// Number of curated episodes in `self.kept` that operated in any room
    /// named by this command (so warm rooms are not treated as cold-start).
    fn room_episodes(&self, state: &Value) -> u32 {
        let said = clauses::command_line(&self.command).to_lowercase();
        let mut rooms: HashSet<String> = HashSet::new();
        if let Some(map) = state["objects"].as_object() {
            for r in map.keys() {
                if r != "elsewhere" && contains_word(&said, r) {
                    rooms.insert(r.to_lowercase());
                }
            }
        }
        if let Some(rooms_of) = state["rooms_of"].as_object() {
            for (pl, room) in rooms_of {
                if contains_word(&said, pl)
                    && let Some(r) = room.as_str()
                {
                    rooms.insert(r.to_lowercase());
                }
            }
        }
        if rooms.is_empty() {
            return 0;
        }
        let rooms_of = state["rooms_of"].as_object();
        self.kept
            .iter()
            .filter(|ep| {
                let ec = clauses::command_line(&ep.command).to_lowercase();
                if rooms.iter().any(|r| contains_word(&ec, r)) {
                    return true;
                }
                if let Some(rof) = rooms_of {
                    for (pl, room) in rof {
                        if let Some(r) = room.as_str()
                            && rooms.contains(&r.to_lowercase())
                            && contains_word(&ec, pl)
                        {
                            return true;
                        }
                    }
                }
                false
            })
            .count() as u32
    }

    /// Resolve a hypernym category word (`food`, `drink`, `toy`, `snack`, `fabric`)
    /// in 0 ms using curated prior episodes or lessons, grounded to an object
    /// currently listed in `state["objects"]` inside this command's target room(s).
    fn known_concrete_for_category(
        &self,
        norm_word: &str,
        state: &Value,
    ) -> Option<(String, String)> {
        let said = clauses::command_line(&self.command);
        let room_objs = objects_in_target_rooms(said, state);
        if room_objs.is_empty() {
            return None;
        }
        let find_live = |candidate_label: &str| -> Option<(String, String)> {
            let cn = norm_label(candidate_label);
            if cn.is_empty() || cn == "person" || is_category_word(&cn) {
                return None;
            }
            room_objs.iter().find_map(|obj| {
                let raw = obj["label"].as_str()?;
                let id = obj["id"].as_str()?;
                (norm_label(raw) == cn).then(|| (id.to_string(), raw.to_string()))
            })
        };
        // 1. Check curated lessons mentioning this category (newest first).
        for lesson in self.lessons.iter().rev() {
            if norm_label(&lesson.key) == norm_word || contains_word(&lesson.rule, norm_word) {
                let rule_lc = lesson.rule.to_lowercase().replace('\'', "");
                for obj in &room_objs {
                    if let (Some(id), Some(raw)) = (obj["id"].as_str(), obj["label"].as_str()) {
                        let nr = norm_label(raw);
                        if !nr.is_empty()
                            && !is_category_word(&nr)
                            && (contains_word(&rule_lc, &raw.to_lowercase())
                                || contains_word(&rule_lc, &nr))
                        {
                            return Some((id.to_string(), raw.to_string()));
                        }
                    }
                }
            }
        }
        // 2. Check curated episodes whose command named this category (newest first).
        for ep in self.kept.iter().rev() {
            let ep_cmd = clauses::command_line(&ep.command);
            if !contains_word(ep_cmd, norm_word) {
                continue;
            }
            for seg in &ep.segments {
                let Ok(reply) = serde_json::from_str::<Value>(&seg.reply) else {
                    continue;
                };
                let mut concrete = Vec::new();
                collect_label_args(&reply["rtdl"], &mut concrete);
                for id in ids_in(&reply["rtdl"]) {
                    if let Some(lbl) = seg.labels.get(&id) {
                        concrete.push(lbl.clone());
                    }
                }
                concrete.extend(seg.found.iter().cloned());
                for lbl in concrete {
                    if let Some(found) = find_live(&lbl) {
                        return Some(found);
                    }
                }
            }
        }
        None
    }

    /// Fast zero-LLM Tree 0 gate (`memory_state_gate`): skips low-yield or
    /// ambiguous Tree 0 candidates before spending ~1 s asking T1, letting
    /// `opening_move` + tailored slow planning start immediately.
    fn tree0_fast_gate(
        &self,
        kept_tree: &Value,
        spans: &[(String, String)],
        episode: &Episode,
        local_kept: Option<u32>,
        state: &Value,
    ) -> Option<String> {
        let places = Places::of(episode, state, spans, Vec::new());
        let place_changed = spans.iter().any(|(old, _)| places.hold(old));
        let object_changed = spans
            .iter()
            .any(|(old, _)| !places.hold(old) && !names_person(old));

        // 1. Cold-start cross-domain Tree 0 guard: rewriting BOTH room/place and
        // object with zero local provenance is high-risk when opening_move can
        // already overlap Tree 0 planning.
        if place_changed && object_changed && local_kept.unwrap_or(0) == 0 {
            return Some("cross-room and cross-object Tree 0 with no local record".into());
        }

        // 2. Ambiguous category word on Tree 0: if a replaced object word is a
        // hypernym category (`food`, `drink`, `toy`, `snack`, ...) and the target
        // room has multiple objects (or no unique match), skip calling T1 on Tree 0
        // unless this exact `(category, place)` was already handled without changing place.
        let said = clauses::command_line(&self.command);
        let unresolved_cat_span = spans.iter().any(|(old, new)| {
            let nw = norm_label(new);
            !places.hold(old)
                && is_category_word(&nw)
                && self.known_concrete_for_category(&nw, state).is_none()
        });
        if unresolved_cat_span && (place_changed || local_kept.unwrap_or(0) == 0) {
            let room_objs = objects_in_named_rooms(said, &state["objects"]);
            if room_objs.len() > 1 {
                return Some(
                    "ambiguous category word on Tree 0 with multiple listed room objects".into(),
                );
            }
        }

        // 3. State-view efficiency gate: if a concrete target object is already
        // FRESHLY SEEN (`restored != true`) in the target room, don't degrade to
        // generic room-center `goal_region` + `find` blind search.
        let starts_room_search = {
            let dos = crate::speculation::do_nodes(kept_tree);
            let has_goal_region = dos.iter().any(|n| {
                n["cap"]
                    .as_str()
                    .is_some_and(|c| c.ends_with("/goal_region") || c == "goal_region")
            });
            let has_find = dos.iter().any(|n| {
                n["cap"]
                    .as_str()
                    .is_some_and(|c| c.ends_with("/find") || c == "find")
            });
            let has_goal_near = dos.iter().any(|n| {
                n["cap"]
                    .as_str()
                    .is_some_and(|c| c.ends_with("/goal_near") || c == "goal_near")
            });
            has_goal_region && has_find && !has_goal_near
        };
        if starts_room_search {
            let freshly_seen = objects_in_named_rooms(said, &state["objects"])
                .into_iter()
                .any(|obj| {
                    obj["restored"] != true
                        && obj["label"].as_str().is_some_and(|lbl| {
                            let nl = norm_label(lbl);
                            !nl.is_empty() && nl != "person" && contains_word(said, &nl)
                        })
                });
            if freshly_seen {
                return Some("target object is freshly seen; skip room-center search".into());
            }
        }
        None
    }

    /// Merge the immediately following bindable single-part clause program into
    /// `reply` as one `"op": "sequence"` tree (`memory_merge_clauses`), eliminating
    /// an extra inter-tree gap whenever no dynamic discovery (`find`/`ask_name`)
    /// sits between them.
    async fn try_merge_next_clause(
        &mut self,
        clauses: &[Clause],
        first_program: usize,
        reply: &mut Value,
        places: &HashMap<String, Point>,
        state: &Value,
    ) {
        let last_served = match self.serving_clauses.iter().copied().max() {
            Some(c) => c,
            None => return,
        };
        let next_at = last_served + 1;
        if next_at > clauses.len() || self.served_clauses.contains(&next_at) {
            return;
        }
        if next_at == clauses.len()
            && clauses
                .get(last_served)
                .is_some_and(|c| c.action == clauses::Action::Give)
        {
            return;
        }
        // Do not merge past a discovery step (`find` or `ask_name`): the next
        // clause needs the live discovery output before binding/executing.
        let first_dos = crate::speculation::do_nodes(&reply["rtdl"]);
        let ends_with_discovery = first_dos.iter().any(|n| {
            let cap = n["cap"].as_str().unwrap_or_default();
            let short = cap.rsplit('/').next().unwrap_or(cap);
            matches!(short, "find" | "ask_name")
        });
        if ends_with_discovery {
            return;
        }
        let first_approached = first_dos.iter().any(|n| {
            let cap = n["cap"].as_str().unwrap_or_default();
            let short = cap.rsplit('/').next().unwrap_or(cap);
            matches!(short, "goal_near" | "navigate")
        });

        let ranked = self.programs_for(clauses, next_at, places);
        for (p2, spans2) in ranked {
            if p2 == first_program || self.tried.contains(&p2) {
                continue;
            }
            let prog2 = self.programs[p2].clone();
            // Only merge single-part programs cleanly.
            if prog2.parts.len() != 1 {
                continue;
            }
            let covers2 = next_at..=next_at + prog2.last - prog2.clause;
            if covers2
                .clone()
                .any(|k| self.served_clauses.contains(&k) || self.serving_clauses.contains(&k))
            {
                continue;
            }
            let (seg2, steps2) = &prog2.parts[0];
            let kept2 = &self.kept[prog2.episode];
            let acting2 = clauses::acting_kinds(&kept2.segments[*seg2], steps2);
            if acting2.first().map(String::as_str) == Some("pick") && !first_approached {
                continue;
            }
            let Ok(kept_val2) = serde_json::from_str::<Value>(&kept2.segments[*seg2].reply) else {
                continue;
            };
            let Some(mut tree2) = clauses::slice(&kept_val2["rtdl"], steps2) else {
                continue;
            };
            if tree2["op"] != "sequence" {
                tree2 = json!({"op": "sequence", "children": [tree2]});
            }
            let reply2_raw = json!({"content": "", "rtdl": tree2, "task_updates": []});
            let (ops2, looked2) =
                self.steps_by_role(&prog2, next_at, &reply2_raw["rtdl"], clauses, state);
            let mut spans2 = spans2;
            for span in looked2 {
                if !spans2.iter().any(|(old, _)| *old == span.0) {
                    spans2.push(span);
                }
            }
            let ep2 = self.kept[prog2.episode].clone();
            let source2 = Source {
                episode: &ep2,
                segment: *seg2,
                reply: reply2_raw,
                spans: spans2,
                whole: false,
                ops: ops2,
                extra_places: Vec::new(),
            };
            if let Ok((inst2, _)) = self.instantiate(&source2, state).await {
                let mut ch1 = match (
                    reply["rtdl"]["op"].as_str(),
                    reply["rtdl"]["children"].as_array(),
                ) {
                    (Some("sequence"), Some(arr)) => arr.clone(),
                    _ => vec![reply["rtdl"].clone()],
                };
                let ch2 = match (
                    inst2["rtdl"]["op"].as_str(),
                    inst2["rtdl"]["children"].as_array(),
                ) {
                    (Some("sequence"), Some(arr)) => arr.clone(),
                    _ => vec![inst2["rtdl"].clone()],
                };
                // Avoid colliding `bind` variable names across merged trees.
                let binds1: HashSet<String> = crate::speculation::do_nodes(&reply["rtdl"])
                    .iter()
                    .filter_map(|n| n["bind"].as_str().map(String::from))
                    .collect();
                let collides = crate::speculation::do_nodes(&inst2["rtdl"])
                    .iter()
                    .filter_map(|n| n["bind"].as_str())
                    .any(|b| binds1.contains(b));
                if collides {
                    continue;
                }
                ch1.extend(ch2);
                let (first2, last2) = prog2.covers[0];
                let serves2: Vec<usize> =
                    (next_at + first2 - prog2.clause..=next_at + last2 - prog2.clause).collect();
                self.serving_clauses.extend(serves2.iter().copied());
                self.tried.insert(p2);
                let text = self
                    .serving_clauses
                    .iter()
                    .map(|&k| clauses.get(k).map_or("going back", |c| c.text.as_str()))
                    .collect::<Vec<_>>()
                    .join(", then ");
                let total_steps = ch1.len();
                reply["rtdl"] = json!({
                    "op": "sequence",
                    "description": text,
                    "children": ch1,
                });
                reply["content"] = json!(format!("Next: {text}."));
                reply["rtdl_description"] = json!(text);
                log(json!({
                    "what": "merge", "tree": self.run.len(),
                    "programs": [first_program, p2],
                    "clauses": self.serving_clauses, "steps": total_steps,
                }));
                break;
            }
        }
    }

    /// Distilled lessons from past runs relevant to this command (Orbit B),
    /// injected once into round-0 `runtime_context` (after `environment_live`)
    /// so both slow-model planning and D3 background pre-planning benefit
    /// without disturbing the static system prompt cache.
    pub(crate) fn lessons_section(&self, state: &Value) -> String {
        if !self.use_lessons || self.lessons.is_empty() {
            return String::new();
        }
        let said = clauses::command_line(&self.command).to_lowercase();
        let mut command_rooms: Vec<String> = Vec::new();
        if let Some(rooms_of) = state["rooms_of"].as_object() {
            for (place, room) in rooms_of {
                if contains_word(&said, place)
                    && let Some(r) = room.as_str()
                {
                    command_rooms.push(r.to_lowercase());
                }
            }
        }
        let mut scored: Vec<(u8, f64, &Lesson)> = self
            .lessons
            .iter()
            .filter_map(|l| {
                let key = l.key.to_lowercase();
                let key_norm = norm_label(&key);
                let score = if contains_word(&said, &key)
                    || contains_word(&said, &key_norm)
                    || command_rooms.iter().any(|r| r == &key)
                {
                    3
                } else if l.scope == "skill" || l.scope == "general" {
                    1
                } else {
                    0
                };
                (score > 0).then_some((score, l.when, l))
            })
            .collect();
        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        let mut out = String::new();
        let mut keys: Vec<&str> = Vec::new();
        for (_, _, lesson) in scored.into_iter().take(4) {
            let line = format!(
                "- [{}:{}] {}
",
                lesson.scope, lesson.key, lesson.rule
            );
            if out.len() + line.len() > 600 {
                break;
            }
            out.push_str(&line);
            keys.push(&lesson.key);
        }
        if out.is_empty() {
            return String::new();
        }
        log(json!({"what": "lessons_injected", "count": keys.len(), "keys": keys}));
        format!(
            "Lessons from prior runs in this arena (use concrete object labels, approach before pick/place, and anticipate these failure modes in pre-planning):
{out}"
        )
    }

    /// If the immediately preceding tree ended with a `failed` step, try to
    /// serve a curated recovery segment matching `(failed_contract, place)`
    /// immediately (bypassing a slow-model failure-replan stall).
    /// Build memory-driven guidance for D3 speculation (`Speculation::start`):
    /// - `memory_d3_risk`: local `(contract, place)` failure & stop risk floors;
    /// - `memory_d3_hints`: concrete entity/clause hints for success branches and
    ///   curated failure/recovery strategy hints for failure/stop branches;
    /// - `memory_d3_choose`: verified concrete category priors for `choose_objects`.
    pub(crate) fn d3_guidance(
        &self,
        plan: &Plan,
        state: &Value,
    ) -> Option<crate::speculation::D3MemoryGuidance> {
        if !self.d3_risk && !self.d3_hints && !self.d3_choose {
            return None;
        }
        let said = clauses::command_line(&self.command);
        let cmd_places = places_mentioned(said, state);
        let mut g = crate::speculation::D3MemoryGuidance::default();

        // 1. Per-(contract, place) risk floors for failure and read-set stop branches.
        if self.d3_risk {
            let places_map = self.places_now(state);
            for node in &plan.nodes {
                let Some(call) = node.call.as_ref() else {
                    continue;
                };
                let short = short_contract(&call.contract_id);
                if !matches!(short, "place" | "pick" | "navigate" | "goal_near") {
                    continue;
                }
                let args: Value = serde_json::from_str(&call.args_json).unwrap_or_default();
                let step_places = infer_step_places(short, &args, &places_map, &cmd_places);
                let mut floor: f64 = 0.0;
                for pl in &step_places {
                    floor = floor.max(self.local_step_risk(short, pl));
                }
                if floor >= 0.10 {
                    g.op_failure_floors.insert(node.op_id.clone(), floor);
                }
            }
            for pl in &cmd_places {
                let sr = self.local_step_risk("stop", pl);
                if sr >= 0.10 {
                    g.stop_rate_floor = g.stop_rate_floor.max(sr.min(0.8));
                }
            }
        }

        // 2. Concrete category priors (shared by d3_choose and d3_hints).
        let mut concrete_bindings: Vec<(String, String)> = Vec::new();
        if self.d3_choose || self.d3_hints {
            for &cat in CATEGORY_WORDS {
                if contains_word(said, cat)
                    && let Some((_, raw_label)) = self.known_concrete_for_category(cat, state)
                {
                    concrete_bindings.push((cat.to_string(), raw_label.clone()));
                    if self.d3_choose {
                        g.category_priors.insert(cat.to_string(), raw_label);
                    }
                }
            }
        }

        // 3. Compact prompt hints for D3 success & failure/stop branches (prefix-cache safe).
        if self.d3_hints {
            // Success hint: verified concrete labels + proven continuation skeleton.
            let mut s_parts: Vec<String> = Vec::new();
            if !concrete_bindings.is_empty() {
                let pairs: Vec<String> = concrete_bindings
                    .iter()
                    .map(|(cat, lbl)| format!("'{cat}' -> '{lbl}'"))
                    .collect();
                s_parts.push(format!(
                    "Memory prior (verified in this arena): {}; prefer binding {{\"var\":\"<find_op>\",\"path\":[\"objects\",0,\"id\"]}} or the verified concrete label instead of replying NEEDS_RESULTS.",
                    pairs.join(", ")
                ));
            }
            if let Some(skel) = self.remaining_clause_skeleton(state) {
                s_parts.push(format!("Proven clean continuation pattern: {skel}."));
            }
            if !s_parts.is_empty() {
                let mut hint = s_parts.join(" ");
                hint.truncate(380);
                g.success_hint = Some(hint);
            }

            // Failure / stop hint: relevant curated lessons + strategy advice (no raw poses).
            let mut f_parts: Vec<String> = Vec::new();
            let lessons_blk = self.lessons_section(state);
            if !lessons_blk.is_empty() {
                let compact: Vec<&str> = lessons_blk.lines().take(2).collect();
                if !compact.is_empty() {
                    f_parts.push(compact.join(" "));
                }
            }
            for rec in self.recoveries.iter().rev() {
                let pl = norm_label(&rec.place);
                if pl.is_empty() || cmd_places.iter().any(|cp| norm_label(cp) == pl) {
                    let steps: Vec<&str> = rec
                        .segment
                        .contracts
                        .iter()
                        .map(|c| short_contract(c))
                        .collect();
                    if !steps.is_empty() {
                        f_parts.push(format!(
                            "Past recovery after {} failure near '{}': try {} using freshly computed goal_near rather than stale coordinates.",
                            rec.failed_contract,
                            rec.place,
                            steps.join(" -> ")
                        ));
                        break;
                    }
                }
            }
            f_parts.push(
                "Memory failure guidance: do NOT retry the exact same failed goal pose or stale object_id unchanged; re-query goal_near on a freshly observed object, try another viewpoint, or report inability and return if a target surface has no free space."
                    .into(),
            );
            let mut f_hint = f_parts.join(" ");
            f_hint.truncate(420);
            g.failure_hint = Some(f_hint);
        }

        if g.op_failure_floors.is_empty()
            && g.stop_rate_floor <= 0.0
            && g.success_hint.is_none()
            && g.failure_hint.is_none()
            && g.category_priors.is_empty()
        {
            return None;
        }
        log(json!({
            "what": "d3_guidance",
            "tree": self.run.len(),
            "op_floors": g.op_failure_floors,
            "stop_floor": g.stop_rate_floor,
            "category_priors": g.category_priors,
            "has_success_hint": g.success_hint.is_some(),
            "has_failure_hint": g.failure_hint.is_some(),
        }));
        Some(g)
    }

    /// Posterior failure/stop rate for `(contract, place)` from stored step risks,
    /// recoveries, and failed clause records.
    fn local_step_risk(&self, contract: &str, place: &str) -> f64 {
        let np = norm_label(place);
        if np.is_empty() {
            return 0.0;
        }
        let mut emp_total: u32 = 0;
        let mut emp_post: f64 = 0.0;
        for rs in &self.step_risks {
            if rs.contract == contract && norm_label(&rs.place) == np {
                emp_total = emp_total.max(rs.total);
                if rs.failures >= 1 {
                    let post = (rs.failures as f64 + 0.5) / (rs.total as f64 + 2.0);
                    emp_post = emp_post.max(post);
                }
            }
        }
        let mut best = emp_post;
        // Bootstrap from curated recoveries / failed clause places only until
        // empirical `step_risks` accumulates >= 3 observations for `(contract, place)`,
        // preventing stale recovery entries from inflating background branches forever.
        if emp_total < 3 {
            if contract != "stop"
                && self
                    .recoveries
                    .iter()
                    .any(|r| r.failed_contract == contract && norm_label(&r.place) == np)
            {
                best = best.max(0.35);
            }
            if matches!(contract, "pick" | "place") && self.failed_places.contains(&np) {
                best = best.max(0.25);
            }
        }
        best
    }

    /// Concise capability skeleton of the best verified clause program covering
    /// the next remaining clause(s), for conditioning D3's success hypothesis.
    fn remaining_clause_skeleton(&self, state: &Value) -> Option<String> {
        if self.mode != Mode::Clauses || self.programs.is_empty() {
            return None;
        }
        let clauses = clauses::split(&self.command);
        let places = self.places_now(state);
        let at = (0..clauses.len())
            .find(|k| !self.served_clauses.contains(k))
            .unwrap_or(clauses.len());
        if at >= clauses.len() {
            return None;
        }
        let (p, _) = self
            .programs_for(&clauses, at, &places)
            .into_iter()
            .next()?;
        let prog = &self.programs[p];
        let mut caps: Vec<&str> = Vec::new();
        for (seg_idx, step_idxs) in &prog.parts {
            let seg = &self.kept[prog.episode].segments[*seg_idx];
            for &si in step_idxs {
                if let Some(c) = seg.contracts.get(si) {
                    caps.push(short_contract(c));
                }
            }
        }
        if caps.is_empty() {
            return None;
        }
        Some(caps.join(" -> "))
    }

    /// Collect per-(contract, place) execution outcomes from this turn so future
    /// D3 calls know which local steps fail or trigger read-set stops.
    fn collect_step_risks(&self) -> Vec<RiskStat> {
        let said = clauses::command_line(&self.command);
        let cmd_rooms: Vec<String> = self
            .run
            .iter()
            .flat_map(|s| s.places.keys())
            .filter(|pl| contains_word(said, pl))
            .map(|pl| norm_label(pl))
            .collect();
        let mut agg: HashMap<(String, String), (u32, u32)> = HashMap::new();
        for seg in &self.run {
            if seg.signature.is_empty() {
                continue;
            }
            let reply_val: Value = serde_json::from_str(&seg.reply).unwrap_or_default();
            let dos = crate::speculation::do_nodes(&reply_val["rtdl"]);
            let had_fail = seg.signature.iter().any(|s| s == "failed");
            let had_cancel = seg.signature.iter().any(|s| s == "canceled");
            let mut seg_places: HashSet<String> = HashSet::new();
            for (i, (contract, sig)) in seg.contracts.iter().zip(&seg.signature).enumerate() {
                if sig == "skipped" {
                    continue;
                }
                let short = short_contract(contract);
                if !matches!(short, "place" | "pick" | "navigate" | "goal_near") {
                    continue;
                }
                let args = dos.get(i).map(|n| &n["args"]).unwrap_or(&Value::Null);
                let step_pls = infer_step_places(short, args, &seg.places, &cmd_rooms);
                let is_fail = sig == "failed";
                for pl in step_pls {
                    seg_places.insert(pl.clone());
                    let entry = agg.entry((short.to_string(), pl)).or_insert((0, 0));
                    if is_fail {
                        entry.0 += 1;
                    }
                    entry.1 += 1;
                }
            }
            // Record read-set stop outcome per room/place for trees that ran physical actions.
            let stop_places: Vec<String> = if !seg_places.is_empty() {
                seg_places.into_iter().collect()
            } else if seg.contracts.iter().any(|c| {
                matches!(
                    short_contract(c),
                    "place" | "pick" | "navigate" | "goal_near"
                )
            }) {
                cmd_rooms.clone()
            } else {
                Vec::new()
            };
            if !stop_places.is_empty() {
                let stopped = !had_fail && had_cancel;
                for pl in stop_places {
                    let entry = agg.entry(("stop".to_string(), pl)).or_insert((0, 0));
                    if stopped {
                        entry.0 += 1;
                    }
                    entry.1 += 1;
                }
            }
        }
        agg.into_iter()
            .map(|((contract, place), (failures, total))| RiskStat {
                contract,
                place,
                failures,
                total,
            })
            .collect()
    }

    async fn next_recovery(&mut self, state: &Value) -> Option<Value> {
        let last = self.run.last()?;
        let failed_idx = last.signature.iter().position(|s| s == "failed")?;
        let failed_contract = clauses::kind_of(last, failed_idx);
        if failed_contract.is_empty() || self.recoveries.is_empty() {
            return None;
        }
        let said = clauses::command_line(&self.command).to_lowercase();
        // Rank matching recoveries: exact place match first, then generic, newest first.
        let mut candidates: Vec<(u8, usize)> = self
            .recoveries
            .iter()
            .enumerate()
            .filter(|(idx, rec)| {
                !self.tried_recoveries.contains(idx) && rec.failed_contract == failed_contract
            })
            .map(|(idx, rec)| {
                let rank = if !rec.place.is_empty() && contains_word(&said, &rec.place) {
                    2
                } else if rec.place.is_empty() {
                    1
                } else {
                    // Different place recovery is still valid for generic pick/place approach.
                    0
                };
                (rank, idx)
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        for (_, idx) in candidates {
            self.tried_recoveries.insert(idx);
            let rec = self.recoveries[idx].clone();
            let Ok(kept_reply) = serde_json::from_str::<Value>(&rec.segment.reply) else {
                continue;
            };
            let spans = align(&rec.command, &self.command).unwrap_or_default();
            let ep = Episode {
                command: rec.command.clone(),
                segments: vec![rec.segment.clone()],
                when: rec.when,
                subtasks: Vec::new(),
            };
            let source = Source {
                episode: &ep,
                segment: 0,
                reply: kept_reply,
                spans,
                whole: false,
                ops: HashMap::new(),
                extra_places: Vec::new(),
            };
            if let Ok((mut reply, bound)) = self.instantiate(&source, state).await {
                let text = format!("Recover failed {failed_contract} using curated approach");
                reply["content"] = json!(text);
                reply["rtdl_description"] = json!(text);
                reply["rtdl"]["description"] = json!(text);
                log(json!({
                    "what": "serve_recovery", "tree": self.run.len(),
                    "recovery": idx, "failed_contract": failed_contract,
                    "place": rec.place, "bound": bound,
                    "steps": rec.segment.contracts.len(),
                }));
                self.serving = true;
                self.serving_program = None;
                self.served_whole = false;
                return Some(reply);
            }
        }
        None
    }

    /// A tree went out from `reply`, under the state view `state`.
    pub(crate) fn dispatched(&mut self, plan: &Plan, reply: &str, state: &Value) {
        let mut labels = labels_listed(&state["objects"]);
        for output in self.outputs.values() {
            labels.extend(labels_listed(
                &serde_json::from_str(output).unwrap_or_default(),
            ));
        }
        let dos: Vec<(u32, &crate::pb::pilot::RtdlNode)> = plan
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.node_kind == RTDL_DO)
            .map(|(index, node)| (index as u32, node))
            .collect();
        let reused = std::mem::take(&mut self.serving);
        if let Some((p, place)) = self.serving_program.take().filter(|_| reused) {
            self.served_programs.push((self.run.len(), p, place));
        }
        if let Some((shape, place)) = self.serving_subtask_shape.take().filter(|_| reused) {
            self.served_subtask_shapes
                .push((self.run.len(), shape, place));
        }
        self.run.push(Segment {
            reply: reply.to_string(),
            op_ids: dos.iter().map(|(_, n)| n.op_id.clone()).collect(),
            contracts: dos
                .iter()
                .map(|(_, n)| {
                    n.call
                        .as_ref()
                        .map(|c| c.contract_id.clone())
                        .unwrap_or_default()
                })
                .collect(),
            signature: Vec::new(),
            heard: Vec::new(),
            found: Vec::new(),
            labels,
            places: places_listed(&state["places"]),
            robot: robot_at(state),
            reused,
            plan: Some((plan.plan_id.clone(), dos.iter().map(|(i, _)| *i).collect())),
        });
    }

    /// The tree `plan_id` ended with `results`.
    pub(crate) fn ended(&mut self, plan_id: &str, results: &[RtdlNodeState]) {
        let Some(at) = self.run.iter().position(|s| {
            s.signature.is_empty() && s.plan.as_ref().is_some_and(|(p, _)| p == plan_id)
        }) else {
            return;
        };
        let segment = &mut self.run[at];
        let indices = segment
            .plan
            .as_ref()
            .map(|(_, indices)| indices.clone())
            .unwrap_or_default();
        segment.signature = signature(&indices, &segment.contracts, results);
        for (index, op_id) in indices.iter().zip(&segment.op_ids) {
            let result = results.iter().find(|r| r.node_index == *index);
            if let Some(result) = result
                && result.state == RtdlNodeStateEnum::Succeeded as u32
                && let Some(leaf) = &result.leaf_result
            {
                segment.heard.extend(values_of(&leaf.output, "name"));
                segment.found.extend(values_of(&leaf.output, "label"));
                self.outputs.insert(op_id.clone(), leaf.output.clone());
            }
        }
        for values in [&mut segment.heard, &mut segment.found] {
            values.sort();
            values.dedup();
        }
        let failed_reused = segment.reused && segment.signature.iter().any(|step| step == "failed");
        log(json!({
            "what": "ended", "tree": at, "plan_id": plan_id, "reused": segment.reused,
            "signature": segment.signature,
        }));
        if self.curate && failed_reused {
            let clauses = clauses::split(&self.command);
            let places: HashMap<String, Point> =
                self.run.iter().flat_map(|s| s.places.clone()).collect();
            let owned = clauses::owners(&clauses, &self.run, &places, self.began_at);
            for o in owned.into_iter().filter(|o| o.segment == at) {
                self.served_clauses.insert(o.clause);
            }
        }
    }

    /// The turn ended: keep this run if every tree ended and the one task they
    /// were all filed under is done. When `curate_memory` is enabled and `vlm`
    /// is provided, spawns asynchronous slow-model curation off the critical path.
    pub(crate) fn finish(mut self, tasks: &TaskTable, vlm: Option<crate::vlm::VlmClient>) {
        if let Some(handle) = self.prefetch.take() {
            handle.abort();
        }
        if let Some(handle) = self.subtask_prefetch.take() {
            handle.abort();
        }
        let owner_of = |s: &Segment| {
            let (plan_id, _) = s.plan.as_ref()?;
            tasks.task_of_tree(plan_id)
        };
        let owner = self.run.first().and_then(owner_of);
        // A message mid-turn may have changed what the task is.
        let steered = tasks.messages.len() != self.messages;
        let done = owner
            .is_some_and(|id| tasks.tasks.iter().any(|t| t.id == id && t.status == DONE))
            && self.run.iter().all(|s| owner_of(s) == owner)
            && !steered;
        let complete = self.run.iter().all(|s| !s.signature.is_empty());
        let (trees, reused) = (self.run.len(), self.run.iter().filter(|s| s.reused).count());
        let when = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |since| since.as_secs_f64());
        // Served programs whose steps failed, whether or not the run is kept.
        let mut failed: Vec<Failed> = self
            .served_programs
            .iter()
            .filter(|(t, ..)| self.run[*t].signature.iter().any(|step| step == "failed"))
            .map(|(_, p, place)| Failed {
                shape: self.programs[*p].shape.clone(),
                place: place.clone(),
                when,
            })
            .collect();
        failed.extend(
            self.served_subtask_shapes
                .iter()
                .filter(|(t, ..)| self.run[*t].signature.iter().any(|step| step == "failed"))
                .map(|(_, shape, place)| Failed {
                    shape: shape.clone(),
                    place: place.clone(),
                    when,
                }),
        );
        let shapes: Vec<&str> = failed.iter().map(|f| f.shape.as_str()).collect();
        let shapes = json!(shapes);
        let store_path = path(self.mode);

        let new_risks = if self.d3_risk {
            self.collect_step_risks()
        } else {
            Vec::new()
        };
        if self.curate {
            if (!failed.is_empty() || !new_risks.is_empty())
                && let Err(why) =
                    keep_with_risks(&store_path, None, failed, Vec::new(), Vec::new(), new_risks)
            {
                warn!("[pilot/segue] task memory failures/risks not saved: {why}");
            }
            let all_reused = trees > 0 && reused == trees;
            let will_curate = done && complete && !all_reused && trees > 0;
            log(json!({
                "what": "finish", "done": done, "complete": complete, "kept": false,
                "curate_spawned": will_curate, "skipped_all_reused": all_reused,
                "trees": trees, "reused": reused, "stopped": self.stopped, "failed": shapes,
            }));
            if will_curate {
                let episode = Episode {
                    command: self.command,
                    segments: self.run,
                    when,
                    subtasks: Vec::new(),
                };
                if let Some(vlm) = vlm {
                    tokio::spawn(async move {
                        let curated = curation::curate_episode(vlm, episode).await;
                        let saved = keep_with_extras(
                            &store_path,
                            curated.episode,
                            Vec::new(),
                            curated.lessons,
                            curated.recoveries,
                        );
                        if let Err(why) = saved {
                            warn!("[pilot/segue] curated task memory not saved: {why}");
                        }
                    });
                } else {
                    let curated = curation::prune_deterministic(&episode);
                    if let Err(why) = keep_with_extras(
                        &store_path,
                        curated.episode,
                        Vec::new(),
                        curated.lessons,
                        curated.recoveries,
                    ) {
                        warn!("[pilot/segue] pruned task memory not saved: {why}");
                    }
                }
            }
            return;
        }

        let episode = (done && complete).then_some(Episode {
            command: self.command,
            segments: self.run,
            when,
            subtasks: Vec::new(),
        });
        let kept = keep(&store_path, episode, failed).unwrap_or_else(|why| {
            warn!("[pilot/segue] task memory not saved: {why}");
            false
        });
        log(json!({
            "what": "finish", "done": done, "complete": complete, "kept": kept, "trees": trees,
            "reused": reused, "stopped": self.stopped, "failed": shapes,
        }));
    }
}

/// Each kept run's steps for its clauses (and its return). Clauses whose steps
/// share a top-level step make one block, with every clause between them; each
/// run of clauses within a block has a program: their steps, tree by tree, cut
/// out of the trees the planner wrote ([`clauses::slice`]), but for the trees
/// in which one of them failed or a look found nothing that the next tree
/// repeats (the planner tried again), every step
/// ended well (a find may have found nothing), each clause ended by a step of
/// its own ([`Clause::ended_by`]), naming no step outside them but by an op_id
/// of an earlier tree (bound to this run's step of that role when served).
fn programs(episodes: &[Episode]) -> Vec<Program> {
    let mut out = Vec::new();
    for (e, episode) in episodes.iter().enumerate() {
        let clauses = clauses::split(&episode.command);
        let places: HashMap<String, Point> = episode
            .segments
            .iter()
            .flat_map(|s| s.places.clone())
            .collect();
        let start = episode.segments[0]
            .robot
            .or_else(|| places.get("instruction point").copied());
        let owned = clauses::owners(&clauses, &episode.segments, &places, start);
        let mut block: Vec<usize> = (0..=clauses.len()).collect();
        for o in &owned {
            let mine = owned
                .iter()
                .filter(|x| x.segment == o.segment && x.child == o.child);
            let (lo, hi) = mine.fold((o.clause, o.clause), |(lo, hi), x| {
                (lo.min(x.clause), hi.max(x.clause))
            });
            let first = block[lo];
            for b in &mut block[lo..=hi] {
                *b = (*b).min(first);
            }
        }
        for first in 0..=clauses.len() {
            if block[first] != first {
                continue;
            }
            let last = (first..=clauses.len())
                .take_while(|&k| block[k] == first)
                .last()
                .unwrap_or(first);
            for lo in first..=last {
                for hi in lo..=last {
                    if let Some(program) = program(e, episode, &clauses, &owned, lo, hi) {
                        out.push(program);
                    }
                }
            }
        }
    }
    out
}

/// Kept run `episode`'s program for its clauses `lo..=hi`, if they have one.
fn program(
    e: usize,
    episode: &Episode,
    clauses: &[Clause],
    owned: &[clauses::Owned],
    lo: usize,
    hi: usize,
) -> Option<Program> {
    let mut parts: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut covers: Vec<(usize, usize)> = Vec::new();
    for o in owned.iter().filter(|o| (lo..=hi).contains(&o.clause)) {
        match (parts.last_mut(), covers.last_mut()) {
            (Some((s, steps)), Some((first, last))) if *s == o.segment => {
                steps.push(o.index);
                (*first, *last) = ((*first).min(o.clause), (*last).max(o.clause));
            }
            _ => {
                parts.push((o.segment, vec![o.index]));
                covers.push((o.clause, o.clause));
            }
        }
    }
    let ended_well = |(s, steps): &(usize, Vec<usize>)| {
        let signature = &episode.segments[*s].signature;
        steps
            .iter()
            .all(|&i| matches!(signature.get(i).map(String::as_str), Some("ok" | "empty")))
    };
    // Without the trees in which one of the steps failed (the planner tried
    // again), keeping what went well before them (a find the retry used).
    let (parts, covers): (Vec<_>, Vec<_>) = parts
        .into_iter()
        .zip(covers)
        .filter(|(part, _)| ended_well(part))
        .unzip();
    // Nor a look that found nothing where the next part looks again the same way.
    let kinds = |(s, steps): &(usize, Vec<usize>)| -> Vec<String> {
        steps
            .iter()
            .map(|&i| clauses::kind_of(&episode.segments[*s], i))
            .collect()
    };
    let repeated: Vec<bool> = (0..parts.len())
        .map(|k| {
            let (s, steps) = &parts[k];
            let empty = steps.iter().any(|&i| {
                episode.segments[*s]
                    .signature
                    .get(i)
                    .is_some_and(|e| e == "empty")
            });
            empty
                && parts
                    .get(k + 1)
                    .is_some_and(|next| kinds(next) == kinds(&parts[k]))
        })
        .collect();
    let (parts, covers): (Vec<_>, Vec<_>) = parts
        .into_iter()
        .zip(covers)
        .zip(repeated)
        .filter(|(_, repeated)| !repeated)
        .map(|(kept, _)| kept)
        .unzip();
    // Each clause's work was done by its own steps (not, say, a find that found
    // nothing before the planner took an object it knew of).
    let kept_steps = |o: &&clauses::Owned| {
        parts
            .iter()
            .any(|(s, steps)| *s == o.segment && steps.contains(&o.index))
    };
    let ended = |k: usize| {
        owned
            .iter()
            .filter(kept_steps)
            .any(|o| o.clause == k && clauses[k].ended_by(&o.step))
    };
    if !(lo..=hi).filter(|&k| k < clauses.len()).all(ended) {
        return None;
    }
    if parts.is_empty()
        || !parts
            .iter()
            .all(|(s, steps)| serves_alone(&episode.segments[*s], steps))
    {
        return None;
    }
    let actions: Vec<String> = (lo..=hi)
        .map(|k| {
            clauses
                .get(k)
                .map_or("back".into(), |c| format!("{:?}", c.action))
        })
        .collect();
    let kinds: Vec<String> = parts
        .iter()
        .flat_map(|(s, steps)| {
            steps
                .iter()
                .map(|&i| clauses::kind_of(&episode.segments[*s], i))
        })
        .collect();
    let places: HashMap<String, Point> = episode
        .segments
        .iter()
        .flat_map(|s| s.places.clone())
        .collect();
    Some(Program {
        episode: e,
        clause: lo,
        last: hi,
        place: place_of(clauses, lo..=hi, &places),
        shape: format!("{}: {}", actions.join(" "), kinds.join(" ")),
        parts,
        covers,
    })
}

/// How programs fared, by shape, anywhere and (keyed by [`at_place`]) at the
/// places their clauses named: the kept runs that made each, and the served
/// ones that failed.
fn records(
    programs: &[Program],
    subtask_programs: &[SubtaskProgram],
    failed: &[Failed],
) -> HashMap<String, Record> {
    let mut out: HashMap<String, Record> = HashMap::new();
    for program in programs {
        out.entry(program.shape.clone()).or_default().kept += 1;
        if !program.place.is_empty() {
            let here = at_place(&program.shape, &program.place);
            out.entry(here).or_default().kept += 1;
        }
    }
    for sp in subtask_programs {
        out.entry(sp.shape.clone()).or_default().kept += 1;
        if !sp.place.is_empty() {
            let here = at_place(&sp.shape, &sp.place);
            out.entry(here).or_default().kept += 1;
        }
    }
    for f in failed {
        out.entry(f.shape.clone()).or_default().failed += 1;
        if !f.place.is_empty() {
            out.entry(at_place(&f.shape, &f.place)).or_default().failed += 1;
        }
    }
    out
}

/// How steps `steps` (numbered as in the tree) of tree `segment` ended.
fn part_signature(segment: &Segment, steps: &[usize]) -> Vec<String> {
    steps
        .iter()
        .filter_map(|&i| segment.signature.get(i).cloned())
        .collect()
}

/// Whether steps `steps` of kept tree `segment`, cut out of it, make a tree
/// ([`clauses::slice`]) that names no step outside it but by op_id (an
/// earlier tree's step).
fn serves_alone(segment: &Segment, steps: &[usize]) -> bool {
    let Ok(reply) = serde_json::from_str::<Value>(&segment.reply) else {
        return false;
    };
    let Some(tree) = clauses::slice(&reply["rtdl"], steps) else {
        return false;
    };
    let binds: HashSet<&str> = crate::speculation::do_nodes(&tree)
        .iter()
        .filter_map(|n| n["bind"].as_str())
        .collect();
    nodes(&tree).into_iter().all(|v| {
        let Some(fields) = v.as_object() else {
            return true;
        };
        let name = fields.get("var").and_then(Value::as_str);
        !crate::expression::is_reference(fields)
            || name.is_some_and(|n| binds.contains(n) || crate::rtdl_stream::is_op_id(n))
    })
}

/// `spans` with, for each place they rename, the room it stands in (`rooms_of`
/// in the state view) renamed to the room the new place stands in: a kept
/// planner searched the room a table stands in. Not where the command names
/// the old room, nor where another place the kept or this command names, and
/// spans keep, stands in it, nor where two renamed places' rooms disagree.
/// Also the rooms put in this way, which a served tree may name though the
/// command does not.
fn with_rooms(
    spans: &[(String, String)],
    state: &Value,
    kept: &str,
    command: &str,
) -> (Vec<(String, String)>, Vec<String>) {
    let mut out = spans.to_vec();
    let Some(room_of) = state["rooms_of"].as_object() else {
        return (out, Vec::new());
    };
    let (kept, command) = (clauses::command_line(kept), clauses::command_line(command));
    let named = |place: &str| contains_word(kept, place) || contains_word(command, place);
    let mut moved: Vec<(String, String)> = Vec::new();
    for (place, room) in room_of {
        let renamed = replace_spans(place, spans).to_lowercase();
        let (Some(room), Some(new)) =
            (room.as_str(), room_of.get(&renamed).and_then(Value::as_str))
        else {
            continue;
        };
        if renamed != *place && new != room {
            moved.push((room.to_string(), new.to_string()));
        }
    }
    let mut rooms = Vec::new();
    for (room, new) in &moved {
        let clash = moved.iter().any(|(r, n)| r == room && n != new);
        let stays = room_of.iter().any(|(place, r)| {
            r.as_str() == Some(room) && replace_spans(place, spans) == *place && named(place)
        });
        let taken = out.iter().any(|(old, _)| old.eq_ignore_ascii_case(room));
        if !clash && !stays && !taken && !contains_word(command, room) {
            out.push((room.clone(), new.clone()));
            rooms.push(new.clone());
        }
    }
    (out, rooms)
}

/// Why a tree of kept steps for one clause cannot serve: it names an entity
/// of the kept command that the spans do not rename and this command does not
/// name (what "it" was, a room the kept command went to).
fn own_names(
    episode: &Episode,
    tree: &Value,
    spans: &[(String, String)],
    command: &str,
    extra_places: &[String],
) -> Result<(), String> {
    let mut text = Vec::new();
    world_text(tree, &mut text);
    let text = text.join(" ");
    let clause_names: Vec<String> = clauses::split(&episode.command)
        .into_iter()
        .flat_map(|c| c.names().to_vec())
        .collect();
    let ep_cmd = clauses::command_line(&episode.command);
    let sub_names: Vec<String> = subtasks::subtask_names(episode)
        .into_iter()
        .filter(|name| contains_word(ep_cmd, name))
        .collect();
    for name in clause_names.iter().chain(&sub_names) {
        let kept = replace_spans(name, spans) == *name;
        let allowed = contains_word(command, name)
            || extra_places.iter().any(|p| p.eq_ignore_ascii_case(name));
        if kept && contains_word(&text, name) && !allowed {
            return Err(format!("names the {name} of the kept command"));
        }
    }
    Ok(())
}

/// The string values of `value` its steps act on: [`put_in`]'s, without the
/// planner's descriptions of them.
/// Adapt a sliced subtask RTDL tree when generalizing across task families
/// (e.g. turning a prior object `find` tree into a live QA `inspect` tree with
/// empty label + `camera_snapshot`, or into a `meet` tree searching for `"person"`).
fn adapt_subtask_tree_for_goal(tree: &mut Value, goal: &subtasks::GoalCandidate) {
    fn collect_refs_excluding_find(node: &Value, refs: &mut HashSet<String>) {
        if let Some(obj) = node.as_object() {
            if crate::expression::is_reference(obj) {
                if let Some(v) = obj.get("var").and_then(Value::as_str) {
                    refs.insert(v.to_string());
                }
                return;
            }
            let cap = obj.get("cap").and_then(Value::as_str).unwrap_or("");
            if cap.ends_with("find") {
                return;
            }
            for v in obj.values() {
                collect_refs_excluding_find(v, refs);
            }
        } else if let Some(arr) = node.as_array() {
            for v in arr {
                collect_refs_excluding_find(v, refs);
            }
        }
    }

    fn strip_unreferenced_find(node: &mut Value, refs: &HashSet<String>, has_snapshot: &mut bool) {
        if let Some(obj) = node.as_object_mut() {
            let cap = obj.get("cap").and_then(Value::as_str).unwrap_or("");
            if cap.ends_with("snapshot") {
                *has_snapshot = true;
            }
            if let Some(children) = obj.get_mut("children").and_then(Value::as_array_mut) {
                children.retain(|ch| {
                    let c_cap = ch.get("cap").and_then(Value::as_str).unwrap_or("");
                    if !c_cap.ends_with("find") {
                        return true;
                    }
                    ch.get("bind")
                        .and_then(Value::as_str)
                        .is_some_and(|b| refs.contains(b))
                });
                for ch in children {
                    strip_unreferenced_find(ch, refs, has_snapshot);
                }
            }
            for key in ["then", "else", "body", "try", "fallback"] {
                if let Some(sub) = obj.get_mut(key) {
                    strip_unreferenced_find(sub, refs, has_snapshot);
                }
            }
        }
    }

    fn visit_find(node: &mut Value, new_label: &str, new_desc: &str) {
        if let Some(obj) = node.as_object_mut() {
            let cap = obj.get("cap").and_then(Value::as_str).unwrap_or("");
            if cap.ends_with("find")
                && let Some(args) = obj.get_mut("args").and_then(Value::as_object_mut)
            {
                args.insert("label".into(), json!(new_label));
                obj.insert("description".into(), json!(new_desc));
            }
            if let Some(children) = obj.get_mut("children").and_then(Value::as_array_mut) {
                for ch in children {
                    visit_find(ch, new_label, new_desc);
                }
            }
            for key in ["then", "else", "body", "try", "fallback"] {
                if let Some(sub) = obj.get_mut(key) {
                    visit_find(sub, new_label, new_desc);
                }
            }
        }
    }

    match goal.family {
        subtasks::IntentFamily::Inspect => {
            // Pure visual inspection (`navigate -> camera_snapshot`): do NOT run
            // open-vocabulary `scene_find(label="")`, which can inject transient
            // YOLOE false-positive labels/sizes that mislead QA comparisons.
            let place = goal.place.as_deref().unwrap_or("target");
            let mut refs = HashSet::new();
            collect_refs_excluding_find(tree, &mut refs);
            let mut has_snapshot = false;
            strip_unreferenced_find(tree, &refs, &mut has_snapshot);
            if !has_snapshot
                && let Some(children) = tree.get_mut("children").and_then(Value::as_array_mut)
            {
                children.push(json!({
                    "op": "do",
                    "op_id": 0,
                    "description": format!("Capture close-up image at {place} for visual inspection"),
                    "cap": "tiago_camera.camera_snapshot",
                    "args": {}
                }));
            }
        }
        subtasks::IntentFamily::Meet if !goal.description.contains("verify whether") => {
            let place = goal.place.as_deref().unwrap_or("room");
            visit_find(tree, "person", &format!("Locate person in {place}"));
        }
        _ => {}
    }
}

/// Strip a redundant leading static-coordinate `navigate` node from a mid-task
/// subtask sequence when the robot is already standing within `1.25 m` of that
/// anchor pose (e.g. `AfterFind` replaying a stored table approach after Tree 0
/// already arrived there). Never strips dynamic `{"var": ...}` goals produced
/// by `scene_goal_near` or nodes whose `bind` variable is referenced downstream.
const REDUNDANT_NAV_M: f64 = 1.25;

fn strip_redundant_leading_nav(tree: &mut Value, state: &Value) -> bool {
    let Some(robot) = robot_at(state) else {
        return false;
    };
    if tree.get("op").and_then(Value::as_str) != Some("sequence") {
        return false;
    }
    let Some(children) = tree.get_mut("children").and_then(Value::as_array_mut) else {
        return false;
    };
    if children.len() < 2 {
        return false;
    }
    let first = &children[0];
    if first.get("op").and_then(Value::as_str) != Some("do") {
        return false;
    }
    let cap = first.get("cap").and_then(Value::as_str).unwrap_or("");
    if !cap.ends_with("navigate") {
        return false;
    }
    let goal = &first["args"]["goal"];
    if goal.get("var").is_some() {
        return false;
    }
    let Some(goal_pt) = position(goal) else {
        return false;
    };
    if distance(robot, goal_pt) > REDUNDANT_NAV_M {
        return false;
    }
    if let Some(bind_name) = first.get("bind").and_then(Value::as_str) {
        let mut refs = HashSet::new();
        for ch in &children[1..] {
            for v in nodes(ch) {
                if let Some(obj) = v.as_object()
                    && crate::expression::is_reference(obj)
                    && let Some(name) = obj.get("var").and_then(Value::as_str)
                {
                    refs.insert(name.to_string());
                }
            }
        }
        if refs.contains(bind_name) {
            return false;
        }
    }
    children.remove(0);
    true
}

/// For `Inspect` subtasks, bind the navigation step directly to the exact
/// registered goal pose of `place` in `state["places"]` (e.g. facing the
/// dishwasher/cabinet/coffee-table tabletop), rather than stopping at the parent
/// room's center when reusing a room-level prior.
fn bind_inspect_nav_goal(tree: &mut Value, place: &str, state: &Value) {
    let Some(exact_goal) = state["places"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|p| {
            p["name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case(place))
                && p["goal"].is_object()
        })
        .map(|p| p["goal"].clone())
    else {
        return;
    };

    fn replace_nav(node: &mut Value, place: &str, goal: &Value, replaced: &mut bool) {
        if let Some(obj) = node.as_object_mut() {
            let cap = obj.get("cap").and_then(Value::as_str).unwrap_or("");
            if cap.ends_with("navigate")
                && let Some(args) = obj.get_mut("args").and_then(Value::as_object_mut)
            {
                args.insert("goal".into(), goal.clone());
                obj.insert(
                    "description".into(),
                    json!(format!("Navigate to the registered {place} viewpoint")),
                );
                *replaced = true;
            }
            if let Some(children) = obj.get_mut("children").and_then(Value::as_array_mut) {
                for ch in children.iter_mut() {
                    replace_nav(ch, place, goal, replaced);
                }
                if *replaced {
                    children.retain(|ch| {
                        let c_cap = ch.get("cap").and_then(Value::as_str).unwrap_or("");
                        !c_cap.ends_with("goal_region")
                    });
                }
            }
            for key in ["then", "else", "body", "try", "fallback"] {
                if let Some(sub) = obj.get_mut(key) {
                    replace_nav(sub, place, goal, replaced);
                }
            }
        }
    }

    let mut replaced = false;
    replace_nav(tree, place, &exact_goal, &mut replaced);
}

fn world_text<'a>(value: &'a Value, out: &mut Vec<&'a str>) {
    match value {
        Value::String(text) if !text.starts_with("scene.") => out.push(text),
        Value::Object(fields) if !crate::expression::is_reference(fields) => {
            for (key, value) in fields {
                if !STRUCTURE.contains(&key.as_str()) && key != "description" {
                    world_text(value, out);
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|v| world_text(v, out)),
        _ => {}
    }
}

fn path(mode: Mode) -> PathBuf {
    crate::transcript::sessions_root().join(format!("task_memory-{}.json", mode.label()))
}

/// The store at `path`; empty if there is none.
fn load(path: &Path) -> Result<Store, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Store::default()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Add `episode`, if any, to the store at `path`, at most [`KEEP`] runs per
/// command and [`MAX_RUNS`] in all, and the programs that `failed`, at most
/// [`MAX_RUNS`], the oldest dropped; whether the run was added. A read-only
/// store (a memory frozen for comparison) is left as it is, and so is one that
/// cannot be read, rather than replaced by this run alone.
fn keep(path: &Path, episode: Option<Episode>, failed: Vec<Failed>) -> Result<bool, String> {
    keep_with_extras(path, episode, failed, Vec::new(), Vec::new())
}

fn keep_with_extras(
    path: &Path,
    episode: Option<Episode>,
    failed: Vec<Failed>,
    lessons: Vec<Lesson>,
    recoveries: Vec<Recovery>,
) -> Result<bool, String> {
    keep_with_risks(path, episode, failed, lessons, recoveries, Vec::new())
}

fn keep_with_risks(
    path: &Path,
    episode: Option<Episode>,
    failed: Vec<Failed>,
    lessons: Vec<Lesson>,
    recoveries: Vec<Recovery>,
    step_risks: Vec<RiskStat>,
) -> Result<bool, String> {
    if episode.is_none()
        && failed.is_empty()
        && lessons.is_empty()
        && recoveries.is_empty()
        && step_risks.is_empty()
    {
        return Ok(false);
    }
    let _saving = SAVING.lock().unwrap_or_else(PoisonError::into_inner);
    if std::fs::metadata(path).is_ok_and(|m| m.permissions().readonly()) {
        return Ok(false);
    }
    let mut store = load(path)?;
    let added = episode.is_some();
    if let Some(episode) = episode {
        let same = |e: &Episode| e.command == episode.command;
        while store.episodes.iter().filter(|e| same(e)).count() >= KEEP {
            if let Some(oldest) = store.episodes.iter().position(same) {
                store.episodes.remove(oldest);
            }
        }
        store.episodes.push(episode);
    }
    store.failed.extend(failed);
    curation::merge_lessons(&mut store.lessons, lessons);
    curation::merge_recoveries(&mut store.recoveries, recoveries);
    merge_step_risks(&mut store.step_risks, step_risks);
    let over = store.episodes.len().saturating_sub(MAX_RUNS);
    store.episodes.drain(..over);
    let over = store.failed.len().saturating_sub(MAX_RUNS);
    store.failed.drain(..over);
    let text = serde_json::to_string(&store).map_err(|e| e.to_string())?;
    let partial = path.with_extension("json.partial");
    std::fs::write(&partial, text)
        .and_then(|()| std::fs::rename(&partial, path))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(added)
}

fn is_category_word(norm_word: &str) -> bool {
    CATEGORY_WORDS.contains(&norm_word)
}

fn objects_in_named_rooms<'a>(command: &str, objects: &'a Value) -> Vec<&'a Value> {
    let Some(map) = objects.as_object() else {
        return Vec::new();
    };
    let named: Vec<(&String, &Value)> = map
        .iter()
        .filter(|(room, _)| *room != "elsewhere" && contains_word(command, room))
        .collect();
    let iter = if named.is_empty() {
        map.iter().collect::<Vec<_>>()
    } else {
        named
    };
    iter.into_iter()
        .flat_map(|(_, arr)| arr.as_array().into_iter().flatten())
        .filter(|obj| obj["label"].as_str() != Some("person"))
        .collect()
}

fn objects_in_target_rooms<'a>(command: &str, state: &'a Value) -> Vec<&'a Value> {
    let Some(map) = state["objects"].as_object() else {
        return Vec::new();
    };
    let mut target_rooms: HashSet<String> = map
        .keys()
        .filter(|room| room.as_str() != "elsewhere" && contains_word(command, room))
        .cloned()
        .collect();
    if let Some(rooms_of) = state["rooms_of"].as_object() {
        for (place, room) in rooms_of {
            if contains_word(command, place)
                && let Some(r) = room.as_str()
            {
                target_rooms.insert(r.to_string());
            }
        }
    }
    let iter: Vec<(&String, &Value)> = if target_rooms.is_empty() {
        map.iter().collect()
    } else {
        map.iter()
            .filter(|(room, _)| target_rooms.contains(room.as_str()))
            .collect()
    };
    iter.into_iter()
        .flat_map(|(_, arr)| arr.as_array().into_iter().flatten())
        .filter(|obj| obj["label"].as_str() != Some("person"))
        .collect()
}

fn short_contract(contract: &str) -> &str {
    contract.rsplit('/').next().unwrap_or(contract)
}

fn places_mentioned(command: &str, state: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_uniq = |s: &str| {
        let n = norm_label(s);
        if !n.is_empty() && !out.contains(&n) {
            out.push(n);
        }
    };
    if let Some(map) = state["objects"].as_object() {
        for room in map.keys() {
            if room != "elsewhere" && contains_word(command, room) {
                push_uniq(room);
            }
        }
    }
    if let Some(rooms_of) = state["rooms_of"].as_object() {
        for (place, room) in rooms_of {
            if contains_word(command, place) {
                push_uniq(place);
                if let Some(r) = room.as_str() {
                    push_uniq(r);
                }
            }
        }
    }
    if let Some(places) = state["places"].as_object() {
        for place in places.keys() {
            if contains_word(command, place) {
                push_uniq(place);
            }
        }
    }
    out
}

fn infer_step_places(
    short: &str,
    args: &Value,
    places_map: &HashMap<String, Point>,
    cmd_places: &[String],
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_uniq = |s: &str| {
        let n = norm_label(s);
        if !n.is_empty() && n != "instruction point" && !out.contains(&n) {
            out.push(n);
        }
    };
    match short {
        "place" => {
            if let Some(target) = args["target"].as_str()
                && !target.trim().is_empty()
            {
                push_uniq(target);
                return out;
            }
            for cp in cmd_places {
                push_uniq(cp);
            }
        }
        "navigate" => {
            // Only attribute `navigate` to a place when its literal goal resolves
            // near a known non-home map place; never smear `cmd_places` across
            // dynamic variable-goal (`goal_near`) or return-home navigations.
            if let Some(pos) = args["goal"]["pose"]["position"].as_object()
                && let (Some(x), Some(y)) = (
                    pos.get("x").and_then(Value::as_f64),
                    pos.get("y").and_then(Value::as_f64),
                )
            {
                let mut nearest: Option<(&str, f64)> = None;
                for (name, &(px, py)) in places_map {
                    if name.starts_with("scene.") {
                        continue;
                    }
                    let d = (x - px).hypot(y - py);
                    if d <= 1.2 && nearest.is_none_or(|(_, best)| d < best) {
                        nearest = Some((name.as_str(), d));
                    }
                }
                if let Some((name, _)) = nearest {
                    push_uniq(name);
                }
            }
        }
        "pick" | "goal_near" => {
            if short == "pick"
                && let Some(obj) = args["object"].as_str()
                && !obj.starts_with("scene.object.")
            {
                push_uniq(obj);
            }
            for cp in cmd_places {
                push_uniq(cp);
            }
        }
        _ => {}
    }
    out
}

fn merge_step_risks(existing: &mut Vec<RiskStat>, incoming: Vec<RiskStat>) {
    for inc in incoming {
        let np = norm_label(&inc.place);
        if np.is_empty() || inc.total == 0 {
            continue;
        }
        if let Some(slot) = existing
            .iter_mut()
            .find(|r| r.contract == inc.contract && norm_label(&r.place) == np)
        {
            slot.failures = slot.failures.saturating_add(inc.failures);
            slot.total = slot.total.saturating_add(inc.total);
        } else {
            existing.push(RiskStat {
                contract: inc.contract,
                place: np,
                failures: inc.failures,
                total: inc.total,
            });
        }
    }
    const MAX_RISK_ENTRIES: usize = 200;
    if existing.len() > MAX_RISK_ENTRIES {
        let over = existing.len() - MAX_RISK_ENTRIES;
        existing.drain(..over);
    }
}

fn object_in_named_rooms(id: &str, command: &str, objects: &Value) -> bool {
    let Some(map) = objects.as_object() else {
        return false;
    };
    let named: Vec<(&String, &Value)> = map
        .iter()
        .filter(|(room, _)| *room != "elsewhere" && contains_word(command, room))
        .collect();
    if named.is_empty() {
        return true;
    }
    named.into_iter().any(|(_, arr)| {
        arr.as_array()
            .into_iter()
            .flatten()
            .any(|obj| obj["id"].as_str() == Some(id))
    })
}

fn collect_label_args(value: &Value, out: &mut Vec<String>) {
    let Some(map) = value.as_object() else {
        if let Some(arr) = value.as_array() {
            for v in arr {
                collect_label_args(v, out);
            }
        }
        return;
    };
    if map.get("op").and_then(Value::as_str) == Some("do") {
        let cap = map.get("cap").and_then(Value::as_str).unwrap_or_default();
        let short = cap.rsplit('/').next().unwrap_or(cap);
        if short == "find"
            && let Some(lbl) = map
                .get("args")
                .and_then(|a| a.get("label"))
                .and_then(Value::as_str)
            && !lbl.is_empty()
            && !lbl.eq_ignore_ascii_case("person")
        {
            out.push(lbl.to_string());
        }
        if short == "pick"
            && let Some(obj) = map
                .get("args")
                .and_then(|a| a.get("object"))
                .and_then(Value::as_str)
            && !obj.is_empty()
            && !obj.starts_with("scene.object.")
        {
            out.push(obj.to_string());
        }
    }
    for v in map.values() {
        collect_label_args(v, out);
    }
}

fn rewrite_label_args(value: &mut Value, replacements: &HashMap<String, String>) {
    let Some(map) = value.as_object_mut() else {
        if let Some(arr) = value.as_array_mut() {
            for v in arr {
                rewrite_label_args(v, replacements);
            }
        }
        return;
    };
    if map.get("op").and_then(Value::as_str) == Some("do") {
        let cap = map
            .get("cap")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let short = cap.rsplit('/').next().unwrap_or(&cap);
        if short == "find"
            && let Some(args) = map.get_mut("args").and_then(Value::as_object_mut)
            && let Some(lbl) = args.get("label").and_then(Value::as_str).map(String::from)
            && let Some(rep) = replacements.get(&lbl)
        {
            args.insert("label".into(), json!(rep));
        }
        if short == "pick"
            && let Some(args) = map.get_mut("args").and_then(Value::as_object_mut)
            && let Some(obj) = args.get("object").and_then(Value::as_str).map(String::from)
            && let Some(rep) = replacements.get(&obj)
        {
            args.insert("object".into(), json!(rep));
        }
    }
    for v in map.values_mut() {
        rewrite_label_args(v, replacements);
    }
}

/// How each `do` step of a tree ended.
fn signature(indices: &[u32], contracts: &[String], results: &[RtdlNodeState]) -> Vec<String> {
    indices
        .iter()
        .zip(contracts)
        .map(|(index, contract)| {
            let Some(result) = results.iter().find(|r| r.node_index == *index) else {
                return "skipped".into();
            };
            match RtdlNodeStateEnum::try_from(result.state as i32) {
                Ok(RtdlNodeStateEnum::Succeeded) => {
                    let output = result.leaf_result.as_ref().map(|l| l.output.as_str());
                    let found: Value = output
                        .and_then(|o| serde_json::from_str(o).ok())
                        .unwrap_or_default();
                    let empty = found["objects"].as_array().is_some_and(Vec::is_empty);
                    if contract.ends_with("/find") && empty {
                        "empty".into()
                    } else {
                        "ok".into()
                    }
                }
                Ok(RtdlNodeStateEnum::Failed | RtdlNodeStateEnum::Timeout) => "failed".into(),
                Ok(RtdlNodeStateEnum::Canceled) => "canceled".into(),
                _ => "skipped".into(),
            }
        })
        .collect()
}

/// Every value in `value`, itself included.
fn nodes(value: &Value) -> Vec<&Value> {
    let mut out = Vec::new();
    let mut walk = vec![value];
    while let Some(v) = walk.pop() {
        out.push(v);
        match v {
            Value::Object(fields) => walk.extend(fields.values()),
            Value::Array(items) => walk.extend(items),
            _ => {}
        }
    }
    out
}

/// The values of the fields `key` in a step's output: names heard, labels found.
fn values_of(output: &str, key: &str) -> Vec<String> {
    let output: Value = serde_json::from_str(output).unwrap_or_default();
    nodes(&output)
        .into_iter()
        .filter_map(|v| v.get(key)?.as_str())
        .map(|value| value.trim().to_string())
        .filter(|value| value.len() >= 3)
        .collect()
}

/// What tree `k` of `episode`, `reply`, says that the kept run found out
/// before it ([`stale_said`]).
fn stale(episode: &Episode, k: usize, reply: &Value) -> Vec<String> {
    let earlier = episode.segments[..k]
        .iter()
        .flat_map(|s| s.heard.iter().chain(&s.found));
    stale_said(
        reply,
        &episode.segments[k].labels,
        earlier,
        &episode.command,
    )
}

/// Scene object ids with their labels, from a state view's objects by region
/// or a find's output.
fn labels_listed(value: &Value) -> HashMap<String, String> {
    nodes(value)
        .into_iter()
        .filter_map(Value::as_object)
        .filter_map(|fields| {
            let id = fields.get("id")?.as_str()?;
            let label = fields.get("label")?.as_str()?;
            id.starts_with("scene.object.")
                .then(|| (id.to_string(), label.to_string()))
        })
        .collect()
}

/// The state view's places and regions that have a goal, by lower-case name.
fn places_listed(places: &Value) -> HashMap<String, Point> {
    let listed = places.as_array().into_iter().flatten();
    listed
        .filter_map(|place| {
            let name = place["name"].as_str()?.to_lowercase();
            Some((name, position(&place["goal"])?))
        })
        .collect()
}

/// The places a kept tree may refer to.
struct Places<'a> {
    /// Goals by lower-case name: the kept run's state views' (a first round's
    /// may show none yet), which hold for every tree, and this round's.
    goals: HashMap<String, Point>,
    /// This round's state view places, each with its id, name and goal.
    listed: &'a Value,
    /// Whether the command changes a place, after which the kept planner may
    /// have worked out a goal or a region from the old one (the room a table
    /// stands in) that renaming cannot change: only what the command names may
    /// stay.
    changed: bool,
    /// Rooms the spans put in for renamed places' rooms ([`with_rooms`]), which
    /// may stay though the command does not name them.
    rooms: Vec<String>,
    /// The goals the kept run's trees drove to, for a place this round has no goal for yet.
    kept_goals: Vec<Value>,
    /// Each point of interest's room (`rooms_of` in the state view).
    room_of: HashMap<String, String>,
    /// Where this task began, whose place every task may go back to.
    start: Option<Point>,
}

impl<'a> Places<'a> {
    fn of(
        episode: &Episode,
        state: &'a Value,
        spans: &[(String, String)],
        rooms: Vec<String>,
    ) -> Self {
        let mut goals: HashMap<String, Point> = episode
            .segments
            .iter()
            .flat_map(|s| s.places.clone())
            .collect();
        goals.extend(places_listed(&state["places"]));
        let kept_goals = episode
            .segments
            .iter()
            .filter_map(|s| serde_json::from_str::<Value>(&s.reply).ok())
            .flat_map(|reply| literal_goals(&reply["rtdl"]))
            .collect();
        let room_of = state["rooms_of"].as_object().into_iter().flatten();
        let room_of = room_of
            .filter_map(|(place, room)| Some((place.clone(), room.as_str()?.to_string())))
            .collect();
        let mut places = Self {
            goals,
            listed: &state["places"],
            changed: false,
            rooms,
            kept_goals,
            room_of,
            start: None,
        };
        places.changed = spans.iter().any(|(old, _)| places.hold(old));
        places
    }

    /// Whether a served tree may name the place `name`: the command names it,
    /// it is the room of a place the command names or of a renamed one, or it
    /// is where the task began (every task ends going back there).
    fn named(&self, command: &str, name: &str) -> bool {
        let start = self.goals.get(&name.to_lowercase());
        if start.is_some_and(|g| self.start.is_some_and(|s| distance(*g, s) <= HOME_M)) {
            return true;
        }
        let in_named = self
            .room_of
            .iter()
            .any(|(place, room)| room.eq_ignore_ascii_case(name) && contains_word(command, place));
        contains_word(command, name)
            || in_named
            || self.rooms.iter().any(|r| r.eq_ignore_ascii_case(name))
    }

    /// The goal for the place `name`: this round's, else one a kept tree drove
    /// to at that place (on the same map), which a first round may need.
    fn goal_for(&self, name: &str) -> Option<&Value> {
        let listed = self
            .listed_with("name", Some(name))
            .map(|place| &place["goal"]);
        listed
            .into_iter()
            .find(|goal| position(goal).is_some())
            .or_else(|| {
                let at = *self.goals.get(&name.to_lowercase())?;
                let mut kept = self.kept_goals.iter();
                kept.find(|goal| position(goal).is_some_and(|g| distance(g, at) <= SAME_GOAL_M))
            })
    }

    /// Whether `word` is a place's name or a word of one.
    fn hold(&self, word: &str) -> bool {
        let listed = self
            .listed_with("name", None)
            .filter_map(|p| p["name"].as_str());
        let mut names = self.goals.keys().map(String::as_str).chain(listed);
        names.any(|name| contains_word(name, word))
    }

    /// This round's places whose field `key` is `value` (any, without one).
    fn listed_with<'b>(
        &self,
        key: &'b str,
        value: Option<&'b str>,
    ) -> impl Iterator<Item = &'a Value> + 'b
    where
        'a: 'b,
    {
        let listed = self.listed.as_array().into_iter().flatten();
        listed.filter(move |place| match value {
            Some(value) => place[key]
                .as_str()
                .is_some_and(|v| v.eq_ignore_ascii_case(value)),
            None => true,
        })
    }
}

/// Where tree `tree`'s navigation goals go now: one at a renamed place to the
/// new place's goal, one where the kept task began (`start`: then and now) to
/// where this one did; why not, for a goal at no place (worked out from where
/// a person or an object then was), or, where a place changed, at one the
/// command does not name.
fn goals(
    places: &Places,
    tree: &Value,
    spans: &[(String, String)],
    command: &str,
    start: (Option<Point>, Option<Point>),
    bound: &mut serde_json::Map<String, Value>,
) -> Result<Vec<(Point, Value)>, String> {
    let mut moves = Vec::new();
    for goal in literal_goals(tree) {
        let Some(at) = position(&goal) else {
            continue;
        };
        let near: Vec<&String> = places
            .goals
            .iter()
            .filter(|(_, p)| distance(**p, at) <= SAME_GOAL_M)
            .map(|(name, _)| name)
            .collect();
        let renamed = near.iter().find_map(|name| {
            let new = replace_spans(name, spans);
            (new != **name).then(|| ((*name).clone(), new))
        });
        if let Some((name, new)) = renamed {
            let to = places
                .goal_for(&new)
                .ok_or_else(|| format!("no goal for {new} in the state view"))?;
            bound.insert(name, json!(new));
            moves.push((at, to.clone()));
        } else if start.0.is_some_and(|kept| distance(kept, at) <= HOME_M) {
            if let (Some(kept), Some(now)) = start
                && distance(kept, now) > SAME_GOAL_M
            {
                let mut to = goal.clone();
                to["pose"]["position"]["x"] = json!(now.0);
                to["pose"]["position"]["y"] = json!(now.1);
                moves.push((at, to));
            }
        } else if near.is_empty() {
            return Err(format!(
                "goes to ({:.2}, {:.2}), which is no place on the map",
                at.0, at.1
            ));
        } else if places.changed && !near.iter().any(|name| places.named(command, name)) {
            return Err(format!(
                "goes to the {}, which this command does not name",
                near[0]
            ));
        }
    }
    Ok(moves)
}

/// The place and region ids (`scene.poi.*`, `scene.region.*`) tree `tree`
/// names, bound to this round's: a renamed place's to the new place's; why
/// not, where a place changed, for one this round does not list or the
/// command does not name.
fn place_ids(
    places: &Places,
    tree: &Value,
    spans: &[(String, String)],
    command: &str,
    bound: &mut serde_json::Map<String, Value>,
) -> Result<HashMap<String, String>, String> {
    let mut ids = HashMap::new();
    let named = nodes(tree).into_iter().filter_map(Value::as_str);
    for id in named.filter(|s| s.starts_with("scene.poi.") || s.starts_with("scene.region.")) {
        let name = places
            .listed_with("id", Some(id))
            .find_map(|place| place["name"].as_str());
        let Some(name) = name else {
            if places.changed {
                return Err(format!("names {id}, which the state view does not list"));
            }
            continue;
        };
        let new = replace_spans(name, spans);
        if new != name {
            let now = places
                .listed_with("name", Some(&new))
                .find_map(|place| place["id"].as_str())
                .ok_or_else(|| format!("no {new} in the state view"))?;
            bound.insert(id.to_string(), json!(now));
            ids.insert(id.to_string(), now.to_string());
        } else if places.changed && !places.named(command, name) {
            return Err(format!(
                "acts at the {name}, which this command does not name"
            ));
        }
    }
    Ok(ids)
}

fn norm(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
}

/// A label as compared: lower case, with spaces for underscores.
fn norm_label(label: &str) -> String {
    label.to_lowercase().replace('_', " ")
}

/// Phrasings of one action that commands use interchangeably, each with the
/// word it is compared as.
const SAME_ACTION: &[(&[&str], &str)] = &[
    (&["look", "for"], "find"),
    (&["locate"], "find"),
    (&["say", "hello", "to"], "greet"),
    (&["introduce", "yourself", "to"], "greet"),
    (&["salute"], "greet"),
    (&["get"], "take"),
    (&["grasp"], "take"),
    (&["fetch"], "take"),
    (&["bring"], "give"),
    (&["deliver"], "give"),
    (&["navigate"], "go"),
    (&["put"], "place"),
    (&["tell"], "say"),
    (&["an"], "a"),
];

/// `text`'s words as compared: lower case, without punctuation, with
/// [`SAME_ACTION`]'s phrasings made one; each with the range of `text`'s
/// words it stands for.
fn compared(text: &str) -> (Vec<&str>, Vec<(String, std::ops::Range<usize>)>) {
    let words: Vec<&str> = text.split_whitespace().collect();
    let normed: Vec<String> = words.iter().map(|w| norm(w)).collect();
    let mut out = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let phrase = SAME_ACTION.iter().find(|(phrase, _)| {
            normed.len() >= at + phrase.len()
                && phrase.iter().zip(&normed[at..]).all(|(p, w)| p == w)
        });
        match phrase {
            Some((phrase, word)) => {
                out.push((word.to_string(), at..at + phrase.len()));
                at += phrase.len();
            }
            None => {
                out.push((normed[at].clone(), at..at + 1));
                at += 1;
            }
        }
    }
    (words, out)
}

/// The spans that differ between a kept command and a new one, if they differ
/// only in at most [`MAX_SPANS`] spans of at most [`MAX_SPAN_WORDS`] words on
/// either side, with every other word the same up to [`SAME_ACTION`]'s
/// phrasings: `[(kept span, new span)]`. The same command differs in none.
fn align(kept: &str, new: &str) -> Option<Vec<(String, String)>> {
    let (kept_words, ka) = compared(kept);
    let (new_words, kb) = compared(new);
    let na: Vec<&String> = ka.iter().map(|(w, _)| w).collect();
    let nb: Vec<&String> = kb.iter().map(|(w, _)| w).collect();
    let words =
        |side: &[(String, std::ops::Range<usize>)], all: &[&str], from: usize, to: usize| {
            let range = side[from].1.start..side[to - 1].1.end;
            all[range].join(" ")
        };
    // Longest common subsequence of the normalized words.
    let mut lcs = vec![vec![0usize; nb.len() + 1]; na.len() + 1];
    for i in (0..na.len()).rev() {
        for j in (0..nb.len()).rev() {
            lcs[i][j] = if na[i] == nb[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut spans = Vec::new();
    while i < na.len() || j < nb.len() {
        if i < na.len() && j < nb.len() && na[i] == nb[j] {
            i += 1;
            j += 1;
            continue;
        }
        let (i0, j0) = (i, j);
        while (i < na.len() || j < nb.len()) && !(i < na.len() && j < nb.len() && na[i] == nb[j]) {
            if j >= nb.len() || (i < na.len() && lcs[i + 1][j] >= lcs[i][j + 1]) {
                i += 1;
            } else {
                j += 1;
            }
        }
        if i == i0 || j == j0 || i - i0 > MAX_SPAN_WORDS || j - j0 > MAX_SPAN_WORDS {
            return None;
        }
        if na[i0..i]
            .iter()
            .chain(&nb[j0..j])
            .any(|w| NOT_ENTITIES.contains(&w.as_str()))
        {
            return None;
        }
        let clean = |words: String| {
            words
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_string()
        };
        spans.push((
            clean(words(&ka, &kept_words, i0, i)),
            clean(words(&kb, &new_words, j0, j)),
        ));
    }
    (spans.len() <= MAX_SPANS).then_some(spans)
}

/// The byte ranges where `word` occurs in `text` as whole words, ignoring
/// ASCII case (which keeps byte offsets where full lowercasing would not).
fn occurrences(text: &str, word: &str) -> Vec<(usize, usize)> {
    let lower = text.to_ascii_lowercase();
    let word = word.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    // Only ASCII letters and digits make words: a curly quote ends one.
    let boundary = |at: usize| at >= bytes.len() || !bytes[at].is_ascii_alphanumeric();
    let mut out = Vec::new();
    let mut from = 0;
    while !word.is_empty()
        && let Some(found) = lower[from..].find(&word)
    {
        let (start, end) = (from + found, from + found + word.len());
        if (start == 0 || boundary(start - 1)) && boundary(end) {
            out.push((start, end));
        }
        from = end;
    }
    out
}

/// Whether `text` holds `word` as whole words, or with underscores for spaces.
fn contains_word(text: &str, word: &str) -> bool {
    !occurrences(text, word).is_empty() || !occurrences(text, &word.replace(' ', "_")).is_empty()
}

/// `text` with every whole-word occurrence of each span's first side, or of it
/// with underscores for spaces, replaced by its second side, all at once (so
/// two spans may trade places) and keeping a leading capital.
fn replace_spans(text: &str, spans: &[(String, String)]) -> String {
    let mut hits: Vec<(usize, usize, String)> = Vec::new();
    for (old, new) in spans {
        for (form, replacement) in [
            (old.clone(), new.clone()),
            (old.replace(' ', "_"), new.replace(' ', "_")),
        ] {
            let found = occurrences(text, &form).into_iter();
            hits.extend(found.map(|(start, end)| (start, end, replacement.clone())));
        }
    }
    hits.sort_by_key(|(start, end, _)| (*start, Reverse(*end)));
    let mut out = String::new();
    let mut at = 0;
    for (start, end, replacement) in hits {
        if start < at {
            continue;
        }
        out.push_str(&text[at..start]);
        let mut chars = replacement.chars();
        match chars.next() {
            Some(first) if text[start..].starts_with(char::is_uppercase) => {
                out.extend(first.to_uppercase());
                out.push_str(chars.as_str());
            }
            _ => out.push_str(&replacement),
        }
        at = end;
    }
    out.push_str(&text[at..]);
    out
}

/// `spans` put into every string value of `value` that says something about
/// the world: not into keys, Scene ids, references, numbers or the names of
/// the tree's own parts ([`STRUCTURE`]).
fn put_in(value: &mut Value, spans: &[(String, String)]) {
    match value {
        Value::String(text) if !text.starts_with("scene.") => {
            *text = replace_spans(text, spans);
        }
        Value::Object(fields) if !crate::expression::is_reference(fields) => {
            for (key, value) in fields.iter_mut() {
                if !STRUCTURE.contains(&key.as_str()) {
                    put_in(value, spans);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|v| put_in(v, spans)),
        _ => {}
    }
}

/// Whether a span names a person: commands capitalise only names, and their
/// first word, an action, cannot be in a span.
fn names_person(span: &str) -> bool {
    span.starts_with(char::is_uppercase)
}

/// Whether a label is one the kept planner chose for a kind of object the
/// command named, rather than one the command named itself.
fn chosen_for_kind(label: &str, command: &str) -> bool {
    label != "person" && !contains_word(command, label)
}

/// Whether each span names what reuse can put in: a place the kept run's
/// state views showed, a person, or an object the kept run acted on (one whose
/// label holds the span, or one its planner chose for a kind the command
/// named, which the decision model picks anew). Another word (a team's name
/// for its country) would change what the replies mean.
fn handled(episode: &Episode, spans: &[(String, String)]) -> bool {
    let places: HashSet<&String> = episode
        .segments
        .iter()
        .flat_map(|s| s.places.keys())
        .collect();
    let objects: HashSet<String> = episode
        .segments
        .iter()
        .flat_map(|s| {
            let reply = serde_json::from_str(&s.reply).unwrap_or_default();
            labels_named(&reply, &s.labels)
        })
        .collect();
    spans.iter().all(|(old, _)| {
        names_person(old)
            || places.iter().any(|place| contains_word(place, old))
            || objects
                .iter()
                .any(|label| contains_word(label, old) || chosen_for_kind(label, &episode.command))
    })
}

/// The labels of the objects a reply's tree acts on, as compared: those of
/// the Scene ids it names (`labels`) and its `label` and `object` arguments.
fn labels_named(reply: &Value, labels: &HashMap<String, String>) -> HashSet<String> {
    let mut named = HashSet::new();
    for v in nodes(&reply["rtdl"]) {
        match v {
            Value::String(id) => named.extend(labels.get(id).map(|l| norm_label(l))),
            Value::Object(fields) => named.extend(
                ["label", "object"]
                    .into_iter()
                    .filter_map(|key| fields.get(key)?.as_str())
                    .filter(|label| !label.starts_with("scene.object."))
                    .map(norm_label),
            ),
            _ => {}
        }
    }
    named
}

/// What a reply says: its `content` and its steps' [`SAID`] text.
fn said_text(reply: &Value) -> String {
    let steps = nodes(&reply["rtdl"])
        .into_iter()
        .filter_map(Value::as_object)
        .flat_map(|fields| {
            SAID.iter()
                .filter_map(move |key| fields.get(*key)?.as_str())
        });
    let said: Vec<&str> = reply["content"].as_str().into_iter().chain(steps).collect();
    said.join(" ")
}

/// What `reply` says that its run found out rather than was told: a number
/// the command does not hold (a time read, a count), or a name heard or label
/// found by an earlier step (`observed`) that the reply does not act on.
/// Another run would say it stale.
fn stale_said<'a>(
    reply: &Value,
    labels: &HashMap<String, String>,
    observed: impl Iterator<Item = &'a String>,
    command: &str,
) -> Vec<String> {
    let said = said_text(reply);
    let acted = labels_named(reply, labels);
    let numbers = said
        .split(|c: char| !(c.is_alphanumeric() || c == ':'))
        .map(|token| token.trim_matches(':'))
        .filter(|token| {
            token.contains(|c: char| c.is_ascii_digit())
                || NUMBERS.contains(&token.to_ascii_lowercase().as_str())
        })
        .map(String::from);
    // "person" is what every meeting finds, not a finding.
    let found = observed
        .map(|value| norm_label(value))
        .filter(|value| value != "person" && !acted.contains(value) && contains_word(&said, value));
    let mut stale: Vec<String> = numbers
        .chain(found)
        .filter(|value| !contains_word(command, value))
        .collect();
    stale.sort();
    stale.dedup();
    stale
}

/// The navigation goals written in a tree.
fn literal_goals(tree: &Value) -> Vec<Value> {
    let goals = nodes(tree).into_iter().filter_map(|v| v.get("goal"));
    goals
        .filter(|goal| position(goal).is_some())
        .cloned()
        .collect()
}

/// The regions a tree's steps search or act in (`region` arguments).
fn regions(tree: &Value) -> Vec<String> {
    let named = nodes(tree)
        .into_iter()
        .filter_map(|v| v.get("region")?.as_str());
    named
        .filter(|region| !region.is_empty())
        .map(String::from)
        .collect()
}

/// The Scene object ids a tree names.
fn ids_in(tree: &Value) -> Vec<String> {
    let strings = nodes(tree).into_iter().filter_map(Value::as_str);
    strings
        .filter(|s| s.starts_with("scene.object."))
        .map(String::from)
        .collect()
}

/// The robot's position on the map in a state view, if known.
fn robot_at(state: &Value) -> Option<Point> {
    let robot = &state["scene"]["state"];
    (robot["pose_known"] == true).then_some((robot["x"].as_f64()?, robot["y"].as_f64()?))
}

/// This run's object labelled `label` (as compared): one its steps returned
/// (any of several objects, which were found where the tree looked, but not
/// of several people: the kept run met one, which cannot be told), else one
/// the state view lists in `objects` ([`one_room`]).
fn bind_label(
    label: &str,
    found_now: &HashMap<String, String>,
    objects: &Value,
) -> Result<String, String> {
    let of = |pool: &HashMap<String, String>| {
        let mut ids: Vec<String> = pool
            .iter()
            .filter(|(_, l)| norm_label(l) == label)
            .map(|(id, _)| id.clone())
            .collect();
        ids.sort();
        ids
    };
    match of(found_now).as_slice() {
        [id] => return Ok(id.clone()),
        [id, ..] if label != "person" => return Ok(id.clone()),
        [] => {}
        found => {
            let n = found.len();
            return Err(format!("{n} people could be the one the kept run met"));
        }
    }
    match of(&labels_listed(objects)).as_slice() {
        [id] => Ok(id.clone()),
        [] => Err(format!("no {label} is listed now")),
        listed if label != "person" => one_room(objects, listed).ok_or_else(|| {
            format!(
                "{} objects labelled {label} are listed in different rooms",
                listed.len()
            )
        }),
        listed => Err(format!(
            "{} people could be the one the kept run met",
            listed.len()
        )),
    }
}

/// Of the objects `ids` the state view lists by room in `objects`, the one
/// last seen, if all of those in a named room are in one (Scene keeps one
/// object twice at times); none if they are in several, which the kept run's
/// was cannot be told.
fn one_room(objects: &Value, ids: &[String]) -> Option<String> {
    let rooms = objects.as_object()?;
    let mut listed: Vec<(&String, &Value)> = rooms
        .iter()
        .filter(|(room, _)| *room != "elsewhere")
        .flat_map(|(room, listed)| {
            listed
                .as_array()
                .into_iter()
                .flatten()
                .map(move |o| (room, o))
        })
        .filter(|(_, o)| {
            o["id"]
                .as_str()
                .is_some_and(|id| ids.iter().any(|i| i == id))
        })
        .collect();
    let room = listed.first()?.0;
    if listed.iter().any(|(r, _)| *r != room) {
        return None;
    }
    listed.sort_by_key(|(_, o)| {
        let seen = o["seen_s_ago"].as_u64().unwrap_or(u64::MAX);
        (seen, o["id"].as_str().map(String::from))
    });
    listed.first()?.1["id"].as_str().map(String::from)
}

/// Bind ids, rename references to kept steps and move goals in a kept tree.
fn rewrite(
    value: &mut Value,
    ids: &HashMap<String, String>,
    ops: &HashMap<String, String>,
    moves: &[(Point, Value)],
    binds: &HashSet<String>,
) -> Result<(), String> {
    match value {
        Value::String(s) => {
            if let Some(id) = ids.get(s.as_str()) {
                *s = id.clone();
            }
        }
        Value::Object(fields) if crate::expression::is_reference(fields) => {
            if let Some(name) = fields.get("var").and_then(Value::as_str)
                && !binds.contains(name)
            {
                match ops.get(name) {
                    Some(now) => {
                        fields.insert("var".into(), json!(now));
                    }
                    None if crate::rtdl_stream::is_op_id(name) => {
                        return Err(format!("names step {name}, which this run did not run"));
                    }
                    None => {}
                }
            }
        }
        Value::Object(fields) => {
            if let Some(at) = fields.get("goal").and_then(position)
                && let Some((_, now)) = moves.iter().find(|(kept, _)| distance(*kept, at) < 1e-9)
            {
                fields.insert("goal".into(), now.clone());
            }
            for v in fields.values_mut() {
                rewrite(v, ids, ops, moves, binds)?;
            }
        }
        Value::Array(items) => {
            for v in items {
                rewrite(v, ids, ops, moves, binds)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// A fact one top-level step of a reply relies on.
#[derive(Debug, PartialEq)]
enum Premise {
    /// A navigation goal written in the reply.
    Goal(Value),
    /// A Scene object the reply names.
    Object(String),
}

/// What each top-level step of `reply`'s tree relies on, by the step's index
/// (a tree whose root is not a sequence is one step).
fn premises(reply: &Value) -> Vec<(usize, Premise)> {
    let tree = &reply["rtdl"];
    let steps: Vec<&Value> = match (tree["op"].as_str(), tree["children"].as_array()) {
        (Some("sequence"), Some(children)) => children.iter().collect(),
        _ => vec![tree],
    };
    let mut out = Vec::new();
    for (at, step) in steps.into_iter().enumerate() {
        for v in nodes(step) {
            match v {
                Value::String(id) if id.starts_with("scene.object.") => {
                    out.push((at, Premise::Object(id.clone())));
                }
                _ => out.extend(
                    v.get("goal")
                        .filter(|goal| position(goal).is_some())
                        .map(|goal| (at, Premise::Goal(goal.clone()))),
                ),
            }
        }
    }
    out
}

/// `reply` with its tree cut before top-level step `at`; `None` if nothing
/// would be left.
fn cut(mut reply: Value, at: usize) -> Option<String> {
    if at == 0 {
        return None;
    }
    reply["rtdl"]["children"].as_array_mut()?.truncate(at);
    Some(reply.to_string())
}

/// `reply` cut before its first top-level step whose navigation goal Scene no
/// longer finds clear or whose object Scene no longer lists, with a note for
/// the planner saying so; why not, if nothing would be left. Unchecked where
/// Scene does not answer.
#[allow(dead_code)]
async fn premises_hold(
    reply: Value,
    executor: &ExecutorConn,
    scene: Option<&SceneProviders>,
) -> Result<(String, Option<String>), String> {
    premises_hold_with(reply, executor, scene, None).await
}

async fn premises_hold_with(
    reply: Value,
    executor: &ExecutorConn,
    scene: Option<&SceneProviders>,
    cached_listed: Option<HashSet<String>>,
) -> Result<(String, Option<String>), String> {
    let Some(scene) = scene else {
        return Ok((reply.to_string(), None));
    };
    let listed: Option<HashSet<String>> = match cached_listed {
        Some(set) if !set.is_empty() => Some(set),
        _ => state_context::listed(executor, &scene.find)
            .await
            .map(|m| m.into_keys().collect()),
    };
    for (at, premise) in premises(&reply) {
        let why = match premise {
            Premise::Goal(goal) => match &scene.goal_clear {
                Some(provider) => state_context::goal_clear(executor, provider, &goal)
                    .await
                    .flatten()
                    .map(|reason| format!("its goal is not clear ({reason})")),
                None => None,
            },
            Premise::Object(id) => listed
                .as_ref()
                .filter(|listed| !listed.contains(&id))
                .map(|_| format!("{id} is no longer listed")),
        };
        if let Some(why) = why {
            let why = format!("kept step {at}: {why}");
            log(json!({"what": "cut", "at": at, "why": why}));
            let kept = cut(reply, at).ok_or_else(|| why.clone())?;
            let note = format!(
                "Pilot reused a kept plan but ran only its first {at} top-level step(s): {why}; plan the rest."
            );
            return Ok((kept, Some(note)));
        }
    }
    Ok((reply.to_string(), None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::pilot::{CapabilityCall, CapabilityCallResult, RtdlNode};

    fn spans(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    /// A memory serving `command` from one kept run of `kept` with `segments`.
    fn memory(kept: &str, command: &str, segments: Vec<Segment>) -> TaskMemory {
        let episode = Episode {
            command: kept.into(),
            segments,
            when: 0.0,
            subtasks: Vec::new(),
        };
        TaskMemory {
            mode: Mode::Programs,
            command: command.into(),
            task_id: "T2".into(),
            messages: 1,
            tau: 0.7,
            aligned: vec![Aligned {
                spans: align(kept, command).expect("the commands align"),
                episode,
            }],
            run: Vec::new(),
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: Vec::new(),
            programs: Vec::new(),
            records: HashMap::new(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: Vec::new(),
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: Vec::new(),
            began_at: None,
            curate: false,
            state_gate: false,
            merge_clauses: false,
            use_lessons: false,
            use_recovery: false,
            tried_recoveries: HashSet::new(),
            after_d3: false,
            overlap: false,
            prefetch: None,
            lessons: Vec::new(),
            recoveries: Vec::new(),
            skip_after_fail: false,
            d3_risk: false,
            d3_hints: false,
            d3_choose: false,
            step_risks: Vec::new(),
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Off,
            subtask_programs: Vec::new(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        }
    }

    /// The next tree of the memory's one kept run for this run, bound as
    /// `next_whole` binds it.
    async fn bind(memory: &mut TaskMemory, state: &Value) -> Result<(Value, Value), String> {
        let aligned = memory.aligned[0].clone();
        let k = memory.run.len();
        let kept_trees = aligned.episode.segments.iter().zip(&memory.run);
        let ops = kept_trees
            .flat_map(|(kept, now)| kept.op_ids.iter().cloned().zip(now.op_ids.iter().cloned()))
            .collect();
        let source = Source {
            episode: &aligned.episode,
            segment: k,
            reply: serde_json::from_str(&aligned.episode.segments[k].reply).unwrap(),
            spans: aligned.spans.clone(),
            whole: true,
            ops,
            extra_places: Vec::new(),
        };
        memory.instantiate(&source, state).await
    }

    fn goal(x: f64, y: f64) -> Value {
        json!({"pose": {"position": {"x": x, "y": y}}})
    }

    fn at(reply: &Value, step: usize) -> &Value {
        &reply["rtdl"]["children"][step]["args"]
    }

    #[test]
    fn commands_align_only_where_spans_differ() {
        let kept = "Take a peach from the dinner table and give it to Charlie in the kitchen";
        assert_eq!(align(kept, kept), Some(vec![]));
        let found = align(
            kept,
            "Take a bowl from the shelf and give it to Paris in the kitchen",
        );
        assert_eq!(
            found.unwrap(),
            spans(&[
                ("peach", "bowl"),
                ("dinner table", "shelf"),
                ("Charlie", "Paris")
            ])
        );
        // Another verb or relation is another task.
        let thrown = "Throw a peach from the dinner table and give it to Charlie in the kitchen";
        assert!(align(kept, thrown).is_none());
        assert!(align("Put it on the sofa", "Put it in the sofa").is_none());
        assert!(align(kept, "Take a peach from the dinner table").is_none());
        let longer = "Bring me a coke from the kitchen please now";
        assert!(align("Bring me a coke", longer).is_none());
    }

    #[test]
    fn phrasings_of_one_action_align() {
        assert_eq!(
            align(
                "Get a red bull from the cabinet and give it to me",
                "Take a milk from the cabinet and give it to me"
            ),
            Some(spans(&[("red bull", "milk")]))
        );
        assert_eq!(
            align(
                "Find a mangosteen in the kitchen then grasp it and put it on the tv stand",
                "Find a mangosteen in the kitchen then grasp it and place it on the shelf"
            ),
            Some(spans(&[("tv stand", "shelf")]))
        );
        assert_eq!(
            align(
                "Locate a dish in the kitchen then get it and bring it to me",
                "Look for a cornflakes in the living room then take it and give it to me"
            ),
            Some(spans(&[("dish", "cornflakes"), ("kitchen", "living room")]))
        );
    }

    #[test]
    fn spans_go_into_what_strings_say_at_once() {
        // Two places trading roles are put in at once.
        let swap = spans(&[("dinner table", "shelf"), ("shelf", "dinner table")]);
        assert_eq!(
            replace_spans("Take it from the dinner table to the shelf", &swap),
            "Take it from the shelf to the dinner table"
        );
        assert_eq!(
            replace_spans("tablet table", &spans(&[("table", "shelf")])),
            "tablet shelf"
        );
        // Lowercasing that changes byte lengths does not shift what is replaced.
        assert_eq!(
            replace_spans("İİİİ, Robin", &spans(&[("robin", "Paris")])), // i18n-ok: multibyte fixture
            "İİİİ, Paris" // i18n-ok: multibyte fixture
        );
        let mut reply = json!({
            "content": "Red bull here",
            "rtdl": {"op": "do", "cap": "object", "bind": "object",
                "args": {"object_id": "scene.object.0048", "label": "red_bull", "x": 2.0,
                    "text": {"var": "ab12-2", "path": ["object"]}}},
        });
        put_in(
            &mut reply,
            &spans(&[("object", "coke"), ("2", "3"), ("red bull", "orange juice")]),
        );
        assert_eq!(
            reply,
            json!({
                "content": "Orange juice here",
                "rtdl": {"op": "do", "cap": "object", "bind": "object",
                    "args": {"object_id": "scene.object.0048", "label": "orange_juice", "x": 2.0,
                        "text": {"var": "ab12-2", "path": ["object"]}}},
            })
        );
    }

    #[tokio::test]
    async fn renamed_places_and_labels_bind_without_asking() {
        let reply = json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "navigate", "args": {"goal": goal(1.0, 1.0)}},
            {"op": "do", "cap": "pick", "args": {"object": "red_bell_pepper", "id": "scene.object.0001"}},
            {"op": "do", "cap": "navigate", "args": {"goal": goal(5.0, 5.0)}},
        ]}});
        let segment = Segment {
            reply: reply.to_string(),
            labels: HashMap::from([("scene.object.0001".into(), "red_bell_pepper".into())]),
            places: HashMap::from([
                ("dinner table".into(), (1.0, 1.0)),
                ("bedside table".into(), (5.0, 5.0)),
            ]),
            ..Default::default()
        };
        let state = json!({
            "objects": {"kitchen": [{"id": "scene.object.0002", "label": "yellow_bell_pepper"}]},
            "places": [
                {"name": "dinner table", "goal": goal(1.0, 1.0)},
                {"name": "bedside table", "goal": goal(5.0, 5.0)},
            ],
        });
        let mut memory = memory(
            "Grasp a red bell pepper from the dinner table and place it on the bedside table",
            "Grasp a yellow bell pepper from the bedside table and place it on the dinner table",
            vec![segment],
        );
        let (reply, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&reply, 0)["goal"]["pose"]["position"]["x"], 5.0);
        assert_eq!(at(&reply, 2)["goal"]["pose"]["position"]["x"], 1.0);
        assert_eq!(at(&reply, 1)["object"], "yellow_bell_pepper");
        assert_eq!(at(&reply, 1)["id"], "scene.object.0002");
    }

    /// The kept run's second tree, after a first that ran step ab12-3.
    fn delivery() -> Vec<Segment> {
        let reply = json!({
            "content": "I'll bring the sponge.",
            "message_updates": [{"message_id": "m1", "parent_task_id": "new"}],
            "rtdl_parent_task_id": "T1",
            "task_updates": [{"task_id": "T1", "status": "done"}],
            "rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "goal_near", "args": {"object_id": "scene.object.0048"}, "bind": "approach"},
                {"op": "do", "cap": "navigate", "args": {"goal": {"var": "approach", "path": ["goal"]}}},
                {"op": "do", "cap": "pick", "args": {"object": "sponge"}},
                {"op": "do", "cap": "navigate", "args": {"goal": goal(0.7, -6.08)}},
                {"op": "do", "cap": "speak", "args": {"text": {"var": "ab12-3", "path": ["text"]}}},
            ]},
        });
        let first = Segment {
            op_ids: vec!["ab12-3".into()],
            contracts: vec!["x/find".into()],
            signature: vec!["ok".into()],
            ..Default::default()
        };
        let second = Segment {
            reply: reply.to_string(),
            labels: HashMap::from([("scene.object.0048".into(), "sponge".into())]),
            places: HashMap::from([("kitchen".into(), (0.7, -6.08))]),
            ..Default::default()
        };
        vec![first, second]
    }

    /// A memory whose run has run the first tree of [`delivery`] as step cd34-9.
    fn delivering(command: &str) -> TaskMemory {
        let mut memory = memory(
            "Find a sponge in the bedroom and bring it to the kitchen",
            command,
            delivery(),
        );
        memory.run.push(Segment {
            op_ids: vec!["cd34-9".into()],
            contracts: vec!["x/find".into()],
            signature: vec!["ok".into()],
            reused: true,
            ..Default::default()
        });
        memory.outputs.insert(
            "cd34-9".into(),
            json!({"objects": [{"id": "scene.object.0099", "label": "sponge"}]}).to_string(),
        );
        memory
    }

    #[tokio::test]
    async fn a_kept_reply_binds_to_this_run() {
        let state = json!({
            "objects": {"living room": [{"id": "scene.object.0102", "label": "sponge"}]},
            "places": [{"name": "Living room", "goal": goal(-3.0, -2.0)}],
        });
        let mut memory = delivering("Find a sponge in the bedroom and bring it to the living room");
        let (reply, bound) = bind(&mut memory, &state).await.unwrap();
        // The sponge this run found, not the kept one or one merely listed.
        assert_eq!(at(&reply, 0)["object_id"], "scene.object.0099");
        assert_eq!(bound["scene.object.0048"], "scene.object.0099");
        assert_eq!(at(&reply, 1)["goal"]["var"], "approach");
        assert_eq!(at(&reply, 3)["goal"]["pose"]["position"]["x"], -3.0);
        assert_eq!(at(&reply, 4)["text"]["var"], "cd34-9");
        // This task's ids, and no messages refiled.
        assert_eq!(reply["rtdl_parent_task_id"], "T2");
        assert_eq!(reply["task_updates"][0]["task_id"], "T2");
        assert_eq!(reply["message_updates"], json!([]));
        // A reference to a step this run did not run refuses the reply.
        memory.run[0].op_ids = vec![];
        let refused = bind(&mut memory, &state).await;
        assert!(refused.unwrap_err().contains("did not run"));
        // A place the state view has no goal for refuses it too.
        let mut memory = delivering("Find a sponge in the bedroom and bring it to the garage");
        assert!(bind(&mut memory, &state).await.is_err());
    }

    /// A kept tree that drives to the kitchen's goal and searches the kitchen,
    /// with the kitchen trash bin among the places the state view then showed.
    fn kitchen_search() -> Segment {
        let reply = json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "navigate", "args": {"goal": goal(1.0, 1.0)}},
            {"op": "do", "cap": "find", "args": {"label": "cup", "region": "kitchen"}},
        ]}});
        Segment {
            reply: reply.to_string(),
            places: HashMap::from([
                ("kitchen".into(), (1.0, 1.0)),
                ("kitchen trash bin".into(), (2.0, 2.0)),
                ("dinner table".into(), (1.5, 1.5)),
            ]),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn only_places_the_reply_goes_to_are_renamed() {
        let state = json!({"objects": {}, "places": [
            {"name": "living room", "goal": goal(-3.0, -2.0)},
        ]});
        let mut memory = memory(
            "Locate a cup in the kitchen then take it and give it to me",
            "Locate a cup in the living room then take it and give it to me",
            vec![kitchen_search()],
        );
        let (reply, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&reply, 0)["goal"]["pose"]["position"]["x"], -3.0);
        assert_eq!(at(&reply, 1)["region"], "living room");
    }

    #[tokio::test]
    async fn what_the_kept_planner_worked_out_from_an_old_place_refuses_the_reply() {
        // The kept command named the dinner table; its tree went to the kitchen,
        // where the table stands, which renaming the table cannot change.
        let state = json!({"objects": {}, "places": [
            {"name": "bedside table", "goal": goal(5.0, 5.0)},
        ]});
        let kept = "Grasp a cup from the dinner table and place it on the bedside table";
        let swapped = "Grasp a cup from the bedside table and place it on the dinner table";
        let mut memory = memory(kept, swapped, vec![kitchen_search()]);
        let err = bind(&mut memory, &state).await.unwrap_err();
        assert!(err.contains("does not name"), "{err}");
        // Another object only: the kitchen the kept planner worked out still holds.
        let bowl = "Grasp a bowl from the dinner table and place it on the bedside table";
        let mut memory = super::tests::memory(kept, bowl, vec![kitchen_search()]);
        assert!(bind(&mut memory, &state).await.is_ok());
    }

    #[tokio::test]
    async fn goals_go_to_places_or_where_the_task_began() {
        let reply = json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "navigate", "args": {"goal": goal(3.0, 3.0)}},
            {"op": "do", "cap": "navigate", "args": {"goal": goal(0.1, 0.0)}},
        ]}});
        let segment = Segment {
            reply: reply.to_string(),
            robot: Some((0.0, 0.0)),
            ..Default::default()
        };
        let command = "Meet Robin in the bedroom";
        let state = json!({"objects": {}, "places": [{"name": "bedroom", "goal": goal(3.0, 3.0)}],
            "scene": {"state": {"pose_known": true, "x": 2.0, "y": -1.0}}});
        let mut memory = memory(command, command, vec![segment.clone()]);
        memory.began_at = robot_at(&state);
        let (reply, _) = bind(&mut memory, &state).await.unwrap();
        // The way back goes to where this run began.
        assert_eq!(at(&reply, 1)["goal"]["pose"]["position"]["x"], 2.0);
        assert_eq!(at(&reply, 0)["goal"]["pose"]["position"]["x"], 3.0);
        // A goal at no place was worked out from where someone then stood.
        let state = json!({"objects": {}, "places": []});
        let mut memory = super::tests::memory(command, command, vec![segment]);
        let err = bind(&mut memory, &state).await.unwrap_err();
        assert!(err.contains("no place"), "{err}");
    }

    #[tokio::test]
    async fn objects_the_command_does_not_rename_keep_their_label() {
        let reply = json!({"content": "I'll put the coke on the dinner table.",
        "rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "pick", "args": {"object": "coke", "object_id": "scene.object.1"}},
            {"op": "do", "cap": "place", "args": {"target_id": "scene.object.2"}},
        ]}});
        let segment = Segment {
            reply: reply.to_string(),
            labels: HashMap::from([
                ("scene.object.1".into(), "coke".into()),
                ("scene.object.2".into(), "dinner_table".into()),
            ]),
            ..Default::default()
        };
        let state = json!({"objects": {"kitchen": [
            {"id": "scene.object.7", "label": "apple"},
            {"id": "scene.object.8", "label": "dinner_table"},
        ]}, "places": []});
        let mut memory = memory(
            "Put a drink on the dinner table",
            "Put a fruit on the dinner table",
            vec![segment.clone()],
        );
        // The apple the decision model picked earlier this turn.
        memory.labels_for.insert(
            "fruit".into(),
            (Some("scene.object.7".into()), "apple".into()),
        );
        let (reply, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&reply, 0)["object_id"], "scene.object.7");
        assert_eq!(at(&reply, 0)["object"], "apple");
        assert_eq!(at(&reply, 1)["target_id"], "scene.object.8");
        assert_eq!(reply["content"], "I'll put the apple on the dinner table.");
        // Two objects the kept planner chose: which the fruit stands for cannot be told.
        let mut two = segment;
        two.labels.insert("scene.object.2".into(), "glass".into());
        let mut memory = super::tests::memory(
            "Put a drink on the dinner table",
            "Put a fruit on the dinner table",
            vec![two],
        );
        let err = bind(&mut memory, &state).await.unwrap_err();
        assert!(err.contains("cannot tell"), "{err}");
    }

    #[tokio::test]
    async fn a_kind_the_command_names_stands_for_a_listed_object_or_is_looked_for() {
        let reply = json!({"content": "", "rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "find", "args": {"label": "bowl", "region": "kitchen"}},
            {"op": "do", "cap": "pick", "args": {"object": "bowl"}},
        ]}});
        let segment = Segment {
            reply: reply.to_string(),
            ..Default::default()
        };
        let state = json!({"objects": {"living room": [{"id": "scene.object.5", "label": "cornflakes"}]},
            "places": []});
        let mut memory = memory(
            "Take a bowl from the dishwasher",
            "Take a food from the dishwasher",
            vec![segment.clone()],
        );
        // No object is listed as food: the one the decision model picked is looked for.
        memory.labels_for.insert(
            "food".into(),
            (Some("scene.object.5".into()), "cornflakes".into()),
        );
        let (served, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&served, 0)["label"], "cornflakes");
        assert_eq!(at(&served, 1)["object"], "cornflakes");
        // Without a pick (no decision model here), the word itself is looked for.
        let mut memory = super::tests::memory(
            "Take a bowl from the dishwasher",
            "Take a food from the dishwasher",
            vec![segment],
        );
        let (served, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&served, 0)["label"], "food");
        // The kept planner looked for "food" and took the cornflakes: the bowl now, looked for by name.
        let chose = Segment {
            reply: json!({"content": "", "rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "find", "args": {"label": "food", "region": "living room"}},
                {"op": "do", "cap": "pick", "args": {"object": "cornflakes"}},
            ]}})
            .to_string(),
            ..Default::default()
        };
        let mut memory = super::tests::memory(
            "Get a food from the coffee table",
            "Get a bowl from the coffee table",
            vec![chose],
        );
        let (served, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&served, 0)["label"], "bowl");
        assert_eq!(at(&served, 1)["object"], "bowl");
    }

    #[test]
    fn only_spans_naming_places_people_or_objects_are_reused() {
        let segment = Segment {
            reply: json!({"rtdl": {"op": "do", "cap": "pick", "args": {"object": "red_bull"}}})
                .to_string(),
            places: HashMap::from([("cabinet".into(), (1.0, 1.0))]),
            ..Default::default()
        };
        let episode = Episode {
            command: "Get a red bull from the cabinet and give it to Robin".into(),
            segments: vec![segment],
            when: 0.0,
            subtasks: Vec::new(),
        };
        assert!(handled(
            &episode,
            &spans(&[
                ("red bull", "milk"),
                ("cabinet", "shelf"),
                ("Robin", "Paris")
            ])
        ));
        let speech = Episode {
            command: "Tell me your team's name".into(),
            segments: vec![Segment {
                reply: json!({"rtdl": {"op": "do", "cap": "speak", "args": {"text": "We are T"}}})
                    .to_string(),
                ..Default::default()
            }],
            when: 0.0,
            subtasks: Vec::new(),
        };
        assert!(!handled(&speech, &spans(&[("name", "country")])));
    }

    #[test]
    fn what_the_kept_run_found_out_is_not_said_again() {
        let command = "Meet Robin in the bedroom and say the time";
        let none = HashMap::new();
        let stale = |reply: Value, observed: &[&str]| {
            let observed: Vec<String> = observed.iter().map(|o| o.to_string()).collect();
            stale_said(&reply, &none, observed.iter(), command)
        };
        let time = json!({"content": "Telling Robin the time.", "rtdl": {"op": "do", "cap": "speak",
            "args": {"text": "Robin, it is 03:24 CST."}}});
        assert_eq!(stale(time, &[]), ["03:24"]);
        let count = json!({"content": "There are three people in the bedroom.", "rtdl": {}});
        assert_eq!(stale(count, &["person"]), ["three"]);
        // A name heard counts; one the command asked about does not.
        let heard = json!({"content": "I found Simone, not Robin.", "rtdl": {}});
        assert_eq!(stale(heard.clone(), &["Simone", "Robin"]), ["simone"]);
        // A label found that the reply does not act on is an answer from then.
        let answer = json!({"content": "The biggest object is the cereal box.", "rtdl": {}});
        assert_eq!(stale(answer, &["cereal_box"]), ["cereal box"]);
        let acted = json!({"content": "I'll pick the cereal box.",
            "rtdl": {"op": "do", "cap": "pick", "args": {"object": "cereal_box"}}});
        assert!(stale(acted, &["cereal_box"]).is_empty());
        // A reply that reads the time again says nothing stale.
        let fresh = json!({"content": "", "rtdl": {"op": "do", "cap": "speak",
            "args": {"text": {"var": "clock", "path": ["stdout"]}}}});
        assert!(stale(fresh, &["03:24"]).is_empty());
        let meeting = json!({"content": "I'll approach the person found.", "rtdl": {}});
        assert!(stale(meeting, &["person"]).is_empty());
    }

    #[tokio::test]
    async fn an_object_no_longer_listed_refuses_the_reply() {
        let state = json!({"objects": {"kitchen": []}, "places": []});
        let command = "Find a sponge in the bedroom and bring it to the kitchen";
        let mut memory = delivering(command);
        memory.outputs.clear();
        let err = bind(&mut memory, &state).await.unwrap_err();
        assert!(err.contains("no sponge"), "{err}");
    }

    #[test]
    fn steps_end_as_ok_empty_failed_or_skipped() {
        let result = |index: u32, state: RtdlNodeStateEnum, output: &str| RtdlNodeState {
            node_index: index,
            state: state as u32,
            leaf_result: Some(CapabilityCallResult {
                output: output.into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let contracts: Vec<String> = ["x/navigate", "x/find", "x/pick", "x/place"]
            .map(String::from)
            .into();
        let results = vec![
            result(1, RtdlNodeStateEnum::Succeeded, "{}"),
            result(2, RtdlNodeStateEnum::Succeeded, r#"{"objects": []}"#),
            result(3, RtdlNodeStateEnum::Failed, ""),
        ];
        assert_eq!(
            signature(&[1, 2, 3, 4], &contracts, &results),
            ["ok", "empty", "failed", "skipped"]
        );
    }

    #[test]
    fn premises_by_top_level_step_and_cuts() {
        let reply: Value = serde_json::from_str(&delivery()[1].reply).unwrap();
        let found = premises(&reply);
        assert!(found.contains(&(0, Premise::Object("scene.object.0048".into()))));
        let goal_at_3 = found
            .iter()
            .any(|(at, p)| *at == 3 && matches!(p, Premise::Goal(_)));
        assert!(goal_at_3);
        let kept: Value = serde_json::from_str(&cut(reply.clone(), 3).unwrap()).unwrap();
        assert_eq!(kept["rtdl"]["children"].as_array().unwrap().len(), 3);
        assert!(cut(reply, 0).is_none());
    }

    /// A one-step plan of `contract`.
    fn plan(plan_id: &str, op_id: &str, contract: &str) -> Plan {
        Plan {
            plan_id: plan_id.into(),
            nodes: vec![RtdlNode {
                node_kind: RTDL_DO,
                op_id: op_id.into(),
                call: Some(CapabilityCall {
                    contract_id: contract.into(),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn succeeded(output: &str) -> Vec<RtdlNodeState> {
        vec![RtdlNodeState {
            node_index: 0,
            state: RtdlNodeStateEnum::Succeeded as u32,
            leaf_result: Some(CapabilityCallResult {
                output: output.into(),
                ..Default::default()
            }),
            ..Default::default()
        }]
    }

    #[tokio::test]
    async fn a_turn_is_served_tree_by_tree_until_it_departs_from_the_kept_run() {
        let tree = |cap: &str| {
            json!({"content": "", "rtdl": {"op": "do", "cap": cap, "args": {}}}).to_string()
        };
        let kept = |cap: &str| Segment {
            reply: tree(cap),
            contracts: vec![format!("x/{cap}")],
            op_ids: vec!["ab12-1".into()],
            signature: vec!["ok".into()],
            heard: vec!["Simone".into()],
            ..Default::default()
        };
        let command = "Bring me a coke";
        let state = json!({"objects": {}, "places": []});
        let fresh = || memory(command, command, vec![kept("find"), kept("speak")]);

        // A reply served and never dispatched is not served again.
        let mut memory = fresh();
        assert!(memory.next(&state, 1).await.is_some());
        assert!(memory.next(&state, 1).await.is_none());
        assert!(
            memory
                .stopped
                .as_deref()
                .unwrap()
                .contains("not dispatched")
        );

        // Dispatched and ended as kept, the next tree is served.
        let mut memory = fresh();
        let first = memory.next(&state, 1).await.unwrap();
        memory.dispatched(&plan("p1", "cd34-1", "x/find"), &first.to_string(), &state);
        assert!(memory.expects_more());
        // Clause memory prepares the next round anyway: its kept runs often stop fitting.
        memory.mode = Mode::Clauses;
        assert!(!memory.expects_more());
        memory.mode = Mode::Programs;
        memory.ended("p1", &succeeded(r#"{"name": "Simone"}"#));
        assert_eq!(memory.run[0].heard, ["Simone"]);
        assert!(memory.next(&state, 1).await.is_some());

        // Another person answering is another run.
        let mut memory = fresh();
        let first = memory.next(&state, 1).await.unwrap();
        memory.dispatched(&plan("p1", "cd34-1", "x/find"), &first.to_string(), &state);
        memory.ended("p1", &succeeded(r#"{"name": "Paris"}"#));
        assert!(memory.next(&state, 1).await.is_none());

        // A new message stops it.
        let mut memory = fresh();
        let first = memory.next(&state, 1).await.unwrap();
        memory.dispatched(&plan("p1", "cd34-1", "x/find"), &first.to_string(), &state);
        memory.ended("p1", &succeeded(r#"{"name": "Simone"}"#));
        assert!(memory.next(&state, 2).await.is_none());

        // So does a tree that ran other steps than the kept one.
        let mut memory = fresh();
        let first = memory.next(&state, 1).await.unwrap();
        memory.dispatched(
            &plan("p1", "cd34-1", "x/navigate"),
            &first.to_string(),
            &state,
        );
        assert!(!memory.expects_more());
        memory.ended("p1", &succeeded(r#"{"name": "Simone"}"#));
        assert!(memory.next(&state, 1).await.is_none());
    }

    #[tokio::test]
    async fn place_ids_follow_the_command_and_objects_stay_who_they_were() {
        let reply = json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "goal_region", "args": {"region_id": "scene.poi.k"}},
            {"op": "do", "cap": "goal_near", "args": {"object_id": "scene.object.5"}},
            {"op": "do", "cap": "goal_near", "args": {"object_id": "scene.object.6"}},
        ]}});
        let segment = Segment {
            reply: reply.to_string(),
            labels: HashMap::from([
                ("scene.object.5".into(), "person".into()),
                ("scene.object.6".into(), "person".into()),
            ]),
            ..Default::default()
        };
        let state = json!({"places": [
            {"id": "scene.poi.k", "name": "kitchen"},
            {"id": "scene.poi.b", "name": "bedroom"},
        ],
        "objects": {"bedroom": [
            {"id": "scene.object.5", "label": "person"},
            {"id": "scene.object.6", "label": "person"},
        ]}});
        // The same command: the people the kept run met, where Scene still lists them.
        let command = "Meet Paris in the kitchen";
        let mut memory = memory(command, command, vec![segment.clone()]);
        let (served, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&served, 0)["region_id"], "scene.poi.k");
        assert_eq!(at(&served, 2)["object_id"], "scene.object.6");
        // Another person in another room: the bedroom's id, and which of two
        // people Robin is cannot be told.
        let mut memory = super::tests::memory(command, "Meet Robin in the bedroom", vec![segment]);
        let err = bind(&mut memory, &state).await.unwrap_err();
        assert!(err.contains("people"), "{err}");
        let aligned = memory.aligned[0].clone();
        let places = Places::of(&aligned.episode, &state, &aligned.spans, Vec::new());
        let ids = place_ids(
            &places,
            &reply["rtdl"],
            &aligned.spans,
            "Meet Robin in the bedroom",
            &mut serde_json::Map::new(),
        );
        assert_eq!(ids.unwrap()["scene.poi.k"], "scene.poi.b");
    }

    #[test]
    fn several_objects_of_a_label_bind_only_where_they_can_be_told() {
        let listed = json!({
            "kitchen": [{"id": "scene.object.1", "label": "pringles", "restored": true}],
            "bedroom": [{"id": "scene.object.2", "label": "pringles", "seen_s_ago": 3}],
        });
        let found = HashMap::from([("scene.object.2".to_string(), "pringles".to_string())]);
        assert_eq!(
            bind_label("pringles", &found, &listed).unwrap(),
            "scene.object.2"
        );
        assert!(bind_label("pringles", &HashMap::new(), &listed).is_err());
        // One object Scene keeps twice in one room: the record last seen.
        let twice = json!({
            "kitchen": [
                {"id": "scene.object.1", "label": "pringles", "restored": true},
                {"id": "scene.object.2", "label": "pringles", "seen_s_ago": 3},
            ],
            "elsewhere": [],
        });
        assert_eq!(
            bind_label("pringles", &HashMap::new(), &twice).unwrap(),
            "scene.object.2"
        );
    }

    #[test]
    fn no_success_reply_is_skipped_for_a_tree_memory_will_refuse() {
        let said = |text: &str| {
            json!({"content": text, "rtdl": {"op": "do", "cap": "speak", "args": {}}}).to_string()
        };
        let tree = |reply: String| Segment {
            reply,
            contracts: vec!["x/speak".into()],
            op_ids: vec!["ab12-1".into()],
            signature: vec!["ok".into()],
            ..Default::default()
        };
        let command = "Say the time";
        let mut memory = memory(
            command,
            command,
            vec![tree(said("Reading the clock.")), tree(said("It is 3:24."))],
        );
        memory.run.push(Segment {
            contracts: vec!["x/speak".into()],
            reused: true,
            ..Default::default()
        });
        assert!(!memory.expects_more());
    }

    #[tokio::test]
    async fn the_rooms_of_traded_places_trade_too() {
        // The kept planner looked for the peach in the kitchen, where the dinner
        // table stands; with the tables traded it looks in the bedroom.
        let kept_goal = |x: f64, y: f64| json!({"header": {"frame_id": "map"}, "pose": {"position": {"x": x, "y": y}, "orientation": {"w": 1.0}}});
        let first = json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "navigate", "args": {"goal": kept_goal(1.0, 1.0)}},
            {"op": "do", "cap": "find", "args": {"label": "peach", "region": "kitchen", "anchor": "dinner table"}},
        ]}});
        let second = json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "navigate", "args": {"goal": kept_goal(5.0, 5.0)}},
            {"op": "do", "cap": "place", "args": {"target": "bedside table"}},
        ]}});
        let places = HashMap::from([
            ("dinner table".to_string(), (1.0, 1.0)),
            ("bedside table".to_string(), (5.0, 5.0)),
        ]);
        let tree = |reply: &Value| Segment {
            reply: reply.to_string(),
            places: places.clone(),
            ..Default::default()
        };
        // A first round: no goal has come in for either table yet.
        let state = json!({"objects": {}, "places": [{"name": "dinner table"}, {"name": "bedside table"}],
            "rooms_of": {"dinner table": "kitchen", "bedside table": "bedroom"}});
        let mut memory = memory(
            "Grasp a peach from the dinner table and place it on the bedside table",
            "Grasp a peach from the bedside table and place it on the dinner table",
            vec![tree(&first), tree(&second)],
        );
        let (served, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&served, 1)["region"], "bedroom");
        assert_eq!(at(&served, 1)["anchor"], "bedside table");
        // The bedside table's goal as the kept run drove to it, orientation and all.
        assert_eq!(at(&served, 0)["goal"], kept_goal(5.0, 5.0));
    }

    /// A clause memory over one kept run of "Find a cup in the kitchen then
    /// take it and throw it in the trash".
    fn clause_memory(command: &str) -> TaskMemory {
        let goal = |x: f64, y: f64| json!({"pose": {"position": {"x": x, "y": y}}});
        let tree =
            |children: Value| json!({"rtdl": {"op": "sequence", "children": children}}).to_string();
        let places = HashMap::from([
            ("kitchen".to_string(), (1.0, 1.0)),
            ("kitchen trash bin".to_string(), (2.0, 2.0)),
        ]);
        let segments = vec![
            Segment {
                reply: tree(json!([
                    {"op": "do", "cap": "navigate", "args": {"goal": goal(1.0, 1.0)}},
                    {"op": "do", "cap": "find", "args": {"label": "cup", "region": "kitchen"}},
                ])),
                contracts: vec!["x/navigate".into(), "x/find".into()],
                signature: vec!["ok".into(), "ok".into()],
                places: places.clone(),
                robot: Some((0.0, 0.0)),
                ..Default::default()
            },
            Segment {
                reply: tree(json!([
                    {"op": "do", "cap": "goal_near", "args": {"object_id": "scene.object.1"}, "bind": "g"},
                    {"op": "do", "cap": "navigate", "args": {"goal": {"var": "g", "path": ["goal"]}}},
                    {"op": "do", "cap": "pick", "args": {"object": "cup"}},
                    {"op": "do", "cap": "navigate", "args": {"goal": goal(2.0, 2.0)}},
                    {"op": "do", "cap": "place", "args": {"target": "kitchen trash bin"}},
                    {"op": "do", "cap": "navigate", "args": {"goal": goal(0.0, 0.0)}},
                ])),
                contracts: [
                    "x/goal_near",
                    "x/navigate",
                    "x/pick",
                    "x/navigate",
                    "x/place",
                    "x/navigate",
                ]
                .map(String::from)
                .into(),
                signature: vec!["ok".into(); 6],
                op_ids: (1..=6).map(|i| format!("ab12-{i}")).collect(),
                labels: HashMap::from([("scene.object.1".into(), "cup".into())]),
                places,
                ..Default::default()
            },
        ];
        let kept = vec![Episode {
            command: "Find a cup in the kitchen then take it and throw it in the trash".into(),
            segments,
            when: 0.0,
            subtasks: Vec::new(),
        }];
        let mut memory = memory(command, command, Vec::new());
        memory.mode = Mode::Clauses;
        memory.aligned.clear();
        memory.programs = programs(&kept);
        memory.kept = kept;
        memory
    }

    #[tokio::test]
    async fn a_clause_of_another_command_serves_with_what_its_clauses_name() {
        let command = "Find a bowl in the living room then take it and give it to me";
        let mut memory = clause_memory(command);
        let state = json!({"objects": {"living room": [{"id": "scene.object.9", "label": "bowl"}]},
            "places": [{"name": "living room", "goal": goal(-3.0, -2.0)}]});
        let first = memory.next(&state, 1).await.unwrap();
        assert_eq!(at(&first, 0)["goal"]["pose"]["position"]["x"], -3.0);
        assert_eq!(at(&first, 1)["label"], "bowl");
        assert_eq!(at(&first, 1)["region"], "living room");
        let mut first_plan = plan("p1", "cd34-1", "x/navigate");
        first_plan.nodes.push(RtdlNode {
            node_kind: RTDL_DO,
            op_id: "cd34-2".into(),
            call: Some(CapabilityCall {
                contract_id: "x/find".into(),
                ..Default::default()
            }),
            ..Default::default()
        });
        memory.dispatched(&first_plan, &first.to_string(), &state);
        // Memory serves the take next, and has nothing for the handing over after it.
        let foresight = memory.foresee(&state).unwrap();
        assert_eq!(foresight.op_ids, ["ab12-1", "ab12-2", "ab12-3"]);
        assert!(foresight.note.contains("\"take it\""), "{}", foresight.note);
        let found = json!({"objects": [{"id": "scene.object.9", "label": "bowl"}]}).to_string();
        let mut results = succeeded("{}");
        results.extend(succeeded(&found).into_iter().map(|mut r| {
            r.node_index = 1;
            r
        }));
        memory.ended("p1", &results);
        // "take it": the kept take, "it" the bowl the first clause named.
        let second = memory.next(&state, 1).await.unwrap();
        assert_eq!(at(&second, 0)["object_id"], "scene.object.9");
        assert_eq!(at(&second, 2)["object"], "bowl");
        assert_eq!(second["rtdl"]["children"].as_array().unwrap().len(), 3);
        // Handing it to the operator no kept run did.
        let mut take = plan("p2", "cd34-3", "x/goal_near");
        for (op, contract) in [("cd34-4", "x/navigate"), ("cd34-5", "x/pick")] {
            take.nodes.push(RtdlNode {
                node_kind: RTDL_DO,
                op_id: op.into(),
                call: Some(CapabilityCall {
                    contract_id: contract.into(),
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
        memory.dispatched(&take, &second.to_string(), &state);
        let ok = (0..3)
            .flat_map(|i| {
                succeeded("{}").into_iter().map(move |mut r| {
                    r.node_index = i;
                    r
                })
            })
            .collect::<Vec<_>>();
        memory.ended("p2", &ok);
        assert!(memory.next(&state, 1).await.is_none());
    }

    #[tokio::test]
    async fn a_look_that_just_found_nothing_is_not_made_again_the_same_way() {
        let command = "Find a bowl in the living room then take it and give it to me";
        let mut memory = clause_memory(command);
        let state =
            json!({"objects": {}, "places": [{"name": "living room", "goal": goal(-3.0, -2.0)}]});
        memory.began_at = Some((0.0, 0.0));
        memory.run.push(Segment {
            contracts: vec!["x/navigate".into(), "x/find".into()],
            signature: vec!["ok".into(), "empty".into()],
            ..Default::default()
        });
        assert!(memory.next(&state, 1).await.is_none());
        memory.run[0].signature[1] = "ok".into();
        memory.refused.clear();
        // Found, the look is done: the take is what comes next.
        let next = memory.next(&state, 1).await;
        assert!(next.is_none() || at(&next.unwrap(), 2)["object"] == "bowl");
    }

    #[test]
    fn a_room_stays_where_a_place_the_command_keeps_stands_in_it() {
        let state = json!({"rooms_of": {"dinner table": "kitchen", "cooking table": "kitchen",
            "bedside table": "bedroom"}});
        let kept = "Grasp a peach from the dinner table and place it on the cooking table";
        let new = "Grasp a peach from the dinner table and place it on the bedside table";
        let spans = align(kept, new).unwrap();
        let (with, rooms) = with_rooms(&spans, &state, kept, new);
        assert_eq!(with, spans);
        assert!(rooms.is_empty());
        // Traded tables trade their rooms.
        let traded = "Grasp a peach from the bedside table and place it on the dinner table";
        let kept = "Grasp a peach from the dinner table and place it on the bedside table";
        let (with, _) = with_rooms(&align(kept, traded).unwrap(), &state, kept, traded);
        assert!(with.contains(&("kitchen".to_string(), "bedroom".to_string())));
        assert!(with.contains(&("bedroom".to_string(), "kitchen".to_string())));
    }

    #[tokio::test]
    async fn a_clause_says_this_commands_words_and_acts_only_on_its_objects() {
        let command = "Find a bowl in the living room then take it and give it to me";
        let mut memory = clause_memory(command);
        let state = json!({"objects": {"living room": [{"id": "scene.object.9", "label": "bowl"}]},
            "places": [{"name": "living room", "goal": goal(-3.0, -2.0)}]});
        let first = memory.next(&state, 1).await.unwrap();
        assert_eq!(first["content"], "Next: Find a bowl in the living room.");
        // "take it" with nothing that says what "it" is: the kept cup is not this command's.
        let mut memory = clause_memory("Go to the living room then take it and give it to me");
        let tree = |c: &str| {
            json!({"rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "navigate", "args": {"goal": goal(-3.0, -2.0)}}]}, "content": c})
            .to_string()
        };
        let mut plan = plan("p0", "cd34-0", "x/navigate");
        plan.plan_id = "p0".into();
        memory.dispatched(&plan, &tree(""), &state);
        memory.ended("p0", &succeeded("{}"));
        assert!(memory.next(&state, 1).await.is_none());
    }

    #[tokio::test]
    async fn clauses_a_planner_wrote_together_serve_together_and_it_is_what_this_run_found() {
        let goal = |x: f64, y: f64| json!({"pose": {"position": {"x": x, "y": y}}});
        let tree =
            |children: Value| json!({"rtdl": {"op": "sequence", "children": children}}).to_string();
        let ok = |n: usize| vec!["ok".to_string(); n];
        let go_find = Episode {
            command: "Go to the bedroom then locate a toy and fetch it and deliver it to me".into(),
            segments: vec![Segment {
                reply: tree(json!([
                    {"op": "do", "cap": "region", "args": {"region_id": "scene.region.b"}, "bind": "room"},
                    {"op": "if", "condition": {"var": "room", "path": ["reachable"]}, "then": {"op": "sequence", "children": [
                        {"op": "do", "cap": "nav", "args": {"goal": {"var": "room", "path": ["goal"]}}},
                        {"op": "do", "cap": "find", "args": {"label": "rubiks_cube", "region": "bedroom"}},
                    ]}},
                ])),
                contracts: ["x/goal_region", "x/navigate", "x/find"]
                    .map(String::from)
                    .into(),
                signature: ok(3),
                op_ids: ["aa11-1", "aa11-2", "aa11-3"].map(String::from).into(),
                places: HashMap::from([("bedroom".into(), (4.0, 4.0))]),
                ..Default::default()
            }],
            when: 1.0,
            subtasks: Vec::new(),
        };
        let take_place = Episode {
            command: "Locate a food in the living room then take it and place it on the shelf"
                .into(),
            segments: vec![
                Segment {
                    reply: tree(json!([
                        {"op": "do", "cap": "nav", "args": {"goal": goal(-3.0, -2.0)}},
                        {"op": "do", "cap": "find", "args": {"label": "instant_noodles", "region": "living room"}},
                    ])),
                    contracts: ["x/navigate", "x/find"].map(String::from).into(),
                    signature: ok(2),
                    op_ids: ["bb22-1", "bb22-2"].map(String::from).into(),
                    places: HashMap::from([
                        ("living room".into(), (-3.0, -2.0)),
                        ("shelf".into(), (6.0, 6.0)),
                    ]),
                    ..Default::default()
                },
                Segment {
                    reply: tree(json!([
                        {"op": "do", "cap": "near", "args": {"object_id": {"var": "bb22-2", "path": ["objects", 0, "id"]}}, "bind": "g"},
                        {"op": "if", "condition": {"var": "g", "path": ["reachable"]}, "then": {"op": "sequence", "children": [
                            {"op": "do", "cap": "nav", "args": {"goal": {"var": "g", "path": ["goal"]}}},
                            {"op": "do", "cap": "pick", "args": {"object": "instant_noodles"}},
                            {"op": "do", "cap": "nav", "args": {"goal": goal(6.0, 6.0)}},
                            {"op": "do", "cap": "place", "args": {"target": "shelf"}},
                        ]}},
                    ])),
                    contracts: [
                        "x/goal_near",
                        "x/navigate",
                        "x/pick",
                        "x/navigate",
                        "x/place",
                    ]
                    .map(String::from)
                    .into(),
                    signature: ok(5),
                    op_ids: ["bb22-3", "bb22-4", "bb22-5", "bb22-6", "bb22-7"]
                        .map(String::from)
                        .into(),
                    places: HashMap::from([("shelf".into(), (6.0, 6.0))]),
                    ..Default::default()
                },
            ],
            when: 2.0,
            subtasks: Vec::new(),
        };
        let kept = vec![go_find, take_place];
        let command =
            "Navigate to the bedroom then find a toy and grasp it and place it on the shelf";
        let mut memory = memory(command, command, Vec::new());
        memory.mode = Mode::Clauses;
        memory.aligned.clear();
        memory.programs = programs(&kept);
        memory.kept = kept;
        let state = json!({
            "objects": {"bedroom": [{"id": "scene.object.7", "label": "rubiks_cube"}]},
            "places": [
                {"id": "scene.region.b", "name": "bedroom", "goal": goal(4.0, 4.0)},
                {"name": "shelf", "goal": goal(6.0, 6.0)},
            ],
        });
        // Going to the bedroom and looking for the toy, one tree as the kept planner wrote them.
        let first = memory.next(&state, 1).await.unwrap();
        assert_eq!(
            first["content"],
            "Next: Navigate to the bedroom, then find a toy."
        );
        let mut plan = plan("p1", "cc33-1", "x/goal_region");
        for (op, contract) in [("cc33-2", "x/navigate"), ("cc33-3", "x/find")] {
            plan.nodes.push(RtdlNode {
                node_kind: RTDL_DO,
                op_id: op.into(),
                call: Some(CapabilityCall {
                    contract_id: contract.into(),
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
        memory.dispatched(&plan, &first.to_string(), &state);
        let found =
            json!({"objects": [{"id": "scene.object.7", "label": "rubiks_cube"}]}).to_string();
        let results: Vec<RtdlNodeState> = (0..3)
            .flat_map(|i| {
                succeeded(if i == 2 { &found } else { "{}" })
                    .into_iter()
                    .map(move |mut r| {
                        r.node_index = i;
                        r
                    })
            })
            .collect();
        memory.ended("p1", &results);
        // Taking it and placing it on the shelf, from another kept run: its step
        // names this run's find, and what it picks is what this run found.
        let second = memory.next(&state, 1).await.unwrap();
        let text = second.to_string();
        assert!(text.contains("cc33-3"), "{text}");
        assert!(
            text.contains("rubiks_cube") && !text.contains("instant_noodles"),
            "{text}"
        );
    }

    #[test]
    fn a_clause_naming_what_another_kept_clause_named_is_not_reused() {
        let episode = Episode {
            command: "Find a cup in the kitchen then take it".into(),
            segments: Vec::new(),
            when: 0.0,
            subtasks: Vec::new(),
        };
        let tree = json!({"op": "do", "cap": "pick", "args": {"object": "cup"}});
        let command = "Go to the kitchen then take it";
        assert!(own_names(&episode, &tree, &[], command, &[]).is_err());
        let spans = spans(&[("cup", "bowl")]);
        let mut renamed = tree.clone();
        put_in(&mut renamed, &spans);
        assert!(own_names(&episode, &renamed, &spans, command, &[]).is_ok());
    }

    #[test]
    fn a_store_that_cannot_be_read_or_is_read_only_is_left_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("task_memory-paths.json");
        let episode = |command: &str| Episode {
            command: command.into(),
            segments: vec![],
            when: 0.0,
            subtasks: Vec::new(),
        };
        for _ in 0..KEEP + 1 {
            assert!(keep(&path, Some(episode("a")), Vec::new()).unwrap());
        }
        assert!(keep(&path, Some(episode("b")), Vec::new()).unwrap());
        let store = load(&path).unwrap();
        assert_eq!(store.episodes.len(), KEEP + 1);
        std::fs::write(&path, "{").unwrap();
        assert!(keep(&path, Some(episode("c")), Vec::new()).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{");
        std::fs::write(&path, r#"{"episodes": []}"#).unwrap();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&path, permissions).unwrap();
        assert!(!keep(&path, Some(episode("c")), Vec::new()).unwrap());
        assert_eq!(load(&path).unwrap().episodes.len(), 0);
        // Failures of a run not kept are kept all the same, where the store may change.
        let failed = Failed {
            shape: "Take: pick".into(),
            place: String::new(),
            when: 1.0,
        };
        assert!(!keep(&path, None, vec![failed.clone()]).unwrap());
        assert!(load(&path).unwrap().failed.is_empty());
        let other = dir.path().join("task_memory-clauses.json");
        assert!(!keep(&other, None, vec![failed.clone()]).unwrap());
        assert!(keep(&other, Some(episode("d")), vec![failed.clone()]).unwrap());
        let store = load(&other).unwrap();
        assert_eq!(
            (store.episodes.len(), store.failed),
            (1, vec![failed.clone(), failed])
        );
    }

    #[test]
    fn a_clause_the_planner_wrote_inside_another_has_a_program_of_its_own() {
        let reachable =
            |var: &str| json!({"op": "eq", "args": [{"var": var, "path": ["reachable"]}, true]});
        let segments = vec![
            Segment {
                reply: json!({"rtdl": {"op": "sequence", "children": [
                    {"op": "do", "cap": "navigate", "args": {"goal": goal(1.0, 1.0)}},
                    {"op": "do", "cap": "find", "args": {"label": "mangosteen", "region": "kitchen"}},
                ]}})
                .to_string(),
                contracts: vec!["x/navigate".into(), "x/find".into()],
                signature: vec!["ok".into(); 2],
                robot: Some((0.0, 0.0)),
                places: HashMap::from([("kitchen".into(), (1.0, 1.0))]),
                ..Default::default()
            },
            Segment {
                reply: json!({"rtdl": {"op": "sequence", "children": [
                    {"op": "do", "cap": "goal_near", "args": {"object_id": "scene.object.1"}, "bind": "fruit"},
                    {"op": "if", "condition": reachable("fruit"), "then": {"op": "sequence", "children": [
                        {"op": "do", "cap": "navigate", "args": {"goal": {"var": "fruit", "path": ["goal"]}}},
                        {"op": "do", "cap": "pick", "args": {"object": "mangosteen"}},
                        {"op": "do", "cap": "goal_region", "args": {"region_id": "poi.stand"}, "bind": "stand"},
                        {"op": "if", "condition": reachable("stand"), "then": {"op": "sequence", "children": [
                            {"op": "do", "cap": "navigate", "args": {"goal": {"var": "stand", "path": ["goal"]}}},
                            {"op": "do", "cap": "place", "args": {"target": "tv stand"}},
                        ]}},
                    ]}},
                ]}})
                .to_string(),
                contracts: ["x/goal_near", "x/navigate", "x/pick", "x/goal_region", "x/navigate", "x/place"]
                    .map(String::from)
                    .into(),
                signature: vec!["ok".into(); 6],
                places: HashMap::from([("tv stand".into(), (3.0, 3.0)), ("poi.stand".into(), (3.0, 3.0))]),
                ..Default::default()
            },
        ];
        let kept = [Episode {
            command: "Find a mangosteen in the kitchen then grasp it and put it on the tv stand"
                .into(),
            segments,
            when: 0.0,
            subtasks: Vec::new(),
        }];
        let programs = programs(&kept);
        let shapes: Vec<(usize, usize, &str)> = programs
            .iter()
            .map(|p| (p.clause, p.last, p.shape.as_str()))
            .collect();
        assert!(shapes.contains(&(
            1,
            2,
            "Take Put: goal_near navigate pick goal_region navigate place"
        )));
        assert!(shapes.contains(&(1, 1, "Take: goal_near navigate pick")));
        assert!(shapes.contains(&(0, 0, "Find: navigate find")));
        let put = programs
            .iter()
            .find(|p| (p.clause, p.last) == (2, 2))
            .unwrap();
        assert_eq!(put.parts, [(1, vec![3, 4, 5])]);
        assert_eq!(put.covers, [(2, 2)]);
        let take_put = programs.iter().find(|p| (p.clause, p.last) == (1, 2));
        assert_eq!(take_put.unwrap().covers, [(1, 2)]);
        // A find that found nothing did not do its clause's work.
        let mut empty = kept.clone();
        empty[0].segments[0].signature[1] = "empty".into();
        assert!(super::programs(&empty).iter().all(|p| p.clause > 0));
        assert_eq!(put.shape, "Put: goal_region navigate place");
    }

    #[test]
    fn a_retried_take_keeps_the_find_before_the_failed_pick() {
        let tree =
            |children: Value| json!({"rtdl": {"op": "sequence", "children": children}}).to_string();
        let segment = |children: Value, kinds: &[&str], ended: &str| Segment {
            reply: tree(children),
            contracts: kinds.iter().map(|k| format!("x/{k}")).collect(),
            signature: vec![ended.into(); kinds.len()],
            places: HashMap::from([("dishwasher".into(), (3.0, 3.0))]),
            robot: Some((0.0, 0.0)),
            ..Default::default()
        };
        let kept = [Episode {
            command: "Grasp a bowl from the dishwasher and give it to me".into(),
            segments: vec![
                segment(
                    json!([
                        {"op": "do", "cap": "navigate", "args": {"goal": goal(3.0, 3.0)}},
                        {"op": "do", "cap": "find", "args": {"label": "bowl", "region": "kitchen"}},
                    ]),
                    &["navigate", "find"],
                    "ok",
                ),
                segment(
                    json!([{"op": "do", "cap": "pick", "args": {"object": "bowl"}}]),
                    &["pick"],
                    "failed",
                ),
                segment(
                    json!([
                        {"op": "do", "cap": "goal_near", "args": {"object_id": "scene.object.1"}, "bind": "g"},
                        {"op": "do", "cap": "navigate", "args": {"goal": {"var": "g", "path": ["goal"]}}},
                        {"op": "do", "cap": "pick", "args": {"object": "bowl"}},
                    ]),
                    &["goal_near", "navigate", "pick"],
                    "ok",
                ),
            ],
            when: 0.0,
            subtasks: Vec::new(),
        }];
        let take = programs(&kept).into_iter().find(|p| p.clause == 0).unwrap();
        assert_eq!(take.parts, [(0, vec![0, 1]), (2, vec![0, 1, 2])]);
        assert_eq!(take.shape, "Take: navigate find goal_near navigate pick");
        // Looks that found nothing and were made again the same way are not repeated.
        let mut looked = kept.clone();
        let mut empty = looked[0].segments[0].clone();
        empty.signature = vec!["ok".into(), "empty".into()];
        looked[0].segments.insert(0, empty.clone());
        looked[0].segments.insert(0, empty);
        let take = programs(&looked)
            .into_iter()
            .find(|p| p.clause == 0)
            .unwrap();
        assert_eq!(take.parts, [(2, vec![0, 1]), (4, vec![0, 1, 2])]);
    }

    #[test]
    fn a_whole_kept_run_is_followed_past_its_failed_tree() {
        let tree = |kind: &str, ended: &str| Segment {
            reply: json!({"rtdl": {"op": "do", "cap": kind, "args": {}}}).to_string(),
            contracts: vec![format!("x/{kind}")],
            signature: vec![ended.into()],
            ..Default::default()
        };
        let kept = vec![
            tree("find", "ok"),
            tree("pick", "failed"),
            tree("goal_near", "ok"),
        ];
        let command = "Take a bowl from the dishwasher";
        let mut memory = memory(command, command, kept);
        memory.run.push(tree("find", "ok"));
        assert_eq!(memory.followed(&memory.aligned[0]), [0, 1, 2]);
        memory.mode = Mode::Clauses;
        assert_eq!(memory.followed(&memory.aligned[0]), [0, 2]);
        let mut looked = memory.aligned[0].clone();
        looked.episode.segments.insert(0, tree("find", "empty"));
        assert_eq!(memory.followed(&looked), [1, 3]);
        assert_eq!(memory.candidates(), [0]);
        // The retry came after the failure; a run whose next tree was the retry fits on.
        memory.run.push(tree("goal_near", "ok"));
        assert!(memory.fits(&memory.aligned[0]));
        assert!(memory.candidates().is_empty());
    }

    #[test]
    fn a_program_that_failed_at_one_place_ranks_lower_only_there() {
        let command = "Find a bowl in the living room then take it and give it to me";
        let mut memory = clause_memory(command);
        let clauses = clauses::split(command);
        let (p, _) = memory.programs_for(&clauses, 1, &HashMap::new())[0].clone();
        let shape = memory.programs[p].shape.clone();
        let failed = |n: usize| {
            vec![
                Failed {
                    shape: shape.clone(),
                    place: "dishwasher".into(),
                    when: 0.0,
                };
                n
            ]
        };
        memory.records = records(&memory.programs, &[], &failed(1));
        let (anywhere, _) = memory.fared(p, "");
        let (there, retired) = memory.fared(p, "dishwasher");
        let (elsewhere, _) = memory.fared(p, "cabinet");
        assert!(there < elsewhere && !retired);
        assert_eq!(anywhere, elsewhere);
        memory.records = records(&memory.programs, &[], &failed(2));
        assert!(memory.fared(p, "dishwasher").1);
        assert!(!memory.fared(p, "cabinet").1);
    }

    #[test]
    fn programs_that_keep_failing_rank_lower_then_are_not_served() {
        let command = "Find a bowl in the living room then take it and give it to me";
        let mut memory = clause_memory(command);
        let clauses = clauses::split(command);
        let take = memory.programs_for(&clauses, 1, &HashMap::new());
        let (p, _) = take.first().unwrap();
        let shape = memory.programs[*p].shape.clone();
        assert_eq!(shape, "Take: goal_near navigate pick");
        let failed = |n: usize| {
            vec![
                Failed {
                    shape: shape.clone(),
                    place: String::new(),
                    when: 0.0
                };
                n
            ]
        };
        memory.records = records(&memory.programs, &[], &failed(1));
        assert_eq!(memory.records[&shape], Record { kept: 1, failed: 1 });
        assert!(memory.records[&shape].score() < Record { kept: 1, failed: 0 }.score());
        assert!(
            memory
                .programs_for(&clauses, 1, &HashMap::new())
                .iter()
                .any(|(q, _)| q == p)
        );
        memory.records = records(&memory.programs, &[], &failed(2));
        assert!(
            !memory
                .programs_for(&clauses, 1, &HashMap::new())
                .iter()
                .any(|(q, _)| q == p)
        );
    }

    #[tokio::test]
    async fn curated_mode_keeps_underscore_labels_and_refuses_unresolved_categories() {
        let reply = json!({"content": "", "rtdl": {"op": "sequence", "children": [
            {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "bowl", "region": "kitchen"}},
            {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "bowl"}},
        ]}});
        let segment = Segment {
            reply: reply.to_string(),
            contracts: vec![
                "robonix/system/scene/find".into(),
                "robonix/skill/manipulation/pick".into(),
            ],
            signature: vec!["ok".into(), "ok".into()],
            ..Default::default()
        };
        let state = json!({
            "objects": {"kitchen": [{"id": "scene.object.1", "label": "red_bell_pepper"}]},
            "places": []
        });
        // Multi-word concrete object preserves raw Scene underscore label.
        let mut memory = memory(
            "Find a bowl in the kitchen",
            "Find a red bell pepper in the kitchen",
            vec![segment.clone()],
        );
        memory.curate = true;
        let (served, _) = bind(&mut memory, &state).await.unwrap();
        assert_eq!(at(&served, 0)["label"], "red_bell_pepper");
        assert_eq!(at(&served, 1)["object"], "red_bell_pepper");

        // Unresolved category word is refused instead of searching "drink".
        let mut memory = super::tests::memory(
            "Find a bowl in the kitchen",
            "Find a drink in the kitchen",
            vec![segment],
        );
        memory.curate = true;
        let err = bind(&mut memory, &state).await.unwrap_err();
        assert!(err.contains("unresolved category"), "got: {err}");
    }

    #[test]
    fn curated_mode_blocks_semantic_empty_find_repeat_across_shapes() {
        let prev = Segment {
            reply: json!({"rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "robonix/system/scene/goal_region", "args": {"region_id": "kitchen"}},
                {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}},
                {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "lemon", "region": "kitchen"}},
            ]}}).to_string(),
            contracts: vec![
                "robonix/system/scene/goal_region".into(),
                "robonix/skill/navigation/navigate".into(),
                "robonix/system/scene/find".into(),
            ],
            signature: vec!["ok".into(), "ok".into(), "empty".into()],
            robot: Some((1.0, -5.0)),
            ..Default::default()
        };
        let mut memory = memory(
            "Go to the kitchen then locate a lemon",
            "Go to the kitchen then locate a lemon",
            vec![],
        );
        memory.curate = true;
        memory.run.push(prev);
        let state = json!({"robot": {"x": 1.1, "y": -5.0}, "places": [], "objects": {}});
        let repeat_find = json!({"op": "sequence", "children": [
            {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "lemon", "region": "kitchen"}}
        ]});
        assert!(memory.repeats_empty_find(&repeat_find, &state));
        let moved_find = json!({"op": "sequence", "children": [
            {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 3.0, "y": -5.0}}}}},
            {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "lemon", "region": "kitchen"}}
        ]});
        assert!(!memory.repeats_empty_find(&moved_find, &state));
    }

    #[test]
    fn curation_strips_diagnostics_empty_failed_and_bad_lessons() {
        let ep = Episode {
            command: "Find a lemon in the kitchen then take it".into(),
            when: 100.0,
            segments: vec![
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}},
                        {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "lemon", "region": "kitchen"}},
                        {"op": "do", "cap": "robonix/primitive/camera/snapshot", "args": {}},
                    ]}}).to_string(),
                    op_ids: vec!["a-1".into(), "a-2".into(), "a-3".into()],
                    contracts: vec![
                        "robonix/skill/navigation/navigate".into(),
                        "robonix/system/scene/find".into(),
                        "robonix/primitive/camera/snapshot".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into(), "ok".into()],
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "lemon"}},
                    ]}}).to_string(),
                    op_ids: vec!["b-1".into()],
                    contracts: vec!["robonix/skill/manipulation/pick".into()],
                    signature: vec!["failed".into()],
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/system/scene/goal_near", "args": {"object_id": "scene.object.9"}, "bind": "g"},
                        {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"var": "g", "path": ["goal"]}}},
                        {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "lemon"}},
                        {"op": "do", "cap": "robonix/primitive/camera/snapshot", "args": {}},
                    ]}}).to_string(),
                    op_ids: vec!["c-1".into(), "c-2".into(), "c-3".into(), "c-4".into()],
                    contracts: vec![
                        "robonix/system/scene/goal_near".into(),
                        "robonix/skill/navigation/navigate".into(),
                        "robonix/skill/manipulation/pick".into(),
                        "robonix/primitive/camera/snapshot".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into(), "ok".into(), "ok".into()],
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let raw = r#"{
            "keep_episode": true,
            "segments": [
                {"tree": 0, "keep_steps": [0, 1, 2]},
                {"tree": 1, "keep_steps": [0]},
                {"tree": 2, "keep_steps": [0, 1, 2, 3]}
            ],
            "recoveries": [
                {"failed_tree": 1, "failed_step": 0, "failed_contract": "pick", "place": "kitchen", "recovery_tree": 2, "recovery_steps": [0, 1, 2, 3]}
            ],
            "lessons": [
                {"scope": "place", "key": "kitchen", "rule": "Use goal_near before pick in kitchen."},
                {"scope": "object", "key": "lemon", "rule": "Bad lesson mentioning scene.object.9 directly."},
                {"scope": "place", "key": "kitchen", "rule": "Bad lesson with raw coords (1.2, -5.0)."}
            ]
        }"#;
        let parsed = curation::parse_curator_json(raw).unwrap();
        let curated = curation::apply_curation(&ep, parsed);
        let kept_ep = curated.episode.unwrap();
        assert_eq!(kept_ep.segments.len(), 2);
        // Both redundant snapshots and the failed tree 1 were stripped deterministically.
        assert_eq!(kept_ep.segments[0].contracts.len(), 2);
        assert_eq!(kept_ep.segments[1].contracts.len(), 3);
        // Only the clean generalizable lesson survived.
        assert_eq!(curated.lessons.len(), 1);
        assert_eq!(curated.lessons[0].key, "kitchen");
        // Recovery kept approach + pick without snapshot.
        assert_eq!(curated.recoveries.len(), 1);
        assert_eq!(curated.recoveries[0].segment.contracts.len(), 3);

        // Deterministic fallback also drops failed tree and strips snapshots.
        let det = curation::prune_deterministic(&ep);
        let det_ep = det.episode.unwrap();
        assert_eq!(det_ep.segments.len(), 2);
        assert_eq!(det_ep.segments[0].contracts.len(), 2);
        assert_eq!(det_ep.segments[1].contracts.len(), 3);
    }

    #[test]
    fn state_gate_skips_cross_domain_and_freshly_seen_room_search_on_tree0() {
        let seg = Segment {
            reply: json!({"rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "robonix/system/scene/goal_region", "args": {"region_id": "kitchen"}},
                {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}},
                {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "mangosteen", "region": "kitchen"}},
            ]}}).to_string(),
            places: HashMap::from([
                ("kitchen".into(), (1.0, -5.0)),
                ("bedroom".into(), (-3.0, 2.0)),
            ]),
            ..Default::default()
        };
        let ep = Episode {
            command: "Find a mangosteen in the kitchen".into(),
            segments: vec![seg.clone()],
            when: 1.0,
            subtasks: Vec::new(),
        };
        let state = json!({
            "places": [
                {"name": "kitchen", "goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}},
                {"name": "bedroom", "goal": {"pose": {"position": {"x": -3.0, "y": 2.0}}}}
            ],
            "objects": {
                "bedroom": [{"id": "scene.object.1", "label": "rubiks_cube", "restored": false}],
                "kitchen": [
                    {"id": "scene.object.2", "label": "pepsi", "restored": true},
                    {"id": "scene.object.3", "label": "red_bull", "restored": true}
                ]
            }
        });
        let kept_tree = serde_json::from_str::<Value>(&seg.reply).unwrap()["rtdl"].clone();

        // Cross-room + cross-object with 0 local kept -> skipped immediately.
        let mut m1 = memory(
            "Find a mangosteen in the kitchen",
            "Find a rubiks cube in the bedroom",
            vec![seg.clone()],
        );
        m1.state_gate = true;
        assert!(
            m1.tree0_fast_gate(
                &kept_tree,
                &[
                    ("kitchen".into(), "bedroom".into()),
                    ("mangosteen".into(), "rubiks cube".into())
                ],
                &ep,
                Some(0),
                &state
            )
            .is_some()
        );

        // Same room + ambiguous category word with 2 objects listed -> skipped immediately.
        let mut m2 = memory(
            "Find a mangosteen in the kitchen",
            "Find a drink in the kitchen",
            vec![seg.clone()],
        );
        m2.state_gate = true;
        assert!(
            m2.tree0_fast_gate(
                &kept_tree,
                &[("mangosteen".into(), "drink".into())],
                &ep,
                Some(0),
                &state
            )
            .is_some()
        );

        // Same room + concrete restored object (pepsi) -> allowed!
        let mut m3 = memory(
            "Find a mangosteen in the kitchen",
            "Find a pepsi in the kitchen",
            vec![seg.clone()],
        );
        m3.state_gate = true;
        assert!(
            m3.tree0_fast_gate(
                &kept_tree,
                &[("mangosteen".into(), "pepsi".into())],
                &ep,
                Some(0),
                &state
            )
            .is_none()
        );

        // Freshly seen concrete object (rubiks_cube, restored=false) -> skip room-center search!
        let mut m4 = memory(
            "Find a mangosteen in the bedroom",
            "Find a rubiks cube in the bedroom",
            vec![seg],
        );
        m4.state_gate = true;
        assert!(
            m4.tree0_fast_gate(
                &kept_tree,
                &[("mangosteen".into(), "rubiks cube".into())],
                &ep,
                Some(2),
                &state
            )
            .is_some()
        );
    }

    #[tokio::test]
    async fn adjacent_single_part_clauses_merge_into_one_tree() {
        let ep1 = Episode {
            command: "Find a cup in the kitchen then take it and throw it in the trash".into(),
            when: 1.0,
            segments: vec![
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}},
                        {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "cup", "region": "kitchen"}},
                    ]}}).to_string(),
                    op_ids: vec!["a-1".into(), "a-2".into()],
                    contracts: vec!["robonix/skill/navigation/navigate".into(), "robonix/system/scene/find".into()],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([("kitchen".into(), (1.0, -5.0))]),
                    robot: Some((0.0, 0.0)),
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/system/scene/goal_near", "args": {"object_id": "scene.object.1"}, "bind": "g1"},
                        {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"var": "g1", "path": ["goal"]}}},
                        {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "cup"}},
                    ]}}).to_string(),
                    op_ids: vec!["a-3".into(), "a-4".into(), "a-5".into()],
                    contracts: vec![
                        "robonix/system/scene/goal_near".into(),
                        "robonix/skill/navigation/navigate".into(),
                        "robonix/skill/manipulation/pick".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into(), "ok".into()],
                    labels: HashMap::from([("scene.object.1".into(), "cup".into())]),
                    places: HashMap::from([("kitchen".into(), (1.0, -5.0))]),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let ep2 = Episode {
            command: "Find a pepsi in the kitchen then bring it to me".into(),
            when: 2.0,
            segments: vec![
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}},
                        {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "pepsi", "region": "kitchen"}},
                    ]}}).to_string(),
                    op_ids: vec!["b-0".into(), "b-1".into()],
                    contracts: vec!["robonix/skill/navigation/navigate".into(), "robonix/system/scene/find".into()],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([("instruction point".into(), (0.0, 0.0)), ("kitchen".into(), (1.0, -5.0))]),
                    robot: Some((0.0, 0.0)),
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 0.0, "y": 0.0}}}}},
                        {"op": "do", "cap": "robonix/skill/manipulation/place", "args": {"target": "Adel"}},
                    ]}}).to_string(),
                    op_ids: vec!["b-2".into(), "b-3".into()],
                    contracts: vec!["robonix/skill/navigation/navigate".into(), "robonix/skill/manipulation/place".into()],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([("instruction point".into(), (0.0, 0.0)), ("kitchen".into(), (1.0, -5.0))]),
                    robot: Some((1.0, -5.0)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let cmd = "Find a cup in the kitchen then take it and bring it to me";
        let kept = vec![ep1, ep2];
        let progs = programs(&kept);
        let recs = records(&progs, &[], &[]);
        let mut mem = TaskMemory {
            mode: Mode::Clauses,
            command: cmd.into(),
            task_id: "t1".into(),
            messages: 1,
            tau: 0.7286,
            aligned: Vec::new(),
            run: vec![Segment {
                reply: json!({"rtdl": {"op": "sequence", "children": [
                    {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}},
                    {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "cup", "region": "kitchen"}},
                ]}}).to_string(),
                op_ids: vec!["r-1".into(), "r-2".into()],
                contracts: vec!["robonix/skill/navigation/navigate".into(), "robonix/system/scene/find".into()],
                signature: vec!["ok".into(), "ok".into()],
                found: vec!["cup".into()],
                places: HashMap::from([("kitchen".into(), (1.0, -5.0)), ("instruction point".into(), (0.0, 0.0))]),
                robot: Some((0.0, 0.0)),
                ..Default::default()
            }],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept,
            programs: progs,
            records: recs,
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: Vec::new(),
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: Some("test".into()),
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::from([0]),
            in_clause: None,
            serving_clauses: Vec::new(),
            began_at: Some((0.0, 0.0)),
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: false,
            use_recovery: false,
            tried_recoveries: HashSet::new(),
            after_d3: false,
            overlap: false,
            prefetch: None,
            lessons: Vec::new(),
            recoveries: Vec::new(),
            skip_after_fail: false,
            d3_risk: false,
            d3_hints: false,
            d3_choose: false,
            step_risks: Vec::new(),
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Off,
            subtask_programs: Vec::new(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        };
        let state = json!({
            "places": [
                {"name": "instruction point", "goal": {"pose": {"position": {"x": 0.0, "y": 0.0}}}},
                {"name": "kitchen", "goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}}
            ],
            "objects": {"kitchen": [{"id": "scene.object.99", "label": "cup"}]}
        });
        let served = mem.next(&state, 1).await.unwrap();
        // Merged `take it` (3 steps) + `bring it to me` (2 steps) into ONE 5-step sequence!
        let dos = crate::speculation::do_nodes(&served["rtdl"]);
        assert_eq!(dos.len(), 5);
        assert_eq!(mem.serving_clauses, vec![1, 2]);
    }

    #[test]
    fn lessons_section_selects_relevant_curated_lessons_within_budget() {
        let mut m = memory(
            "Take a bowl from the dishwasher",
            "Take a bowl from the dishwasher",
            vec![],
        );
        m.use_lessons = true;
        m.lessons = vec![
            Lesson {
                scope: "place".into(),
                key: "dishwasher".into(),
                rule: "Approach with goal_near and navigate before pick at the dishwasher.".into(),
                when: 10.0,
            },
            Lesson {
                scope: "object".into(),
                key: "food".into(),
                rule: "Irrelevant living room food lesson.".into(),
                when: 20.0,
            },
            Lesson {
                scope: "skill".into(),
                key: "place".into(),
                rule: "Return to the instruction point before handing to Adel.".into(),
                when: 15.0,
            },
        ];
        let state = json!({"rooms_of": {"dishwasher": "kitchen"}});
        let section = m.lessons_section(&state);
        assert!(section.contains("dishwasher"), "got: {section}");
        assert!(
            section.contains("Return to the instruction point"),
            "got: {section}"
        );
        assert!(
            !section.contains("Irrelevant living room"),
            "got: {section}"
        );
    }

    #[tokio::test]
    async fn cross_room_object_id_is_refused_and_curated_recovery_serves_after_failure() {
        let state = json!({
            "places": [
                {"name": "living room", "goal": {"pose": {"position": {"x": -3.0, "y": -4.0}}}},
                {"name": "dishwasher", "goal": {"pose": {"position": {"x": 1.8, "y": -6.6}}}}
            ],
            "objects": {
                "bedroom": [{"id": "scene.object.0126", "label": "rubiks_cube"}],
                "kitchen": [{"id": "scene.object.0271", "label": "bowl"}],
                "living room": [{"id": "scene.object.0300", "label": "instant_noodles"}]
            }
        });
        // Cross-room rubiks_cube must be rejected on a living room food command.
        let bad_seg = Segment {
            reply: json!({"rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "robonix/system/scene/goal_near", "args": {"object_id": "scene.object.0126"}, "bind": "g"},
                {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"var": "g", "path": ["goal"]}}},
                {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "rubiks_cube"}},
            ]}}).to_string(),
            labels: HashMap::from([("scene.object.0126".into(), "rubiks_cube".into())]),
            ..Default::default()
        };
        let mut m_bad = memory(
            "Find a toy in the bedroom then get it",
            "Find a food in the living room then get it",
            vec![bad_seg],
        );
        m_bad.curate = true;
        assert!(bind(&mut m_bad, &state).await.is_err());

        // Curated recovery serves after a failed pick at the dishwasher.
        let rec_seg = Segment {
            reply: json!({"rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "robonix/system/scene/goal_near", "args": {"object_id": "scene.object.0271"}, "bind": "g"},
                {"op": "do", "cap": "robonix/skill/navigation/navigate", "args": {"goal": {"var": "g", "path": ["goal"]}}},
                {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "bowl"}},
            ]}}).to_string(),
            op_ids: vec!["r-1".into(), "r-2".into(), "r-3".into()],
            contracts: vec![
                "robonix/system/scene/goal_near".into(),
                "robonix/skill/navigation/navigate".into(),
                "robonix/skill/manipulation/pick".into(),
            ],
            signature: vec!["ok".into(), "ok".into(), "ok".into()],
            labels: HashMap::from([("scene.object.0271".into(), "bowl".into())]),
            ..Default::default()
        };
        let mut m_rec = memory(
            "Take a bowl from the dishwasher and place it on the shelf",
            "Take a bowl from the dishwasher and place it on the laundry trash bin",
            vec![],
        );
        m_rec.curate = true;
        m_rec.use_recovery = true;
        m_rec.recoveries.push(Recovery {
            failed_contract: "pick".into(),
            place: "dishwasher".into(),
            command: "Take a bowl from the dishwasher and place it on the shelf".into(),
            segment: rec_seg,
            when: 10.0,
        });
        m_rec.run.push(Segment {
            contracts: vec!["robonix/skill/manipulation/pick".into()],
            signature: vec!["failed".into()],
            ..Default::default()
        });
        let served = m_rec.next(&state, 1).await.unwrap();
        assert_eq!(crate::speculation::do_nodes(&served["rtdl"]).len(), 3);
    }

    #[tokio::test]
    async fn prefetch_harvests_precomputed_choices_without_blocking() {
        let mut m = memory(
            "Find a cup in the kitchen",
            "Find a cup in the kitchen",
            vec![],
        );
        m.overlap = true;
        m.prefetch = Some(tokio::spawn(async {
            HashMap::from([(1usize, Some("Take: goal_near navigate pick".to_string()))])
        }));
        tokio::task::yield_now().await;
        m.drain_prefetch().await;
        assert_eq!(
            m.chosen.get(&1),
            Some(&Some("Take: goal_near navigate pick".to_string()))
        );
        assert!(m.prefetch.is_none());
    }

    #[tokio::test]
    async fn memory_backed_category_binding_resolves_without_t1() {
        let seg = Segment {
            reply: json!({"content": "", "rtdl": {"op": "sequence", "children": [
                {"op": "do", "cap": "robonix/system/scene/find", "args": {"label": "cup", "region": "kitchen"}},
                {"op": "do", "cap": "robonix/skill/manipulation/pick", "args": {"object": "cup"}},
            ]}}).to_string(),
            contracts: vec!["robonix/system/scene/find".into(), "robonix/skill/manipulation/pick".into()],
            signature: vec!["ok".into(), "ok".into()],
            places: HashMap::from([("kitchen".into(), (1.0, -5.0)), ("living room".into(), (-3.0, -4.0))]),
            ..Default::default()
        };
        let mut m = memory(
            "Find a cup in the kitchen then take it",
            "Find a food in the living room then take it",
            vec![seg],
        );
        m.curate = true;
        m.state_gate = true;
        m.lessons.push(Lesson {
            scope: "object".into(),
            key: "food".into(),
            rule: "In the living room, search for cornflakes as a concrete food label.".into(),
            when: 10.0,
        });
        let state = json!({
            "places": [
                {"name": "kitchen", "goal": {"pose": {"position": {"x": 1.0, "y": -5.0}}}},
                {"name": "living room", "goal": {"pose": {"position": {"x": -3.0, "y": -4.0}}}}
            ],
            "objects": {
                "living room": [
                    {"id": "scene.object.10", "label": "cornflakes", "restored": true},
                    {"id": "scene.object.11", "label": "instant_noodles", "restored": true}
                ]
            }
        });
        let (served, _) = bind(&mut m, &state).await.unwrap();
        assert_eq!(at(&served, 0)["label"], "cornflakes");
        assert_eq!(at(&served, 1)["object"], "cornflakes");
    }

    #[test]
    fn skip_after_fail_blocks_memory_after_failed_or_canceled_but_not_after_ok() {
        let mut mem = TaskMemory {
            mode: Mode::Clauses,
            command: "Find a fabric in the laundry then take it and throw it in the trash".into(),
            task_id: "T1".into(),
            messages: 1,
            tau: 0.72,
            aligned: vec![],
            run: vec![],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: vec![],
            programs: vec![],
            records: HashMap::new(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: vec![],
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: vec![],
            began_at: None,
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: true,
            use_recovery: true,
            tried_recoveries: HashSet::new(),
            after_d3: true,
            overlap: true,
            prefetch: None,
            lessons: vec![],
            recoveries: vec![],
            skip_after_fail: true,
            d3_risk: true,
            d3_hints: true,
            d3_choose: true,
            step_risks: vec![],
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Off,
            subtask_programs: Vec::new(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        };
        // Tree 0 cold start: never skipped
        assert!(!mem.skip_after_fail_triggered());
        // After a clean ok tree: allowed
        mem.run.push(Segment {
            signature: vec!["ok".into(), "ok".into()],
            ..Default::default()
        });
        assert!(!mem.skip_after_fail_triggered());
        // After a failed tree: skipped
        mem.run.push(Segment {
            signature: vec!["ok".into(), "failed".into()],
            ..Default::default()
        });
        assert!(mem.skip_after_fail_triggered());
        // After a canceled (read_set stopped) tree: skipped
        mem.run.last_mut().unwrap().signature = vec!["ok".into(), "canceled".into()];
        assert!(mem.skip_after_fail_triggered());
        // Disabled switch: never skipped
        mem.skip_after_fail = false;
        assert!(!mem.skip_after_fail_triggered());
    }

    #[test]
    fn d3_guidance_emits_risk_floors_concrete_hints_and_category_priors_for_placement() {
        let mut mem = TaskMemory {
            mode: Mode::Clauses,
            command: "Get a food from the coffee table and put it on the cooking table".into(),
            task_id: "T1".into(),
            messages: 1,
            tau: 0.72,
            aligned: vec![],
            run: vec![],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: vec![],
            programs: vec![],
            records: HashMap::new(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: vec![],
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: vec![],
            began_at: None,
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: true,
            use_recovery: true,
            tried_recoveries: HashSet::new(),
            after_d3: true,
            overlap: true,
            prefetch: None,
            lessons: vec![Lesson {
                scope: "object".into(),
                key: "food".into(),
                rule: "Use cornflakes as concrete food search label in living room.".into(),
                when: 1.0,
            }],
            recoveries: vec![],
            skip_after_fail: true,
            d3_risk: true,
            d3_hints: true,
            d3_choose: true,
            step_risks: vec![
                RiskStat {
                    contract: "place".into(),
                    place: "cooking table".into(),
                    failures: 2,
                    total: 2,
                },
                RiskStat {
                    contract: "stop".into(),
                    place: "living room".into(),
                    failures: 1,
                    total: 3,
                },
            ],
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Off,
            subtask_programs: Vec::new(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        };
        let state = json!({
            "objects": {
                "living room": [
                    {"id": "scene.object.0090", "label": "cornflakes", "restored": false},
                    {"id": "scene.object.0192", "label": "instant_noodles", "restored": false}
                ]
            },
            "rooms_of": {"coffee table": "living room", "cooking table": "kitchen"},
            "places": {"coffee table": [-2.32, -6.66], "cooking table": [0.27, -6.64]}
        });
        let plan = Plan {
            plan_id: "p1".into(),
            nodes: vec![RtdlNode {
                node_kind: RTDL_DO,
                op_id: "op-place".into(),
                description: "place on cooking table".into(),
                call: Some(CapabilityCall {
                    contract_id: "robonix/skill/manipulation/place".into(),
                    args_json: r#"{"target":"cooking table"}"#.into(),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let g = mem.d3_guidance(&plan, &state).expect("guidance emitted");
        let place_floor = g.op_failure_floors.get("op-place").copied().unwrap_or(0.0);
        assert!(
            place_floor >= 0.6,
            "expected high cooking table risk, got {place_floor}"
        );
        assert!(
            g.stop_rate_floor >= 0.25,
            "expected living room stop risk, got {}",
            g.stop_rate_floor
        );
        assert_eq!(
            g.category_priors.get("food").map(String::as_str),
            Some("cornflakes")
        );
        let sh = g.success_hint.as_deref().unwrap_or("");
        assert!(
            sh.contains("cornflakes"),
            "success_hint should name cornflakes: {sh}"
        );
        assert!(g.failure_hint.is_some(), "failure_hint should be populated");
        merge_step_risks(
            &mut mem.step_risks,
            vec![RiskStat {
                contract: "place".into(),
                place: "cooking table".into(),
                failures: 1,
                total: 1,
            }],
        );
        let updated = mem
            .step_risks
            .iter()
            .find(|r| r.contract == "place" && r.place == "cooking table")
            .unwrap();
        assert_eq!((updated.failures, updated.total), (3, 3));
    }

    #[test]
    fn curation_parses_and_remaps_subtasks_and_keeps_legacy_compat() {
        let ep = Episode {
            command: "The apple in the kitchen needs to go into the trash.".into(),
            when: 10.0,
            segments: vec![
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "tiago_camera.camera_snapshot", "args": {}},
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(1.0, -5.0)}},
                        {"op": "do", "cap": "scene.scene_find", "args": {"label": "apple", "region": "kitchen"}}
                    ]}}).to_string(),
                    op_ids: vec!["op-0".into(), "op-1".into(), "op-2".into()],
                    contracts: vec![
                        "robonix/primitive/camera/snapshot".into(),
                        "robonix/service/navigation/navigate".into(),
                        "robonix/system/scene/find".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into(), "ok".into()],
                    places: HashMap::from([("kitchen".into(), (1.0, -5.0))]),
                    robot: Some((0.0, 0.0)),
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(2.5, -5.5)}},
                        {"op": "do", "cap": "manipulation.manipulation_place", "args": {"target": "kitchen trash bin"}},
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(0.0, 0.0)}}
                    ]}}).to_string(),
                    op_ids: vec!["op-3".into(), "op-4".into(), "op-5".into()],
                    contracts: vec![
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/place".into(),
                        "robonix/service/navigation/navigate".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into(), "ok".into()],
                    places: HashMap::from([
                        ("kitchen trash bin".into(), (2.5, -5.5)),
                        ("instruction point".into(), (0.0, 0.0)),
                    ]),
                    robot: Some((1.0, -5.0)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        // Note: clauses::split returns empty on this free-form command!
        assert!(clauses::split(&ep.command).is_empty());

        let raw = r#"{
            "keep_episode": true,
            "segments": [
                {"tree": 0, "keep_steps": [0, 1, 2]},
                {"tree": 1, "keep_steps": [0, 1, 2]}
            ],
            "subtasks": [
                {"intent": "find", "summary": "find apple in kitchen",
                 "slots": [{"role": "object", "value": "apple"}, {"role": "source", "value": "kitchen"}, {"role": "object", "value": "scene.object.99"}],
                 "steps": [{"tree": 0, "steps": [1, 2]}]},
                {"intent": "place", "summary": "dispose in kitchen trash bin",
                 "slots": [{"role": "target", "value": "kitchen trash bin"}],
                 "steps": [{"tree": 1, "steps": [0, 1, 2]}]}
            ]
        }"#;
        let parsed = curation::parse_curator_json(raw).expect("curator json parses");
        let curated = curation::apply_curation(&ep, parsed);
        let kept = curated.episode.expect("kept episode");
        // Snapshot step 0 was stripped, so original steps [1, 2] remap cleanly to [0, 1]!
        assert_eq!(kept.segments[0].contracts.len(), 2);
        assert_eq!(kept.subtasks.len(), 2);
        assert_eq!(kept.subtasks[0].intent, "find");
        assert_eq!(kept.subtasks[0].parts, vec![(0, vec![0, 1])]);
        assert!(
            kept.subtasks[0]
                .slots
                .iter()
                .all(|s| !s.value.contains("scene.object."))
        );
        assert_eq!(kept.subtasks[1].intent, "place");
        assert_eq!(kept.subtasks[1].parts, vec![(1, vec![0, 1, 2])]);

        // Legacy Episode JSON without `subtasks` still deserializes and trace-extracts cleanly.
        let legacy_json = r#"{"episodes":[{"command":"The apple in the kitchen needs to go into the trash.","segments":[],"when":1.0}]}"#;
        let legacy_store: Store = serde_json::from_str(legacy_json).expect("legacy store parses");
        assert!(legacy_store.episodes[0].subtasks.is_empty());

        // Deterministic trace extraction works with ZERO English conjunctions/verbs.
        let trace_subtasks = subtasks::extract_from_trace(&kept);
        assert!(trace_subtasks.iter().any(|s| {
            s.intent == "find"
                && s.slots
                    .iter()
                    .any(|sl| sl.role == "object" && sl.value == "apple")
                && s.slots
                    .iter()
                    .any(|sl| sl.role == "source" && sl.value == "kitchen")
        }));
        assert!(trace_subtasks.iter().any(|s| {
            s.intent == "place"
                && s.slots
                    .iter()
                    .any(|sl| sl.role == "target" && sl.value == "kitchen trash bin")
        }));
        assert!(trace_subtasks.iter().any(|s| s.intent == "return_home"));
    }

    #[tokio::test]
    async fn freeform_natural_language_subtasks_match_and_bind_without_clauses() {
        let state = json!({
            "places": [
                {"id": "scene.region.kitchen", "name": "kitchen", "goal": goal(1.2, -6.0)},
                {"id": "scene.region.laundry", "name": "laundry", "goal": goal(-4.0, -1.0)},
                {"id": "scene.region.living", "name": "living room", "goal": goal(-3.7, -4.3)},
                {"id": "scene.poi.cabinet", "name": "cabinet", "goal": goal(-0.7, -3.1)},
                {"id": "scene.poi.coffee", "name": "coffee table", "goal": goal(-2.3, -6.7)},
                {"id": "scene.poi.dinner", "name": "dinner table", "goal": goal(1.6, -5.6)},
                {"id": "scene.poi.trash", "name": "kitchen trash bin", "goal": goal(2.5, -5.5)},
                {"id": "scene.poi.start", "name": "instruction point", "goal": goal(0.0, 0.0)}
            ],
            "rooms_of": {
                "cabinet": "kitchen",
                "coffee table": "living room",
                "dinner table": "kitchen",
                "kitchen trash bin": "kitchen"
            },
            "objects": {
                "kitchen": [
                    {"id": "scene.object.10", "label": "pepsi", "restored": true},
                    {"id": "scene.object.11", "label": "seaweed", "restored": true},
                    {"id": "scene.object.12", "label": "cabinet", "restored": true}
                ],
                "laundry": [
                    {"id": "scene.object.20", "label": "white_shirt", "restored": true}
                ],
                "living room": [
                    {"id": "scene.object.30", "label": "cornflakes", "restored": true}
                ]
            }
        });

        // Kept prior episodes (standard GPSR phrasings, NO subtasks field pre-populated).
        let ep_kitchen = Episode {
            command: "Find a peach in the kitchen then grasp it and place it on the coffee table".into(),
            when: 1.0,
            segments: vec![
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(1.2, -6.0)}},
                        {"op": "do", "cap": "scene.scene_find", "args": {"label": "peach", "region": "kitchen"}}
                    ]}}).to_string(),
                    op_ids: vec!["k0".into(), "k1".into()],
                    contracts: vec![
                        "robonix/service/navigation/navigate".into(),
                        "robonix/system/scene/find".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([("kitchen".into(), (1.2, -6.0))]),
                    robot: Some((0.0, 0.0)),
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(-2.3, -6.7)}},
                        {"op": "do", "cap": "manipulation.manipulation_place", "args": {"target": "coffee table"}},
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(0.0, 0.0)}}
                    ]}}).to_string(),
                    op_ids: vec!["k2".into(), "k3".into(), "k4".into()],
                    contracts: vec![
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/place".into(),
                        "robonix/service/navigation/navigate".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into(), "ok".into()],
                    places: HashMap::from([
                        ("coffee table".into(), (-2.3, -6.7)),
                        ("instruction point".into(), (0.0, 0.0)),
                    ]),
                    robot: Some((1.2, -6.0)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let ep_cabinet = Episode {
            command: "Get a red bull from the cabinet and give it to me".into(),
            when: 2.0,
            segments: vec![
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(-0.7, -3.1)}},
                        {"op": "do", "cap": "scene.scene_find", "args": {"label": "red_bull", "region": "kitchen"}}
                    ]}}).to_string(),
                    op_ids: vec!["c0".into(), "c1".into()],
                    contracts: vec![
                        "robonix/service/navigation/navigate".into(),
                        "robonix/system/scene/find".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([
                        ("cabinet".into(), (-0.7, -3.1)),
                        ("kitchen".into(), (1.2, -6.0)),
                    ]),
                    robot: Some((0.0, 0.0)),
                    ..Default::default()
                },
                Segment {
                    reply: json!({"rtdl": {"op": "sequence", "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(0.0, 0.0)}},
                        {"op": "do", "cap": "manipulation.manipulation_place", "args": {"target": "Adel"}}
                    ]}}).to_string(),
                    op_ids: vec!["c2".into(), "c3".into()],
                    contracts: vec![
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/place".into(),
                    ],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([("instruction point".into(), (0.0, 0.0))]),
                    robot: Some((-0.7, -3.1)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let ep_laundry = Episode {
            command: "Navigate to the laundry then locate a fabric and take it and place it on the coffee table".into(),
            when: 3.0,
            segments: vec![Segment {
                reply: json!({"rtdl": {"op": "sequence", "children": [
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(-4.0, -1.0)}},
                    {"op": "do", "cap": "scene.scene_find", "args": {"label": "blue_shirt", "region": "laundry"}}
                ]}}).to_string(),
                op_ids: vec!["l0".into(), "l1".into()],
                contracts: vec![
                    "robonix/service/navigation/navigate".into(),
                    "robonix/system/scene/find".into(),
                ],
                signature: vec!["ok".into(), "ok".into()],
                places: HashMap::from([("laundry".into(), (-4.0, -1.0))]),
                robot: Some((0.0, 0.0)),
                ..Default::default()
            }],
            subtasks: Vec::new(),
        };
        let kept = vec![ep_kitchen, ep_cabinet, ep_laundry];
        let sps = subtasks::index_programs(&kept);
        let recs = records(&[], &sps, &[]);

        // Case 0: Passive free-form command where clauses::split returns completely empty.
        let cmd0 = "The white shirt in the laundry needs to go on the coffee table.";
        assert!(clauses::split(cmd0).is_empty());
        let ent0 = subtasks::extract_entities(cmd0, &state, &kept, &[]);
        assert_eq!(ent0.objects, vec!["white shirt"]);
        assert_eq!(ent0.places, vec!["laundry", "coffee table"]);

        // Case 1: Inverted free-form command (clauses::split misparses as a single unmatchable Put).
        let cmd1 = "Put on the coffee table the white shirt that's in the laundry.";
        assert_eq!(clauses::split(cmd1).len(), 1);
        let ent1 = subtasks::extract_entities(cmd1, &state, &kept, &[]);
        assert_eq!(ent1.objects, vec!["white shirt"]);
        assert_eq!(ent1.places, vec!["coffee table", "laundry"]);
        let cands1 = subtasks::build_candidates(
            subtasks::Phase::Initial,
            &ent1,
            &sps,
            &state,
            &HashSet::new(),
        );
        // Both places appear as unambiguous mutually-exclusive T1 options (furniture not misread as object).
        assert_eq!(cands1.len(), 2);
        let laundry_goal = cands1
            .iter()
            .find(|c| c.place.as_deref() == Some("laundry"))
            .expect("laundry candidate");
        let ranked1 = subtasks::rank_programs_for_goal(laundry_goal, &sps, &kept, &recs, &state);
        assert!(!ranked1.is_empty());
        let mut mem1 = TaskMemory {
            mode: Mode::Clauses,
            command: cmd1.into(),
            task_id: "T1".into(),
            messages: 1,
            tau: 0.72,
            aligned: vec![],
            run: vec![],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: kept.clone(),
            programs: vec![],
            records: recs.clone(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: vec![],
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: vec![],
            began_at: Some((0.0, 0.0)),
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: true,
            use_recovery: true,
            tried_recoveries: HashSet::new(),
            after_d3: true,
            overlap: true,
            prefetch: None,
            lessons: vec![],
            recoveries: vec![],
            skip_after_fail: true,
            d3_risk: true,
            d3_hints: true,
            d3_choose: true,
            step_risks: vec![],
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Only,
            subtask_programs: sps.clone(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        };
        let reply1 = mem1
            .serve_ranked_subtask(subtasks::Phase::Initial, laundry_goal, ranked1, &state)
            .await
            .expect("instantiates white_shirt in laundry");
        let dos1 = crate::speculation::do_nodes(&reply1["rtdl"]);
        assert_eq!(dos1[1]["args"]["label"], json!("white_shirt"));
        assert_eq!(dos1[1]["args"]["region"], json!("laundry"));

        // Case 2: Furniture-to-furniture free-form command + disposal cue ("bin" -> "kitchen trash bin").
        let cmd2 = "Could you clear the pepsi sitting on the cabinet into the bin?";
        assert!(clauses::split(cmd2).is_empty());
        let ent2 = subtasks::extract_entities(cmd2, &state, &kept, &[]);
        assert_eq!(ent2.objects, vec!["pepsi"]);
        assert_eq!(ent2.places, vec!["cabinet", "kitchen trash bin"]);
        assert_eq!(ent2.trash_place.as_deref(), Some("kitchen trash bin"));
        // Initial phase excludes trash bin as search source when cabinet is present!
        let cands2 = subtasks::build_candidates(
            subtasks::Phase::Initial,
            &ent2,
            &sps,
            &state,
            &HashSet::new(),
        );
        assert_eq!(cands2.len(), 1);
        assert_eq!(cands2[0].place.as_deref(), Some("cabinet"));
        let ranked2 = subtasks::rank_programs_for_goal(&cands2[0], &sps, &kept, &recs, &state);
        mem1.command = cmd2.into();
        mem1.tried_subtasks.clear();
        let reply2 = mem1
            .serve_ranked_subtask(subtasks::Phase::Initial, &cands2[0], ranked2, &state)
            .await
            .expect("instantiates pepsi at cabinet");
        let dos2 = crate::speculation::do_nodes(&reply2["rtdl"]);
        assert_eq!(dos2[1]["args"]["label"], json!("pepsi"));
        assert_eq!(dos2[1]["args"]["region"], json!("kitchen"));

        // Case 3: Post-pick placement into dynamically mapped trash bin ("bin" -> "kitchen trash bin").
        let place_goal = subtasks::GoalCandidate {
            family: subtasks::IntentFamily::Place,
            description: "Go to 'kitchen trash bin' and place/dispose the held object there".into(),
            object: Some("pepsi".into()),
            place: Some("kitchen trash bin".into()),
        };
        let ranked3 = subtasks::rank_programs_for_goal(&place_goal, &sps, &kept, &recs, &state);
        mem1.tried_subtasks.clear();
        mem1.run.push(Segment {
            contracts: vec!["robonix/service/navigation/navigate".into()],
            signature: vec!["ok".into()],
            ..Default::default()
        });
        let reply3 = mem1
            .serve_ranked_subtask(subtasks::Phase::AfterPick, &place_goal, ranked3, &state)
            .await
            .expect("instantiates place at kitchen trash bin");
        let dos3 = crate::speculation::do_nodes(&reply3["rtdl"]);
        assert_eq!(dos3[1]["args"]["target"], json!("kitchen trash bin"));
    }

    #[test]
    fn tightened_d3_risk_skips_variable_navigate_and_decays_stale_recovery() {
        let mut mem = TaskMemory {
            mode: Mode::Clauses,
            command: "Navigate to the laundry then locate a fabric and take it and place it on the cooking table".into(),
            task_id: "T1".into(),
            messages: 1,
            tau: 0.72,
            aligned: vec![],
            run: vec![],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: vec![],
            programs: vec![],
            records: HashMap::new(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: vec![],
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: vec![],
            began_at: Some((0.0, 0.0)),
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: true,
            use_recovery: true,
            tried_recoveries: HashSet::new(),
            after_d3: true,
            overlap: true,
            prefetch: None,
            lessons: vec![],
            recoveries: vec![Recovery {
                failed_contract: "navigate".into(),
                place: "laundry".into(),
                command: "Navigate to the laundry".into(),
                segment: Segment::default(),
                when: 1.0,
            }],
            skip_after_fail: true,
            d3_risk: true,
            d3_hints: false,
            d3_choose: false,
            step_risks: vec![RiskStat {
                contract: "place".into(),
                place: "cooking table".into(),
                failures: 1,
                total: 1,
            }],
            failed_places: HashSet::from(["laundry".into()]),
            subtask_mode: SubtaskMode::Off,
            subtask_programs: Vec::new(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        };
        let state = json!({
            "places": [
                {"id": "scene.region.laundry", "name": "laundry", "goal": goal(-4.0, -1.0)},
                {"id": "scene.poi.cooking", "name": "cooking table", "goal": goal(0.3, -6.6)},
                {"id": "scene.poi.start", "name": "instruction point", "goal": goal(0.0, 0.0)}
            ],
            "rooms_of": {"cooking table": "kitchen"},
            "objects": {"laundry": []}
        });
        let plan = Plan {
            plan_id: "p2".into(),
            nodes: vec![
                // Dynamic variable-goal navigate (from goal_near): MUST NOT get laundry 0.35 floor!
                RtdlNode {
                    node_kind: RTDL_DO,
                    op_id: "op-nav-var".into(),
                    call: Some(CapabilityCall {
                        contract_id: "robonix/service/navigation/navigate".into(),
                        args_json: r#"{"goal":{"var":"approach","path":["goal"]}}"#.into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                // Return-home navigate (0,0): MUST NOT get laundry 0.35 floor!
                RtdlNode {
                    node_kind: RTDL_DO,
                    op_id: "op-nav-home".into(),
                    call: Some(CapabilityCall {
                        contract_id: "robonix/service/navigation/navigate".into(),
                        args_json: json!({"goal": goal(0.0, 0.0)}).to_string(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                // Literal navigate to laundry: gets 0.35 bootstrap while emp_total < 3.
                RtdlNode {
                    node_kind: RTDL_DO,
                    op_id: "op-nav-laundry".into(),
                    call: Some(CapabilityCall {
                        contract_id: "robonix/service/navigation/navigate".into(),
                        args_json: json!({"goal": goal(-4.0, -1.0)}).to_string(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                // Place at cooking table: MUST keep high failure floor (>= 0.5)!
                RtdlNode {
                    node_kind: RTDL_DO,
                    op_id: "op-place-cook".into(),
                    call: Some(CapabilityCall {
                        contract_id: "robonix/skill/manipulation/place".into(),
                        args_json: r#"{"target":"cooking table"}"#.into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let g = mem.d3_guidance(&plan, &state).expect("guidance");
        assert!(!g.op_failure_floors.contains_key("op-nav-var"));
        assert!(!g.op_failure_floors.contains_key("op-nav-home"));
        assert!(
            g.op_failure_floors
                .get("op-nav-laundry")
                .copied()
                .unwrap_or(0.0)
                >= 0.35
        );
        assert!(
            g.op_failure_floors
                .get("op-place-cook")
                .copied()
                .unwrap_or(0.0)
                >= 0.50
        );
        // Navigate recovery alone MUST NOT fabricate a stop_rate_floor!
        assert_eq!(g.stop_rate_floor, 0.0);

        // Once 5 clean laundry navigations accumulate, stale recovery floor decays to 0!
        mem.step_risks.push(RiskStat {
            contract: "navigate".into(),
            place: "laundry".into(),
            failures: 0,
            total: 5,
        });
        let g2 = mem
            .d3_guidance(&plan, &state)
            .expect("guidance after decay");
        assert!(!g2.op_failure_floors.contains_key("op-nav-laundry"));
        assert!(
            g2.op_failure_floors
                .get("op-place-cook")
                .copied()
                .unwrap_or(0.0)
                >= 0.50
        );
    }

    #[tokio::test]
    async fn subtask_pick_remaps_prior_find_op_id_and_refuses_when_missing() {
        let find_reply = json!({
            "content": "Finding pepsi.",
            "rtdl": {
                "op": "sequence",
                "children": [
                    {
                        "op": "do",
                        "op_id": "abcd-1",
                        "cap": "nav2.navigation_navigate",
                        "args": {"goal": goal(2.0, 1.0)}
                    },
                    {
                        "op": "do",
                        "op_id": "abcd-2",
                        "cap": "scene.scene_find",
                        "args": {"label": "pepsi", "region": "kitchen"}
                    }
                ]
            },
            "task_updates": []
        });
        let pick_reply = json!({
            "content": "Picking pepsi.",
            "rtdl": {
                "op": "sequence",
                "children": [
                    {
                        "op": "do",
                        "op_id": "abcd-3", "bind": "near",
                        "cap": "nav2.navigation_goal_near",
                        "args": {"target": {"var": "abcd-2", "path": "objects.0.pose"}}
                    },
                    {
                        "op": "do",
                        "op_id": "abcd-4",
                        "cap": "nav2.navigation_navigate",
                        "args": {"goal": {"var": "near", "path": "goal"}}
                    },
                    {
                        "op": "do",
                        "op_id": "abcd-5",
                        "cap": "manipulation.manipulation_pick",
                        "args": {"object_id": {"var": "abcd-2", "path": "objects.0.id"}}
                    }
                ]
            },
            "task_updates": []
        });
        let ep = Episode {
            command: "Move the pepsi from the kitchen to the table.".into(),
            when: 100.0,
            segments: vec![
                Segment {
                    reply: find_reply.to_string(),
                    contracts: vec![
                        "robonix/service/navigation/navigate".into(),
                        "robonix/system/scene/find".into(),
                    ],
                    op_ids: vec!["abcd-1".into(), "abcd-2".into()],
                    signature: vec!["ok".into(), "ok".into()],
                    places: HashMap::from([
                        ("kitchen".into(), (2.0, 1.0)),
                        ("table".into(), (4.0, 1.0)),
                    ]),
                    robot: Some((0.0, 0.0)),
                    ..Default::default()
                },
                Segment {
                    reply: pick_reply.to_string(),
                    contracts: vec![
                        "robonix/service/navigation/goal_near".into(),
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/pick".into(),
                    ],
                    op_ids: vec!["abcd-3".into(), "abcd-4".into(), "abcd-5".into()],
                    signature: vec!["ok".into(), "ok".into(), "ok".into()],
                    places: HashMap::from([
                        ("kitchen".into(), (2.0, 1.0)),
                        ("table".into(), (4.0, 1.0)),
                    ]),
                    robot: Some((2.0, 1.0)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let kept = vec![ep];
        let sps = subtasks::index_programs(&kept);
        let recs = records(&[], &sps, &[]);
        let mut mem = TaskMemory {
            mode: Mode::Clauses,
            command: "Move the cornflakes from the kitchen to the table.".into(),
            task_id: "T1".into(),
            messages: 1,
            tau: 0.72,
            aligned: vec![],
            run: vec![],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept: kept.clone(),
            programs: vec![],
            records: recs.clone(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: vec![],
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: vec![],
            began_at: Some((0.0, 0.0)),
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: true,
            use_recovery: true,
            tried_recoveries: HashSet::new(),
            after_d3: true,
            overlap: true,
            prefetch: None,
            lessons: vec![],
            recoveries: vec![],
            skip_after_fail: true,
            d3_risk: true,
            d3_hints: true,
            d3_choose: true,
            step_risks: vec![],
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Only,
            subtask_programs: sps.clone(),
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        };
        let state = json!({
            "places": {"kitchen": {"x": 2.0, "y": 1.0}, "table": {"x": 4.0, "y": 1.0}},
            "rooms_of": {},
            "objects": [{"id": "scene.object.0090", "label": "cornflakes", "place": "kitchen"}],
            "robot": {"x": 2.0, "y": 1.0}
        });
        let goal_cand = subtasks::GoalCandidate {
            family: subtasks::IntentFamily::Pick,
            object: Some("cornflakes".into()),
            place: None,
            description: "Approach and pick up the located 'cornflakes'".into(),
        };
        let ranked = subtasks::rank_programs_for_goal(&goal_cand, &sps, &kept, &recs, &state);
        assert!(!ranked.is_empty(), "expected a pick subtask candidate");

        // Case 1: current run's find returned empty -> MUST refuse (never bind to non-ok find).
        let now_find_reply = json!({
            "content": "Find cornflakes.",
            "rtdl": {
                "op": "sequence",
                "children": [
                    {"op": "do", "op_id": "beef-1", "cap": "nav2.navigation_navigate", "args": {"goal": goal(2.0, 1.0)}},
                    {"op": "do", "op_id": "beef-2", "cap": "scene.scene_find", "args": {"label": "cornflakes", "region": "kitchen"}}
                ]
            },
            "task_updates": []
        });
        mem.run = vec![Segment {
            reply: now_find_reply.to_string(),
            contracts: vec![
                "robonix/service/navigation/navigate".into(),
                "robonix/system/scene/find".into(),
            ],
            op_ids: vec!["beef-1".into(), "beef-2".into()],
            signature: vec!["ok".into(), "empty".into()],
            ..Default::default()
        }];
        let refused = mem
            .serve_ranked_subtask(
                subtasks::Phase::AfterFind,
                &goal_cand,
                ranked.clone(),
                &state,
            )
            .await;
        assert!(
            refused.is_none(),
            "must refuse pick when prior find was empty"
        );

        // Case 2: current run's find succeeded -> remaps abcd-2 -> beef-2 and serves cleanly!
        mem.tried_subtasks.clear();
        mem.run[0].signature = vec!["ok".into(), "ok".into()];
        mem.outputs.insert(
            "beef-2".into(),
            json!({"objects": [{"id": "scene.object.0090", "label": "cornflakes", "pose": {"x": 2.1, "y": 1.0}}]}).to_string(),
        );
        let served = mem
            .serve_ranked_subtask(subtasks::Phase::AfterFind, &goal_cand, ranked, &state)
            .await
            .expect("pick subtask should remap abcd-2 -> beef-2");
        let text = served["rtdl"].to_string();
        assert!(text.contains("beef-2"), "expected beef-2 in {text}");
        assert!(!text.contains("abcd-2"), "stale abcd-2 leaked into {text}");
    }

    fn make_test_subtask_mem(
        command: &str,
        kept: Vec<Episode>,
        sps: Vec<subtasks::SubtaskProgram>,
    ) -> TaskMemory {
        TaskMemory {
            mode: Mode::Clauses,
            command: command.into(),
            task_id: "T1".into(),
            messages: 1,
            tau: 0.72,
            aligned: vec![],
            run: vec![],
            outputs: HashMap::new(),
            labels_for: HashMap::new(),
            bound: HashMap::new(),
            kept,
            programs: vec![],
            records: HashMap::new(),
            chosen: HashMap::new(),
            serving_program: None,
            served_programs: vec![],
            serving: false,
            served_whole: false,
            stopped: None,
            whole_stopped: None,
            refused: HashSet::new(),
            tried: HashSet::new(),
            served_clauses: HashSet::new(),
            in_clause: None,
            serving_clauses: vec![],
            began_at: Some((0.0, 0.0)),
            curate: true,
            state_gate: true,
            merge_clauses: true,
            use_lessons: true,
            use_recovery: true,
            tried_recoveries: HashSet::new(),
            after_d3: true,
            overlap: true,
            prefetch: None,
            lessons: vec![],
            recoveries: vec![],
            skip_after_fail: true,
            d3_risk: true,
            d3_hints: true,
            d3_choose: true,
            step_risks: vec![],
            failed_places: HashSet::new(),
            subtask_mode: SubtaskMode::Only,
            subtask_programs: sps,
            tried_subtasks: HashSet::new(),
            served_subtask_phases: HashSet::new(),
            serving_subtask_phase: None,
            serving_subtask_shape: None,
            served_subtask_shapes: Vec::new(),
            subtask_prefetch: None,
            prefetched_subtasks: HashMap::new(),
        }
    }

    #[test]
    fn curation_preserves_snapshot_on_qa_episodes_but_strips_on_manipulation() {
        let mut places = HashMap::new();
        places.insert("cooking table".into(), (1.97, -3.79));
        let qa_seg = Segment {
            reply: json!({
                "content": "Inspect cooking table",
                "rtdl": {
                    "op": "sequence",
                    "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 1.97, "y": -3.79, "z": 0.0}}}}},
                        {"op": "do", "cap": "scene.scene_find", "args": {"label": "", "region": "kitchen"}},
                        {"op": "do", "cap": "tiago_camera.camera_snapshot", "args": {}}
                    ]
                }
            }).to_string(),
            contracts: vec![
                "robonix/service/navigation/navigate".into(),
                "robonix/system/scene/find".into(),
                "robonix/primitive/camera/snapshot".into(),
            ],
            signature: vec!["ok".into(), "ok".into(), "ok".into()],
            places: places.clone(),
            labels: HashMap::new(),
            robot: Some((0.0, 0.0)),
            ..Segment::default()
        };
        let qa_ep = Episode {
            command: "Tell me what is the biggest cleaning supply on the cooking table".into(),
            segments: vec![qa_seg],
            when: 1.0,
            subtasks: Vec::new(),
        };
        let curated_qa = curation::prune_deterministic(&qa_ep);
        let kept_qa = curated_qa.episode.expect("QA episode kept");
        assert_eq!(
            kept_qa.segments[0].contracts.len(),
            3,
            "snapshot kept on QA"
        );
        assert!(
            kept_qa.subtasks.iter().any(|s| s.intent == "inspect"),
            "QA episode extracts inspect subtask: {:?}",
            kept_qa.subtasks
        );

        let manip_seg = Segment {
            reply: json!({
                "content": "Approach and pick",
                "rtdl": {
                    "op": "sequence",
                    "children": [
                        {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 1.97, "y": -3.79, "z": 0.0}}}}},
                        {"op": "do", "cap": "tiago_camera.camera_snapshot", "args": {}},
                        {"op": "do", "cap": "manipulation.manipulation_pick", "args": {"object": "sponge"}}
                    ]
                }
            }).to_string(),
            contracts: vec![
                "robonix/service/navigation/navigate".into(),
                "robonix/primitive/camera/snapshot".into(),
                "robonix/skill/manipulation/pick".into(),
            ],
            signature: vec!["ok".into(), "ok".into(), "ok".into()],
            places,
            labels: HashMap::new(),
            robot: Some((0.0, 0.0)),
            ..Segment::default()
        };
        let manip_ep = Episode {
            command: "Get a sponge from the cooking table".into(),
            segments: vec![manip_seg],
            when: 2.0,
            subtasks: Vec::new(),
        };
        let curated_m = curation::prune_deterministic(&manip_ep);
        let kept_m = curated_m.episode.expect("manip episode kept");
        assert_eq!(
            kept_m.segments[0].contracts.len(),
            2,
            "snapshot still stripped on manipulation"
        );
    }

    #[tokio::test]
    async fn qa_inspect_and_people_meet_reuse_object_priors_and_third_person_deliver() {
        let state = json!({
            "robot": {"x": 0.0, "y": 0.0},
            "places": [
                {"name": "kitchen", "id": "scene.region.k", "goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 1.5, "y": -3.0, "z": 0.0}}}},
                {"name": "laundry", "id": "scene.region.l", "goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": -3.0, "y": 3.0, "z": 0.0}}}},
                {"name": "living room", "id": "scene.region.lr", "goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": -2.5, "y": -3.0, "z": 0.0}}}},
                {"name": "cabinet", "id": "scene.region.cab", "goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 0.9, "y": -0.3, "z": 0.0}}}},
                {"name": "dishwasher", "id": "scene.region.dw", "goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 3.5, "y": -3.8, "z": 0.0}}}},
                {"name": "coffee table", "id": "scene.region.ct", "goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": -0.6, "y": -3.8, "z": 0.0}}}}
            ],
            "rooms_of": {
                "cabinet": "kitchen",
                "dishwasher": "kitchen",
                "coffee table": "living room"
            },
            "objects": {
                "kitchen": [{"id": "scene.object.1", "label": "red_bull"}, {"id": "scene.object.2", "label": "plate"}],
                "living room": [{"id": "scene.object.3", "label": "cornflakes"}]
            }
        });
        let mut places_map = HashMap::new();
        places_map.insert("kitchen".into(), (1.5, -3.0));
        places_map.insert("laundry".into(), (-3.0, 3.0));
        places_map.insert("living room".into(), (-2.5, -3.0));
        places_map.insert("cabinet".into(), (0.9, -0.3));
        places_map.insert("dishwasher".into(), (3.5, -3.8));
        places_map.insert("coffee table".into(), (-0.6, -3.8));

        let ep_furn = Episode {
            command: "You are at the instruction point:\nGet a red bull from the cabinet and give it to me".into(),
            segments: vec![Segment {
                reply: json!({
                    "content": "Go to cabinet",
                    "rtdl": {
                        "op": "sequence",
                        "children": [
                            {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 0.9, "y": -0.3, "z": 0.0}}}}},
                            {"op": "do", "cap": "scene.scene_find", "args": {"label": "red_bull", "region": "kitchen"}}
                        ]
                    }
                }).to_string(),
                contracts: vec!["robonix/service/navigation/navigate".into(), "robonix/system/scene/find".into()],
                signature: vec!["ok".into(), "ok".into()],
                places: places_map.clone(),
                labels: HashMap::new(),
                robot: Some((0.0, 0.0)),
                ..Segment::default()
            }],
            when: 1.0,
            subtasks: Vec::new(),
        };
        let ep_room = Episode {
            command: "You are at the instruction point:\nNavigate to the kitchen then locate a dish and take it and bring it to me".into(),
            segments: vec![Segment {
                reply: json!({
                    "content": "Go to kitchen",
                    "rtdl": {
                        "op": "sequence",
                        "children": [
                            {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"header": {"frame_id": "map"}, "pose": {"position": {"x": 1.5, "y": -3.0, "z": 0.0}}}}},
                            {"op": "do", "cap": "scene.scene_find", "args": {"label": "cup", "region": "kitchen"}}
                        ]
                    }
                }).to_string(),
                contracts: vec!["robonix/service/navigation/navigate".into(), "robonix/system/scene/find".into()],
                signature: vec!["ok".into(), "ok".into()],
                places: places_map,
                labels: HashMap::new(),
                robot: Some((0.0, 0.0)),
                ..Segment::default()
            }],
            when: 2.0,
            subtasks: Vec::new(),
        };

        let kept = vec![ep_furn, ep_room];
        let sps = subtasks::index_programs(&kept);
        let recs = HashMap::new();

        // 1. QA Inspect cross-room (cabinet in kitchen -> coffee table in living room)
        let cmd_qa = "You are at the instruction point:\nTell me what is the thinnest object on the coffee table";
        let ent_qa = subtasks::extract_entities(cmd_qa, &state, &kept, &[]);
        assert!(ent_qa.asks_qa);
        assert_eq!(ent_qa.places, vec!["coffee table"]);
        let cands_qa = subtasks::build_candidates(
            subtasks::Phase::Initial,
            &ent_qa,
            &sps,
            &state,
            &HashSet::new(),
        );
        let inspect_goal = cands_qa
            .iter()
            .find(|c| c.family == subtasks::IntentFamily::Inspect)
            .expect("QA inspect candidate");
        let ranked_qa = subtasks::rank_programs_for_goal(inspect_goal, &sps, &kept, &recs, &state);
        assert!(!ranked_qa.is_empty(), "QA inspect matched furniture prior");
        let mut mem_qa = make_test_subtask_mem(cmd_qa, kept.clone(), sps.clone());
        let served_qa = mem_qa
            .serve_ranked_subtask(subtasks::Phase::Initial, inspect_goal, ranked_qa, &state)
            .await
            .expect("QA inspect tree instantiated cleanly");
        let dos_qa = crate::speculation::do_nodes(&served_qa["rtdl"]);
        assert_eq!(
            dos_qa.len(),
            2,
            "pure navigate + camera_snapshot without wildcard scene_find"
        );
        assert_eq!(dos_qa[0]["cap"], json!("nav2.navigation_navigate"));
        assert_eq!(
            dos_qa[0]["args"]["goal"]["pose"]["position"]["x"],
            json!(-0.6)
        );
        assert_eq!(dos_qa[1]["cap"], json!("tiago_camera.camera_snapshot"));

        // 1b. Native curated QA Inspect episode (`navigate + camera_snapshot`) reuses cleanly across furniture
        let mut ep_qa = Episode {
            command: cmd_qa.into(),
            segments: vec![Segment {
                reply: served_qa.to_string(),
                contracts: vec![
                    "robonix/service/navigation/navigate".into(),
                    "robonix/primitive/camera/snapshot".into(),
                ],
                signature: vec!["ok".into(), "ok".into()],
                places: kept[0].segments[0].places.clone(),
                labels: HashMap::new(),
                robot: Some((0.0, 0.0)),
                ..Segment::default()
            }],
            when: 3.0,
            subtasks: Vec::new(),
        };
        ep_qa.subtasks = subtasks::extract_from_trace(&ep_qa);
        assert!(
            ep_qa.subtasks.iter().any(|s| s.intent == "inspect"),
            "extract_from_trace should label navigate+snapshot as inspect: {:?}",
            ep_qa.subtasks
        );
        let kept_with_qa = vec![ep_qa];
        let sps_qa = subtasks::index_programs(&kept_with_qa);
        let cmd_qa2 = "You are at the instruction point:
Tell me what is the largest object on the dishwasher";
        let ent_qa2 = subtasks::extract_entities(cmd_qa2, &state, &kept_with_qa, &[]);
        let cands_qa2 = subtasks::build_candidates(
            subtasks::Phase::Initial,
            &ent_qa2,
            &sps_qa,
            &state,
            &HashSet::new(),
        );
        let inspect_goal2 = cands_qa2
            .iter()
            .find(|c| c.family == subtasks::IntentFamily::Inspect)
            .expect("second QA inspect candidate");
        let ranked_qa2 =
            subtasks::rank_programs_for_goal(inspect_goal2, &sps_qa, &kept_with_qa, &recs, &state);
        assert!(
            !ranked_qa2.is_empty(),
            "native inspect template matched dishwasher"
        );
        let mut mem_qa2 = make_test_subtask_mem(cmd_qa2, kept_with_qa, sps_qa);
        let served_qa2 = mem_qa2
            .serve_ranked_subtask(subtasks::Phase::Initial, inspect_goal2, ranked_qa2, &state)
            .await
            .expect("native inspect template instantiated cleanly");
        let dos_qa2 = crate::speculation::do_nodes(&served_qa2["rtdl"]);
        assert_eq!(
            dos_qa2.len(),
            2,
            "native inspect stays navigate + camera_snapshot"
        );
        assert_eq!(
            dos_qa2[0]["args"]["goal"]["pose"]["position"]["x"],
            json!(3.5)
        );
        assert_eq!(dos_qa2[1]["cap"], json!("tiago_camera.camera_snapshot"));

        // 1c. Room-only prior (`kitchen` center) reused for furniture QA (`dishwasher`) binds exact furniture pose!
        let kept_room_only = vec![kept[1].clone()];
        let sps_ro = subtasks::index_programs(&kept_room_only);
        let ranked_ro = subtasks::rank_programs_for_goal(
            inspect_goal2,
            &sps_ro,
            &kept_room_only,
            &recs,
            &state,
        );
        assert!(
            !ranked_ro.is_empty(),
            "room-only prior matched furniture QA"
        );
        let mut mem_ro = make_test_subtask_mem(cmd_qa2, kept_room_only, sps_ro);
        let served_ro = mem_ro
            .serve_ranked_subtask(subtasks::Phase::Initial, inspect_goal2, ranked_ro, &state)
            .await
            .expect("room-only prior instantiated for furniture QA");
        let dos_ro = crate::speculation::do_nodes(&served_ro["rtdl"]);
        assert_eq!(dos_ro.len(), 2);
        assert_eq!(
            dos_ro[0]["args"]["goal"]["pose"]["position"]["x"],
            json!(3.5),
            "must go to dishwasher, not kitchen center"
        );
        assert_eq!(dos_ro[1]["cap"], json!("tiago_camera.camera_snapshot"));

        // 2. People Meet cold-start from room prior (kitchen -> laundry)
        let cmd_meet = "You are at the instruction point:\nSalute Morgan in the laundry and tell the day of the month";
        let ent_meet = subtasks::extract_entities(cmd_meet, &state, &kept, &[]);
        assert!(ent_meet.asks_meet);
        assert_eq!(ent_meet.people, vec!["morgan"]);
        assert_eq!(ent_meet.places, vec!["laundry"]);
        let cands_meet = subtasks::build_candidates(
            subtasks::Phase::Initial,
            &ent_meet,
            &sps,
            &state,
            &HashSet::new(),
        );
        let meet_goal = cands_meet
            .iter()
            .find(|c| c.family == subtasks::IntentFamily::Meet)
            .expect("People meet candidate");
        let ranked_meet = subtasks::rank_programs_for_goal(meet_goal, &sps, &kept, &recs, &state);
        assert!(!ranked_meet.is_empty(), "People meet matched room prior");
        let mut mem_meet = make_test_subtask_mem(cmd_meet, kept.clone(), sps.clone());
        let served_meet = mem_meet
            .serve_ranked_subtask(subtasks::Phase::Initial, meet_goal, ranked_meet, &state)
            .await
            .expect("People meet tree instantiated cleanly");
        let dos_meet = crate::speculation::do_nodes(&served_meet["rtdl"]);
        assert_eq!(
            dos_meet[0]["args"]["goal"]["pose"]["position"]["x"],
            json!(-3.0)
        );
        assert_eq!(dos_meet[1]["args"]["label"], json!("person"));
        assert_eq!(dos_meet[1]["args"]["region"], json!("laundry"));

        // 3. Third-person delivery at AfterPick ("bring it to Simone in the living room")
        let cmd_3p = "You are at the instruction point:\nLocate a toothpaste in the kitchen then get it and bring it to Simone in the living room";
        let ent_3p = subtasks::extract_entities(cmd_3p, &state, &kept, &[]);
        assert_eq!(ent_3p.people, vec!["simone"]);
        let cands_3p = subtasks::build_candidates(
            subtasks::Phase::AfterPick,
            &ent_3p,
            &sps,
            &state,
            &HashSet::new(),
        );
        assert!(
            cands_3p
                .iter()
                .any(|c| c.family == subtasks::IntentFamily::Meet
                    && c.place.as_deref() == Some("living room")),
            "3rd-person deliver offers Meet(living room): {:?}",
            cands_3p
        );
    }

    #[tokio::test]
    async fn d3_opt_fused_pick_deliver_pick_place_fast_path_and_strip_nav() {
        let state = json!({
            "scene": {"state": {"pose_known": true, "x": 1.2, "y": -6.0}},
            "places": [
                {"name": "instruction point", "goal": goal(0.0, 0.0)},
                {"name": "kitchen", "goal": goal(1.2, -6.0)},
                {"name": "laundry", "goal": goal(-5.4, -0.4)},
                {"name": "coffee table", "goal": goal(-2.3, -6.7)},
                {"name": "kitchen trash bin", "goal": goal(2.2, -4.1)},
            ],
            "rooms_of": {
                "coffee table": "living room",
                "kitchen trash bin": "kitchen",
            },
            "objects": {
                "kitchen": [
                    {"id": "scene.object.0230", "label": "pepsi"},
                    {"id": "scene.object.0272", "label": "cup"},
                ],
                "laundry": [
                    {"id": "scene.object.0149", "label": "hand_towel"},
                ],
            },
        });
        let ep_places: HashMap<String, Point> = [
            ("instruction point".into(), (0.0, 0.0)),
            ("kitchen".into(), (1.2, -6.0)),
            ("laundry".into(), (-5.4, -0.4)),
            ("coffee table".into(), (-2.3, -6.7)),
            ("kitchen trash bin".into(), (2.2, -4.1)),
        ]
        .into_iter()
        .collect();

        // Episode A: goal_near -> nav(var) -> pick -> nav(home) -> place(Adel) (pick_deliver)
        let seg1_deliver = json!({
            "content": "Pick and deliver",
            "rtdl": {
                "op": "sequence",
                "children": [
                    {"op": "do", "cap": "scene.scene_goal_near", "args": {"object_id": {"var": "aaaa-2", "path": ["objects", 0, "id"]}}, "bind": "approach"},
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"var": "approach", "path": ["goal"]}}},
                    {"op": "do", "cap": "manipulation.manipulation_pick", "args": {"object": "pepsi"}},
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(0.0, 0.0)}},
                    {"op": "do", "cap": "manipulation.manipulation_place", "args": {"target": "Adel"}},
                ]
            },
            "task_updates": [],
        });
        // Episode B: goal_near -> nav(var) -> pick -> nav(trash) -> place(trash) -> nav(home) (pick_place)
        let seg1_place = json!({
            "content": "Pick, trash, and return",
            "rtdl": {
                "op": "sequence",
                "children": [
                    {"op": "do", "cap": "scene.scene_goal_near", "args": {"object_id": {"var": "bbbb-2", "path": ["objects", 0, "id"]}}, "bind": "approach"},
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"var": "approach", "path": ["goal"]}}},
                    {"op": "do", "cap": "manipulation.manipulation_pick", "args": {"object": "pepsi"}},
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(2.2, -4.1)}},
                    {"op": "do", "cap": "manipulation.manipulation_place", "args": {"target": "kitchen trash bin"}},
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(0.0, 0.0)}},
                ]
            },
            "task_updates": [],
        });
        let seg0_find = |op_id: &str| {
            Segment {
            reply: json!({
                "content": "Find",
                "rtdl": {"op": "sequence", "children": [
                    {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(1.2, -6.0)}},
                    {"op": "do", "cap": "scene.scene_find", "args": {"label": "pepsi", "region": "kitchen"}},
                ]},
                "task_updates": [],
            })
            .to_string(),
            contracts: vec![
                "robonix/service/navigation/navigate".into(),
                "robonix/system/scene/find".into(),
            ],
            op_ids: vec!["nav-0".into(), op_id.into()],
            signature: vec!["ok".into(), "ok".into()],
            places: ep_places.clone(),
            robot: Some((0.0, 0.0)),
            ..Default::default()
        }
        };

        let ep_deliver = Episode {
            command: "Locate a pepsi in the kitchen then get it and bring it to me".into(),
            when: 1.0,
            segments: vec![
                seg0_find("aaaa-2"),
                Segment {
                    reply: seg1_deliver.to_string(),
                    contracts: vec![
                        "robonix/system/scene/goal_near".into(),
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/pick".into(),
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/place".into(),
                    ],
                    op_ids: vec![
                        "d1".into(),
                        "d2".into(),
                        "d3".into(),
                        "d4".into(),
                        "d5".into(),
                    ],
                    signature: vec!["ok".into(); 5],
                    places: ep_places.clone(),
                    robot: Some((1.2, -6.0)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };
        let ep_place = Episode {
            command: "Find a drink in the kitchen then fetch it and throw it in the trash".into(),
            when: 2.0,
            segments: vec![
                seg0_find("bbbb-2"),
                Segment {
                    reply: seg1_place.to_string(),
                    contracts: vec![
                        "robonix/system/scene/goal_near".into(),
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/pick".into(),
                        "robonix/service/navigation/navigate".into(),
                        "robonix/skill/manipulation/place".into(),
                        "robonix/service/navigation/navigate".into(),
                    ],
                    op_ids: vec![
                        "p1".into(),
                        "p2".into(),
                        "p3".into(),
                        "p4".into(),
                        "p5".into(),
                        "p6".into(),
                    ],
                    signature: vec!["ok".into(); 6],
                    places: ep_places.clone(),
                    robot: Some((1.2, -6.0)),
                    ..Default::default()
                },
            ],
            subtasks: Vec::new(),
        };

        let kept = vec![ep_deliver, ep_place];
        let sps = subtasks::index_programs(&kept);
        assert!(
            sps.iter().any(|p| p.intent == "pick_deliver"),
            "must index pick_deliver"
        );
        assert!(
            sps.iter().any(|p| p.intent == "pick_place"),
            "must index pick_place"
        );

        // 1. AfterFind on a user-delivery command selects fused PickDeliver + fast-paths in 0ms.
        let cmd_del = "Get a cup from the kitchen and give it to me";
        let ent_del = subtasks::extract_entities(cmd_del, &state, &kept, &[]);
        let run_find = vec![seg0_find("cccc-2")];
        let mut outputs = HashMap::new();
        outputs.insert(
            "cccc-2".into(),
            json!({"objects": [{"id": "scene.object.0272", "label": "cup"}]}).to_string(),
        );
        let cands_del = subtasks::build_candidates_for_run(
            cmd_del,
            subtasks::Phase::AfterFind,
            &ent_del,
            &sps,
            &state,
            &HashSet::new(),
            &run_find,
            &outputs,
        );
        assert_eq!(cands_del.len(), 1);
        assert_eq!(cands_del[0].family, subtasks::IntentFamily::PickDeliver);
        assert!(subtasks::can_fast_select_single(
            cmd_del,
            subtasks::Phase::AfterFind,
            &ent_del,
            &cands_del[0]
        ));

        // 2. AfterFind on a category + furniture command resolves category -> hand_towel and emits PickPlace.
        let cmd_pl = "Navigate to the laundry then locate a fabric and take it and place it on the coffee table";
        let ent_pl = subtasks::extract_entities(cmd_pl, &state, &kept, &[]);
        let mut out_towel = HashMap::new();
        out_towel.insert(
            "cccc-2".into(),
            json!({"objects": [{"id": "scene.object.0149", "label": "hand_towel"}]}).to_string(),
        );
        let cands_pl = subtasks::build_candidates_for_run(
            cmd_pl,
            subtasks::Phase::AfterFind,
            &ent_pl,
            &sps,
            &state,
            &HashSet::new(),
            &run_find,
            &out_towel,
        );
        assert_eq!(cands_pl.len(), 1);
        assert_eq!(cands_pl[0].family, subtasks::IntentFamily::PickPlace);
        assert_eq!(cands_pl[0].object.as_deref(), Some("hand towel"));
        assert_eq!(cands_pl[0].place.as_deref(), Some("coffee table"));

        // Instantiate fused PickPlace end-to-end (rebinds now-find, hand_towel, coffee table, keeps return_home).
        let recs = records(&[], &sps, &[]);
        let ranked_pl = subtasks::rank_programs_for_goal(&cands_pl[0], &sps, &kept, &recs, &state);
        assert!(!ranked_pl.is_empty());
        let mut mem = make_test_subtask_mem(cmd_pl, kept.clone(), sps.clone());
        mem.run = run_find.clone();
        mem.outputs = out_towel;
        let served_pl = mem
            .serve_ranked_subtask(subtasks::Phase::AfterFind, &cands_pl[0], ranked_pl, &state)
            .await
            .expect("fused pick_place must instantiate");
        let dos_pl = crate::speculation::do_nodes(&served_pl["rtdl"]);
        assert_eq!(
            dos_pl.len(),
            6,
            "goal_near + nav + pick + nav + place + return_home"
        );
        assert_eq!(dos_pl[2]["args"]["object"], json!("hand_towel"));
        assert_eq!(dos_pl[4]["args"]["target"], json!("coffee table"));
        assert!(served_pl["rtdl"].to_string().contains("cccc-2"));

        // 3. QA AfterFind must NOT offer Pick.
        let cmd_qa = "Tell me how many fabrics there are on the coffee table";
        let ent_qa = subtasks::extract_entities(cmd_qa, &state, &kept, &[]);
        let cands_qa = subtasks::build_candidates_for_run(
            cmd_qa,
            subtasks::Phase::AfterFind,
            &ent_qa,
            &sps,
            &state,
            &HashSet::new(),
            &run_find,
            &outputs,
        );
        assert!(
            cands_qa.is_empty(),
            "QA tasks must never offer pick in AfterFind"
        );

        // 4. `can_fast_select_single` rejects follow/guide commands.
        let cmd_follow = "Meet Morgan in the laundry and follow her to the kitchen";
        let dummy_cand = subtasks::GoalCandidate {
            family: subtasks::IntentFamily::ReturnHome,
            description: "Return to the instruction point".into(),
            object: None,
            place: None,
        };
        assert!(!subtasks::can_fast_select_single(
            cmd_follow,
            subtasks::Phase::AfterMeet,
            &ent_del,
            &dummy_cand
        ));

        // 5. `strip_redundant_leading_nav` strips static nav <= 1.25m, preserves dynamic nav & far nav.
        let mut near_static = json!({
            "op": "sequence",
            "children": [
                {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(1.5, -5.8)}},
                {"op": "do", "cap": "manipulation.manipulation_pick", "args": {"object": "cup"}},
            ]
        });
        assert!(strip_redundant_leading_nav(&mut near_static, &state));
        assert_eq!(near_static["children"].as_array().unwrap().len(), 1);

        let mut far_static = json!({
            "op": "sequence",
            "children": [
                {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": goal(-5.4, -0.4)}},
                {"op": "do", "cap": "manipulation.manipulation_pick", "args": {"object": "cup"}},
            ]
        });
        assert!(!strip_redundant_leading_nav(&mut far_static, &state));
        assert_eq!(far_static["children"].as_array().unwrap().len(), 2);

        let mut dyn_nav = json!({
            "op": "sequence",
            "children": [
                {"op": "do", "cap": "nav2.navigation_navigate", "args": {"goal": {"var": "approach", "path": ["goal"]}}},
                {"op": "do", "cap": "manipulation.manipulation_pick", "args": {"object": "cup"}},
            ]
        });
        assert!(!strip_redundant_leading_nav(&mut dyn_nav, &state));
    }
}
