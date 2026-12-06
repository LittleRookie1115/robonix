//! Template-free subtask abstraction, grounded entity extraction, and semantic
//! slot-based program matching for D2 task memory.
//!
//! Unlike [`super::clauses`], which splits English commands on fixed conjunctions
//! (`then`/`and`) and a fixed verb table, this module:
//! 1. Abstracts stored curated episodes into capability-grounded parameterized
//!    [`Subtask`]s (`intent`, typed entity [`Slot`]s, and self-contained RTDL
//!    step slices) — emitted by off-critical-path slow-model curation or derived
//!    directly from the executed capability trace when loading legacy stores.
//! 2. Extracts candidate entity mentions on incoming free-form commands directly
//!    from live Scene state (`places`, `rooms_of`, `objects`) and memory labels.
//! 3. Uses the calibrated T1 decision model (`speculation::decide`) to select
//!    the single grounded next subtask (or `"none"` for unsupported intents),
//!    then binds slots into standard `(old, new)` spans fed through the existing
//!    `instantiate`, `memory_state_gate`, and `read_set` verification pipeline.

use super::curation::Lesson;
use super::{
    CATEGORY_WORDS, Episode, HOME_M, Point, Record, SAME_GOAL_M, Segment, Spans, at_place, clauses,
    collect_label_args, contains_word, distance, ids_in, is_category_word, names_person,
    norm_label, occurrences, places_listed, robot_at, serves_alone, short_contract,
};
use crate::watch::position;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

/// Static household/arena fixtures that Scene may list under `objects` for
/// perception anchoring, excluded from candidate pickable objects unless
/// explicitly picked in a stored episode.
const FURNITURE_WORDS: &[&str] = &[
    "bed",
    "bedroom plant",
    "cabinet",
    "chair",
    "coat rack",
    "coffee table",
    "cooking table",
    "counter",
    "dinner chair",
    "dinner table",
    "dishwasher",
    "kitchen trash bin",
    "laundry table",
    "laundry trash bin",
    "living room plant",
    "nightstand",
    "person",
    "plant",
    "potted plant",
    "refrigerator",
    "shelf",
    "sink",
    "sofa",
    "table",
    "trash bin",
    "tv",
    "tv stand",
    "washing machine",
];

/// Disposal cues that dynamically map to any map place whose name contains
/// `"trash"` or `"bin"` (if the map defines one).
const DISPOSAL_CUES: &[&str] = &[
    "trash can",
    "garbage can",
    "throw away",
    "get rid of",
    "dispose of",
    "trash",
    "garbage",
    "rubbish",
    "bin",
];

/// Conversational cues indicating delivery back to the user/operator.
const USER_CUES: &[&str] = &[
    "to me",
    "for me",
    "hand me",
    "bring me",
    "give me",
    "pass me",
    "fetch me",
    "get me",
    "over here",
    "back here",
    "operator",
];

/// The person names GPSR publishes to teams before the competition (RoboCup@Home
/// Incheon 2026 `names/names.md`), the way it publishes objects and locations; names
/// stored in kept episodes are added at run time.
const KNOWN_PEOPLE: &[&str] = &[
    "adel", "angel", "axel", "charlie", "jane", "jules", "morgan", "paris", "robin", "simone",
];

/// Conversational cues indicating a scene inspection / QA / counting / comparison command.
const QA_CUES: &[&str] = &[
    "how many",
    "biggest",
    "largest",
    "smallest",
    "thinnest",
    "heaviest",
    "lightest",
    "tallest",
    "widest",
    "tell me what",
    "tell me how",
    "what is the",
    "count",
    "which object",
    "which item",
];

/// Conversational cues indicating a meet / greet / person-interaction command.
const MEET_CUES: &[&str] = &[
    "salute",
    "greet",
    "meet",
    "introduce",
    "tell",
    "say",
    "talk",
    "speak",
];

/// A typed entity slot bound in a parameterized [`Subtask`].
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    /// Semantic role: `"object"`, `"source"`, `"target"`, `"person"`, `"place"`.
    pub(super) role: String,
    /// Lowercase normalized surface value (no `scene.object.*` IDs or raw coordinates).
    pub(super) value: String,
}

/// A template-free, parameterized subtask abstracted from a curated episode.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub(super) struct Subtask {
    /// Canonical intent: `"find"`, `"pick"`, `"retrieve"`, `"place"`, `"deliver"`,
    /// `"go"`, `"interact"`, `"follow"`, `"return_home"`.
    pub(super) intent: String,
    /// Concise human-readable summary of what the subtask accomplishes.
    #[serde(default)]
    pub(super) summary: String,
    /// Grounded entity slots referenced by this subtask's steps.
    #[serde(default)]
    pub(super) slots: Vec<Slot>,
    /// Slices of the owning episode's kept segments: `(segment_index, step_indices)`.
    #[serde(default)]
    pub(super) parts: Vec<(usize, Vec<usize>)>,
}

/// Indexed executable subtask program built from a kept [`Episode`].
#[derive(Clone, Debug)]
pub(super) struct SubtaskProgram {
    /// Owning episode index into `TaskMemory::kept`.
    pub(super) episode: usize,
    /// Canonical intent (`"find"`, `"retrieve"`, `"pick"`, `"place"`, `"deliver"`, `"go"`, `"return_home"`).
    pub(super) intent: String,
    /// Typed slots carried by this program.
    pub(super) slots: Vec<Slot>,
    /// Single or multi-segment RTDL slices `(segment_index, step_indices)`.
    pub(super) parts: Vec<(usize, Vec<usize>)>,
    /// Shape key shared with `Record` accounting (`"subtask:<intent>: <caps>"`).
    pub(super) shape: String,
    /// Primary normalized place associated with this program (for local reliability scoring).
    pub(super) place: String,
}

/// Entities extracted from a free-form command against live Scene state and memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct GroundedEntities {
    /// Map places/rooms mentioned (in order of appearance, deduplicated).
    pub(super) places: Vec<String>,
    /// Concrete objects or category words mentioned (in order of appearance).
    pub(super) objects: Vec<String>,
    /// Person names mentioned directly in the command line (in order of appearance).
    pub(super) people: Vec<String>,
    /// Whether the command asks to deliver/bring something to the operator/user.
    pub(super) mentions_user: bool,
    /// Resolved map trash/bin place if disposal cues appeared.
    pub(super) trash_place: Option<String>,
    /// Whether the command asks a visual QA / counting / size-comparison question.
    pub(super) asks_qa: bool,
    /// Whether the command asks to meet/greet/tell a named person.
    pub(super) asks_meet: bool,
}

/// High-level execution phase inferred from `self.run` (completed steps so far).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// Nothing found or picked yet (e.g. Tree 0).
    Initial,
    /// Located an object (`find` succeeded non-empty), not yet picked.
    AfterFind,
    /// Located a person (`find(label="person")` succeeded), not yet verified/greeted.
    AfterPersonFind,
    /// Interacted with a person (`ask_name` succeeded), not yet back at start.
    AfterMeet,
    /// Holding an object (`pick` succeeded), not yet placed/delivered.
    AfterPick,
    /// Already placed an object at a destination, not yet back at start.
    AfterPlace,
    /// Task work and return appear complete.
    Done,
}

impl Phase {
    pub(super) fn key(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::AfterFind => "after_find",
            Self::AfterPersonFind => "after_person_find",
            Self::AfterMeet => "after_meet",
            Self::AfterPick => "after_pick",
            Self::AfterPlace => "after_place",
            Self::Done => "done",
        }
    }
}

/// Intent family matched against stored [`SubtaskProgram`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntentFamily {
    /// Matches `"find"` or `"retrieve"` (excluding person-only searches).
    Acquire,
    /// Matches `"pick"`.
    Pick,
    /// Matches fused `"pick_deliver"` (`approach + pick + return_home + deliver`).
    PickDeliver,
    /// Matches fused `"pick_place"` (`approach + pick + navigate + place [+ return_home]`).
    PickPlace,
    /// Matches `"place"`.
    Place,
    /// Matches `"deliver"`.
    Deliver,
    /// Matches `"inspect"`, or generalizes `"find"` for cold-start physical QA inspection.
    Inspect,
    /// Matches `"interact"`/`"meet"`, or generalizes `"find"` for cold-start person location.
    Meet,
    /// Matches `"go"`.
    Go,
    /// Matches `"return_home"`.
    ReturnHome,
}

impl IntentFamily {
    pub(super) fn matches(self, intent: &str) -> bool {
        match self {
            Self::Acquire => matches!(intent, "find" | "retrieve"),
            Self::Pick => intent == "pick",
            Self::PickDeliver => intent == "pick_deliver",
            Self::PickPlace => intent == "pick_place",
            Self::Place => intent == "place",
            Self::Deliver => intent == "deliver",
            Self::Inspect => matches!(intent, "inspect" | "find"),
            Self::Meet => matches!(intent, "interact" | "meet" | "find"),
            Self::Go => intent == "go",
            Self::ReturnHome => intent == "return_home",
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Acquire => "acquire",
            Self::Pick => "pick",
            Self::PickDeliver => "pick_deliver",
            Self::PickPlace => "pick_place",
            Self::Place => "place",
            Self::Deliver => "deliver",
            Self::Inspect => "inspect",
            Self::Meet => "meet",
            Self::Go => "go",
            Self::ReturnHome => "return_home",
        }
    }
}

/// One grounded candidate next subtask presented to T1 (`speculation::decide`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GoalCandidate {
    /// Which stored subtask intent family this candidate routes to.
    pub(super) family: IntentFamily,
    /// Human-readable option text shown to T1.
    pub(super) description: String,
    /// Target object word/label (if any).
    pub(super) object: Option<String>,
    /// Target source or destination place (if any).
    pub(super) place: Option<String>,
}

/// Canonicalize an intent label emitted by the slow-model curator.
pub(super) fn normalize_intent(raw: &str) -> Option<String> {
    let s = norm_label(raw.trim());
    let canon = match s.as_str() {
        "find" | "search" | "locate" | "look" => "find",
        "pick" | "grasp" | "take" => "pick",
        "pick deliver" | "pick_deliver" => "pick_deliver",
        "pick place" | "pick_place" => "pick_place",
        "retrieve" | "fetch" | "find and pick" | "acquire" => "retrieve",
        "place" | "put" | "dispose" | "throw" | "place at" | "place on" => "place",
        "deliver" | "give" | "handover" | "deliver to user" | "deliver user" => "deliver",
        "go" | "navigate" | "go to" | "move" => "go",
        "interact" | "meet" | "greet" | "speak" | "ask" | "interact person" => "interact",
        "inspect" | "observe" | "examine" | "check" | "count" | "measure" | "look at" => "inspect",
        "follow" | "guide" | "follow guide" | "follow or guide" => "follow",
        "return" | "return home" | "go home" | "return to start" => "return_home",
        _ => return None,
    };
    Some(canon.to_string())
}

/// Canonicalize a slot role emitted by the slow-model curator.
pub(super) fn normalize_role(raw: &str) -> Option<String> {
    let s = norm_label(raw.trim());
    let canon = match s.as_str() {
        "object" | "item" | "category" => "object",
        "source" | "from" | "origin" | "search place" | "room" => "source",
        "target" | "destination" | "to" | "surface" => "target",
        "place" | "location" => "place",
        "person" | "recipient" => "person",
        _ => return None,
    };
    Some(canon.to_string())
}

/// Extract template-free [`Subtask`]s directly from an episode's executed RTDL
/// capability trace, arguments, and recorded places/labels. Never relies on
/// `then`/`and` conjunctions or fixed English verb tables.
pub(super) fn extract_from_trace(episode: &Episode) -> Vec<Subtask> {
    let mut out: Vec<Subtask> = Vec::new();
    let places: HashMap<String, Point> = episode
        .segments
        .iter()
        .flat_map(|s| s.places.clone())
        .collect();
    let start = episode
        .segments
        .first()
        .and_then(|s| s.robot)
        .or_else(|| places.get("instruction point").copied());
    let cmd = clauses::command_line(&episode.command);

    for (seg_idx, seg) in episode.segments.iter().enumerate() {
        if seg.contracts.is_empty() {
            continue;
        }
        let Ok(reply) = serde_json::from_str::<Value>(&seg.reply) else {
            continue;
        };
        let dos = crate::speculation::do_nodes(&reply["rtdl"]);
        if dos.len() != seg.contracts.len() {
            continue;
        }
        // Skip segments containing failed/canceled/empty steps.
        if seg.signature.len() != seg.contracts.len() || seg.signature.iter().any(|st| st != "ok") {
            continue;
        }

        // Partition this segment into capability-grounded groups ending at
        // effect milestones (find, pick, place, ask_name/speak, follow/guide,
        // or trailing home navigate).
        let mut groups: Vec<(String, Vec<usize>, Vec<Slot>)> = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        for i in 0..dos.len() {
            cur.push(i);
            let kind = short_contract(&seg.contracts[i]);
            let node = dos[i];
            let next_place_target = dos.get(i + 1).and_then(|n| {
                let nc = seg.contracts.get(i + 1).map(|c| short_contract(c))?;
                (nc == "place")
                    .then(|| n["args"]["target"].as_str().map(norm_label))
                    .flatten()
            });

            match kind {
                "find" => {
                    let lbl = node["args"]["label"]
                        .as_str()
                        .map(norm_label)
                        .unwrap_or_default();
                    // A `find(sofa)` immediately before `place(sofa)` is part of the `place` subtask.
                    if !lbl.is_empty()
                        && next_place_target
                            .as_ref()
                            .is_some_and(|t| t == &lbl || contains_word(t, &lbl))
                    {
                        continue;
                    }
                    // Look ahead: if `pick` occurs later in this same segment without another
                    // `navigate` to a different room or `place` in between, keep grouping into `retrieve`.
                    let folds_into_pick = ((i + 1)..dos.len()).any(|j| {
                        let jk = short_contract(&seg.contracts[j]);
                        jk == "pick"
                    }) && !((i + 1)..dos.len()).any(|j| {
                        let jk = short_contract(&seg.contracts[j]);
                        jk == "place"
                    });
                    if folds_into_pick && lbl != "person" {
                        continue;
                    }
                    if lbl == "person" {
                        let has_later_ask = ((i + 1)..dos.len()).any(|j| {
                            matches!(short_contract(&seg.contracts[j]), "ask_name" | "speak")
                        });
                        if has_later_ask {
                            continue;
                        }
                        let slots = slots_for_group(&cur, &dos, seg, &places, cmd, "interact");
                        groups.push(("interact".into(), std::mem::take(&mut cur), slots));
                        continue;
                    }
                    let has_later_snap = ((i + 1)..dos.len())
                        .any(|j| short_contract(&seg.contracts[j]) == "snapshot");
                    let seg_has_manip = seg
                        .contracts
                        .iter()
                        .any(|c| matches!(short_contract(c), "pick" | "place" | "ask_name"));
                    if has_later_snap && !seg_has_manip {
                        continue;
                    }
                    let intent = if lbl.is_empty() && !seg_has_manip {
                        "inspect"
                    } else {
                        "find"
                    };
                    let slots = slots_for_group(&cur, &dos, seg, &places, cmd, intent);
                    groups.push((intent.into(), std::mem::take(&mut cur), slots));
                }
                "snapshot" => {
                    let seg_has_manip = seg
                        .contracts
                        .iter()
                        .any(|c| matches!(short_contract(c), "pick" | "place" | "ask_name"));
                    if !seg_has_manip {
                        let slots = slots_for_group(&cur, &dos, seg, &places, cmd, "inspect");
                        groups.push(("inspect".into(), std::mem::take(&mut cur), slots));
                    }
                }
                "pick" => {
                    let has_find = cur
                        .iter()
                        .any(|&k| short_contract(&seg.contracts[k]) == "find");
                    let intent = if has_find { "retrieve" } else { "pick" };
                    let slots = slots_for_group(&cur, &dos, seg, &places, cmd, intent);
                    groups.push((intent.into(), std::mem::take(&mut cur), slots));
                }
                "place" => {
                    let target_raw = node["args"]["target"]
                        .as_str()
                        .map(str::trim)
                        .unwrap_or_default();
                    let target_norm = norm_label(target_raw);
                    let went_home = cur.iter().any(|&k| {
                        short_contract(&seg.contracts[k]) == "navigate"
                            && nav_is_home(dos[k], start)
                    });
                    let is_place = !target_norm.is_empty() && places.contains_key(&target_norm);
                    let is_deliver = !is_place
                        && (went_home
                            || target_norm == "person"
                            || target_norm == "operator"
                            || target_norm == "user"
                            || target_norm == "me"
                            || names_person(target_raw));
                    let intent = if is_deliver { "deliver" } else { "place" };
                    let slots = slots_for_group(&cur, &dos, seg, &places, cmd, intent);
                    groups.push((intent.into(), std::mem::take(&mut cur), slots));
                }
                "ask_name" | "speak" => {
                    let slots = slots_for_group(&cur, &dos, seg, &places, cmd, "interact");
                    groups.push(("interact".into(), std::mem::take(&mut cur), slots));
                }
                "follow" | "guide" => {
                    let slots = slots_for_group(&cur, &dos, seg, &places, cmd, "follow");
                    groups.push(("follow".into(), std::mem::take(&mut cur), slots));
                }
                _ => {}
            }
        }

        if !cur.is_empty() {
            let nav_idx = cur
                .iter()
                .rev()
                .copied()
                .find(|&k| short_contract(&seg.contracts[k]) == "navigate");
            if let Some(k) = nav_idx {
                if nav_is_home(dos[k], start) {
                    groups.push(("return_home".into(), cur, Vec::new()));
                } else {
                    let slots = slots_for_group(&cur, &dos, seg, &places, cmd, "go");
                    groups.push(("go".into(), cur, slots));
                }
            }
        }

        // Emit each self-contained group, plus fused mid-task variants:
        // - `place + return_home` (clean disposal + return in one tree),
        // - `pick + deliver` -> `"pick_deliver"` (when `pick` has no static source-room navigate),
        // - `pick + place [+ return_home]` -> `"pick_place"` (same guard so cross-room reuse
        //   never replays a stale source-room coordinate).
        for (g_idx, (intent, steps, slots)) in groups.iter().enumerate() {
            if serves_alone(seg, steps) {
                out.push(Subtask {
                    intent: intent.clone(),
                    summary: summarize_subtask(intent, slots),
                    slots: slots.clone(),
                    parts: vec![(seg_idx, steps.clone())],
                });
            }
            if intent == "place"
                && let Some((next_intent, next_steps, _)) = groups.get(g_idx + 1)
                && next_intent == "return_home"
            {
                let mut combined = steps.clone();
                combined.extend(next_steps.iter().copied());
                if serves_alone(seg, &combined) {
                    out.push(Subtask {
                        intent: "place".into(),
                        summary: summarize_subtask("place", slots),
                        slots: slots.clone(),
                        parts: vec![(seg_idx, combined)],
                    });
                }
            }
            if intent == "pick" && !has_static_navigate(steps, &dos, seg) {
                if let Some((next_intent, next_steps, _)) = groups.get(g_idx + 1)
                    && next_intent == "deliver"
                {
                    let mut combined = steps.clone();
                    combined.extend(next_steps.iter().copied());
                    let merged_slots: Vec<Slot> = slots
                        .iter()
                        .filter(|s| s.role == "object")
                        .cloned()
                        .collect();
                    if serves_alone(seg, &combined) {
                        out.push(Subtask {
                            intent: "pick_deliver".into(),
                            summary: summarize_subtask("pick_deliver", &merged_slots),
                            slots: merged_slots,
                            parts: vec![(seg_idx, combined)],
                        });
                    }
                }
                if let Some((next_intent, next_steps, next_slots)) = groups.get(g_idx + 1)
                    && next_intent == "place"
                {
                    let mut merged_slots: Vec<Slot> = slots
                        .iter()
                        .filter(|s| s.role == "object")
                        .cloned()
                        .collect();
                    for s in next_slots {
                        if s.role == "target"
                            && !merged_slots
                                .iter()
                                .any(|m| m.role == s.role && m.value == s.value)
                        {
                            merged_slots.push(s.clone());
                        }
                    }
                    let mut combined = steps.clone();
                    combined.extend(next_steps.iter().copied());
                    if serves_alone(seg, &combined) {
                        out.push(Subtask {
                            intent: "pick_place".into(),
                            summary: summarize_subtask("pick_place", &merged_slots),
                            slots: merged_slots.clone(),
                            parts: vec![(seg_idx, combined.clone())],
                        });
                    }
                    if let Some((ret_intent, ret_steps, _)) = groups.get(g_idx + 2)
                        && ret_intent == "return_home"
                    {
                        combined.extend(ret_steps.iter().copied());
                        if serves_alone(seg, &combined) {
                            out.push(Subtask {
                                intent: "pick_place".into(),
                                summary: summarize_subtask("pick_place", &merged_slots),
                                slots: merged_slots,
                                parts: vec![(seg_idx, combined)],
                            });
                        }
                    }
                }
            }
        }
    }
    out
}

/// Whether `steps` contains a `navigate` with a literal static pose goal (rather than
/// a dynamic `{"var": ...}` reference from `scene_goal_near`).
fn has_static_navigate(steps: &[usize], dos: &[&Value], seg: &Segment) -> bool {
    steps.iter().any(|&k| {
        short_contract(&seg.contracts[k]) == "navigate"
            && position(&dos[k]["args"]["goal"]).is_some()
    })
}

fn nav_is_home(node: &Value, start: Option<Point>) -> bool {
    let Some(s) = start else {
        return false;
    };
    position(&node["args"]["goal"]).is_some_and(|g| distance(g, s) <= HOME_M)
}

fn nearest_place(node: &Value, places: &HashMap<String, Point>) -> Option<String> {
    let g = position(&node["args"]["goal"])?;
    places
        .iter()
        .filter(|(name, _)| !name.starts_with("scene."))
        .filter_map(|(name, &p)| {
            let d = distance(p, g);
            (d <= SAME_GOAL_M).then_some((name.clone(), d))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(name, _)| name)
}

fn slots_for_group(
    steps: &[usize],
    dos: &[&Value],
    seg: &Segment,
    places: &HashMap<String, Point>,
    cmd: &str,
    intent: &str,
) -> Vec<Slot> {
    let mut slots: Vec<Slot> = Vec::new();
    let mut push_slot = |role: &str, val: &str| {
        let v = norm_label(val.trim());
        if v.is_empty() || v == "person" || v.starts_with("scene.") {
            return;
        }
        if !slots.iter().any(|s| s.role == role && s.value == v) {
            slots.push(Slot {
                role: role.to_string(),
                value: v,
            });
        }
    };

    let mut find_region: Option<String> = None;
    let mut nav_place: Option<String> = None;

    for &i in steps {
        let node = dos[i];
        let kind = short_contract(&seg.contracts[i]);
        match kind {
            "find" => {
                if let Some(lbl) = node["args"]["label"].as_str() {
                    push_slot("object", lbl);
                }
                if let Some(reg) = node["args"]["region"].as_str()
                    && !reg.trim().is_empty()
                {
                    find_region = Some(norm_label(reg));
                }
            }
            "pick" => {
                if let Some(obj) = node["args"]["object"].as_str() {
                    if let Some(lbl) = seg.labels.get(obj) {
                        push_slot("object", lbl);
                    } else if !obj.starts_with("scene.object.") {
                        push_slot("object", obj);
                    }
                }
            }
            "goal_near" => {
                if let Some(id) = node["args"]["object_id"].as_str()
                    && let Some(lbl) = seg.labels.get(id)
                {
                    push_slot("object", lbl);
                }
            }
            "place" => {
                if intent == "place"
                    && let Some(target) = node["args"]["target"].as_str()
                {
                    push_slot("target", target);
                }
            }
            "navigate" => {
                if nav_place.is_none()
                    && let Some(pl) = nearest_place(node, places)
                    && pl != "instruction point"
                {
                    nav_place = Some(pl);
                }
            }
            _ => {}
        }
    }

    match intent {
        "find" | "retrieve" | "pick" => {
            // Prefer a furniture/place actually named in the command (e.g. `cabinet`);
            // if navigation stopped at an unmentioned viewpoint inside `find.region`
            // (e.g. `dinner table` for `kitchen`), prefer `find.region`.
            let chosen_source = match (&nav_place, &find_region) {
                (Some(np), Some(reg)) => {
                    if contains_word(cmd, np) || !contains_word(cmd, reg) {
                        Some(np.as_str())
                    } else {
                        Some(reg.as_str())
                    }
                }
                (Some(np), None) => Some(np.as_str()),
                (None, Some(reg)) => Some(reg.as_str()),
                (None, None) => None,
            };
            if let Some(src) = chosen_source {
                push_slot("source", src);
            }
        }
        "inspect" => {
            let chosen = nav_place.as_deref().or(find_region.as_deref());
            if let Some(target) = chosen {
                push_slot("target", target);
            }
        }
        "interact" | "meet" => {
            let chosen = match (&nav_place, &find_region) {
                (Some(np), Some(reg)) => {
                    if contains_word(cmd, np) || !contains_word(cmd, reg) {
                        Some(np.as_str())
                    } else {
                        Some(reg.as_str())
                    }
                }
                (Some(np), None) => Some(np.as_str()),
                (None, Some(reg)) => Some(reg.as_str()),
                (None, None) => None,
            };
            if let Some(pl) = chosen {
                push_slot("place", pl);
            }
            for &name in KNOWN_PEOPLE {
                if contains_word(cmd, name) {
                    push_slot("person", name);
                    break;
                }
            }
        }
        "go" => {
            if let Some(np) = nav_place {
                push_slot("target", &np);
            }
        }
        _ => {}
    }

    slots
}

fn summarize_subtask(intent: &str, slots: &[Slot]) -> String {
    let slot = |role: &str| {
        slots
            .iter()
            .find(|s| s.role == role)
            .map(|s| s.value.as_str())
    };
    match intent {
        "find" | "retrieve" => match (slot("object"), slot("source")) {
            (Some(o), Some(p)) => format!("{intent} {o} in {p}"),
            (Some(o), None) => format!("{intent} {o}"),
            _ => intent.to_string(),
        },
        "pick" => match slot("object") {
            Some(o) => format!("pick {o}"),
            None => "pick object".into(),
        },
        "pick_deliver" => match slot("object") {
            Some(o) => format!("pick {o} and deliver to user"),
            None => "pick object and deliver to user".into(),
        },
        "pick_place" => match (slot("object"), slot("target")) {
            (Some(o), Some(t)) => format!("pick {o} and place at {t}"),
            (None, Some(t)) => format!("pick object and place at {t}"),
            _ => "pick and place object".into(),
        },
        "place" => match slot("target") {
            Some(t) => format!("place at {t}"),
            None => "place object".into(),
        },
        "deliver" => "deliver to user".into(),
        "inspect" => match slot("target").or_else(|| slot("place")) {
            Some(t) => format!("inspect {t}"),
            None => "inspect place".into(),
        },
        "interact" | "meet" => match (slot("person"), slot("place").or_else(|| slot("source"))) {
            (Some(p), Some(pl)) => format!("meet {p} in {pl}"),
            (None, Some(pl)) => format!("find person in {pl}"),
            (Some(p), None) => format!("meet {p}"),
            (None, None) => "interact with person".into(),
        },
        "go" => match slot("target").or_else(|| slot("place")) {
            Some(t) => format!("go to {t}"),
            None => "go".into(),
        },
        "return_home" => "return to instruction point".into(),
        _ => intent.to_string(),
    }
}

/// Build executable [`SubtaskProgram`]s from all kept episodes, preferring
/// curator-emitted `episode.subtasks` when present and falling back cleanly to
/// capability-trace extraction for legacy stores.
pub(super) fn index_programs(episodes: &[Episode]) -> Vec<SubtaskProgram> {
    let mut out: Vec<SubtaskProgram> = Vec::new();
    for (e, episode) in episodes.iter().enumerate() {
        let subtasks: Vec<Subtask> = if episode.subtasks.is_empty() {
            extract_from_trace(episode)
        } else {
            episode.subtasks.clone()
        };
        for st in subtasks {
            if st.parts.is_empty() {
                continue;
            }
            let valid = st.parts.iter().all(|(seg_idx, steps)| {
                episode.segments.get(*seg_idx).is_some_and(|seg| {
                    !steps.is_empty()
                        && steps
                            .iter()
                            .all(|&i| seg.signature.get(i).is_some_and(|s| s == "ok"))
                        && serves_alone(seg, steps)
                })
            });
            if !valid {
                continue;
            }
            let caps: Vec<&str> = st
                .parts
                .iter()
                .flat_map(|(seg_idx, steps)| {
                    let seg = &episode.segments[*seg_idx];
                    steps
                        .iter()
                        .filter_map(|&i| seg.contracts.get(i).map(|c| short_contract(c)))
                })
                .collect();
            if caps.is_empty() {
                continue;
            }
            let place = st
                .slots
                .iter()
                .find(|s| matches!(s.role.as_str(), "source" | "target" | "place"))
                .map(|s| s.value.clone())
                .unwrap_or_default();
            let shape = format!("subtask:{}: {}", st.intent, caps.join(" "));
            out.push(SubtaskProgram {
                episode: e,
                intent: st.intent,
                slots: st.slots,
                parts: st.parts,
                shape,
                place,
            });
        }
    }
    out
}

/// All normalized entity slot values named by `episode`'s subtasks (for
/// template-free `own_names` and category checks even on free-form episodes).
pub(super) fn subtask_names(episode: &Episode) -> Vec<String> {
    let list = if episode.subtasks.is_empty() {
        extract_from_trace(episode)
    } else {
        episode.subtasks.clone()
    };
    let mut names: Vec<String> = list
        .into_iter()
        .flat_map(|st| st.slots.into_iter().map(|s| s.value))
        .filter(|v| !v.is_empty())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Extract grounded places, objects/categories, and operator/disposal cues from
/// a free-form command using live Scene state (`places`, `rooms_of`, `objects`)
/// and stored memory vocabulary.
pub(super) fn extract_entities(
    command: &str,
    state: &Value,
    kept: &[Episode],
    lessons: &[Lesson],
) -> GroundedEntities {
    let cmd = clauses::command_line(command);
    let mut out = GroundedEntities::default();

    // 1. Collect all known map places & room names from live state.
    let mut known_places: HashSet<String> = HashSet::new();
    for name in places_listed(&state["places"]).into_keys() {
        if !name.starts_with("scene.") && name != "instruction point" {
            known_places.insert(norm_label(&name));
        }
    }
    if let Some(rooms_of) = state["rooms_of"].as_object() {
        for (place, room) in rooms_of {
            known_places.insert(norm_label(place));
            if let Some(r) = room.as_str() {
                known_places.insert(norm_label(r));
            }
        }
    }
    if let Some(obj_map) = state["objects"].as_object() {
        for room in obj_map.keys() {
            if room != "elsewhere" {
                known_places.insert(norm_label(room));
            }
        }
    }

    // Match places longest-first, preserving left-to-right appearance order and
    // avoiding overlapping sub-matches (e.g. "kitchen trash bin" suppresses "kitchen"
    // inside that same span).
    let mut place_vocab: Vec<String> = known_places
        .iter()
        .filter(|p| !p.is_empty())
        .cloned()
        .collect();
    place_vocab.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    let mut claimed: Vec<(usize, usize)> = Vec::new();
    let mut place_hits: Vec<(usize, String)> = Vec::new();
    for pl in &place_vocab {
        for (s, e) in occurrences(cmd, pl)
            .into_iter()
            .chain(occurrences(cmd, &pl.replace(' ', "_")))
        {
            if !overlaps(&claimed, s, e) {
                claimed.push((s, e));
                place_hits.push((s, pl.clone()));
            }
        }
    }
    place_hits.sort_by_key(|(pos, _)| *pos);
    for (_, pl) in place_hits {
        if !out.places.contains(&pl) {
            out.places.push(pl);
        }
    }

    // 2. Dynamic disposal cue mapping: map "trash"/"bin"/"garbage"/"get rid of"
    //    to a real map place containing the whole word "trash" or "bin", preferring the same room.
    let is_trash_place = |p: &str| contains_word(p, "trash") || contains_word(p, "bin");
    let has_trash_place = out.places.iter().any(|p| is_trash_place(p));
    let mentions_disposal = DISPOSAL_CUES.iter().any(|cue| contains_word(cmd, cue));
    if has_trash_place {
        out.trash_place = out.places.iter().find(|p| is_trash_place(p)).cloned();
    } else if mentions_disposal {
        let mut trash_candidates: Vec<String> = known_places
            .iter()
            .filter(|p| is_trash_place(p))
            .cloned()
            .collect();
        trash_candidates.sort();
        if !trash_candidates.is_empty() {
            let cmd_rooms = rooms_for_places(&out.places, state);
            let best = trash_candidates
                .iter()
                .find(|tc| room_of_place(tc, state).is_some_and(|r| cmd_rooms.contains(&r)))
                .or_else(|| trash_candidates.first())
                .cloned();
            if let Some(tp) = best {
                out.trash_place = Some(tp.clone());
                if !out.places.contains(&tp) {
                    out.places.push(tp);
                }
            }
        }
    }

    // 3. Build candidate object vocabulary dynamically from live Scene objects,
    //    kept episode labels/slots, lessons, and generic category words —
    //    excluding map places and static furniture nouns.
    let mut obj_vocab: HashSet<String> = HashSet::new();
    let is_fixture = |lbl: &str| {
        lbl.is_empty()
            || lbl == "person"
            || known_places.contains(lbl)
            || FURNITURE_WORDS.contains(&lbl)
    };
    if let Some(obj_map) = state["objects"].as_object() {
        for arr in obj_map.values().filter_map(Value::as_array) {
            for obj in arr {
                if let Some(lbl) = obj["label"].as_str() {
                    let nl = norm_label(lbl);
                    if !is_fixture(&nl) {
                        obj_vocab.insert(nl);
                    }
                }
            }
        }
    }
    for ep in kept {
        for seg in &ep.segments {
            for lbl in seg.labels.values() {
                let nl = norm_label(lbl);
                if !is_fixture(&nl) {
                    obj_vocab.insert(nl);
                }
            }
        }
        for st in &ep.subtasks {
            for slot in &st.slots {
                if slot.role == "object" {
                    let nl = norm_label(&slot.value);
                    if !is_fixture(&nl) {
                        obj_vocab.insert(nl);
                    }
                }
            }
        }
    }
    for lesson in lessons {
        if lesson.scope == "object" {
            let nl = norm_label(&lesson.key);
            if !is_fixture(&nl) {
                obj_vocab.insert(nl);
            }
        }
    }
    for &cat in CATEGORY_WORDS {
        obj_vocab.insert(cat.to_string());
    }

    // Match objects longest-first (also accepting simple plural `s`/`es` suffix).
    let mut obj_list: Vec<String> = obj_vocab.into_iter().collect();
    obj_list.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    let mut obj_hits: Vec<(usize, String)> = Vec::new();
    for obj in &obj_list {
        let mut forms = vec![obj.clone(), obj.replace(' ', "_")];
        if !obj.ends_with('s') {
            forms.push(format!("{obj}s"));
            forms.push(format!("{obj}es"));
        }
        for form in forms {
            for (s, e) in occurrences(cmd, &form) {
                if !overlaps(&claimed, s, e) {
                    claimed.push((s, e));
                    obj_hits.push((s, canonical_category(obj)));
                }
            }
        }
    }
    obj_hits.sort_by_key(|(pos, _)| *pos);
    for (_, obj) in obj_hits {
        if !out.objects.contains(&obj) {
            out.objects.push(obj);
        }
    }

    // 4. Named people mentioned directly in the command line.
    let mut people_vocab: HashSet<String> = KNOWN_PEOPLE.iter().map(|s| (*s).to_string()).collect();
    for ep in kept {
        for st in &ep.subtasks {
            for slot in &st.slots {
                if slot.role == "person" {
                    let np = norm_label(&slot.value);
                    if !np.is_empty() && np != "person" && np != "operator" && np != "user" {
                        people_vocab.insert(np);
                    }
                }
            }
        }
    }
    let mut people_hits: Vec<(usize, String)> = Vec::new();
    for person in people_vocab {
        for (s, _) in occurrences(cmd, &person) {
            people_hits.push((s, person.clone()));
        }
    }
    people_hits.sort_by_key(|(pos, _)| *pos);
    for (_, person) in people_hits {
        if !out.people.contains(&person) {
            out.people.push(person);
        }
    }

    // 5. Operator/user delivery, QA inspection, and person-meeting cues.
    out.mentions_user =
        USER_CUES.iter().any(|cue| contains_word(cmd, cue)) || contains_word(cmd, "me");
    out.asks_qa = QA_CUES.iter().any(|cue| contains_word(cmd, cue));
    out.asks_meet = !out.people.is_empty() && MEET_CUES.iter().any(|cue| contains_word(cmd, cue));

    out
}

fn overlaps(claimed: &[(usize, usize)], s: usize, e: usize) -> bool {
    claimed.iter().any(|&(cs, ce)| s < ce && cs < e)
}

fn canonical_category(word: &str) -> String {
    match word {
        "foods" => "food",
        "drinks" => "drink",
        "beverages" => "beverage",
        "snacks" => "snack",
        "fabrics" => "fabric",
        "clothes" => "clothing",
        "toys" => "toy",
        "fruits" => "fruit",
        "cleaning supplies" => "cleaning supply",
        "dishes" => "dish",
        other => other,
    }
    .to_string()
}

pub(super) fn room_of_place(place: &str, state: &Value) -> Option<String> {
    let np = norm_label(place);
    state["rooms_of"]
        .as_object()?
        .iter()
        .find(|(k, _)| norm_label(k) == np)
        .and_then(|(_, v)| v.as_str())
        .map(norm_label)
}

pub(super) fn is_furniture(place: &str, state: &Value) -> bool {
    room_of_place(place, state).is_some()
}

fn rooms_for_places(places: &[String], state: &Value) -> HashSet<String> {
    let mut rooms = HashSet::new();
    for pl in places {
        if let Some(r) = room_of_place(pl, state) {
            rooms.insert(r);
        } else {
            rooms.insert(norm_label(pl));
        }
    }
    rooms
}

/// Infer the current turn's execution phase from finished steps in `run`.
pub(super) fn infer_phase(run: &[Segment], state: &Value, began_at: Option<Point>) -> Phase {
    let mut has_found = false;
    let mut has_person_find = false;
    let mut has_asked_name = false;
    let mut has_spoke = false;
    let mut has_snapshot = false;
    let mut has_picked = false;
    let mut has_placed = false;
    let mut placed_at_home = false;

    for seg in run {
        let reply: Value = serde_json::from_str(&seg.reply).unwrap_or_default();
        let dos = crate::speculation::do_nodes(&reply["rtdl"]);
        for (i, (contract, sig)) in seg.contracts.iter().zip(&seg.signature).enumerate() {
            if sig != "ok" {
                continue;
            }
            match short_contract(contract) {
                "find" => {
                    let is_person = dos
                        .get(i)
                        .and_then(|n| n["args"]["label"].as_str())
                        .is_some_and(|l| norm_label(l) == "person");
                    if is_person {
                        has_person_find = true;
                    } else {
                        has_found = true;
                    }
                }
                "ask_name" => has_asked_name = true,
                "speak" => has_spoke = true,
                "snapshot" => has_snapshot = true,
                "pick" => has_picked = true,
                "place" => {
                    has_placed = true;
                    let target = dos
                        .get(i)
                        .and_then(|n| n["args"]["target"].as_str())
                        .map(norm_label)
                        .unwrap_or_default();
                    if target == "person"
                        || target == "operator"
                        || target == "me"
                        || target.is_empty()
                        || !seg.places.contains_key(&target)
                    {
                        placed_at_home = true;
                    }
                }
                _ => {}
            }
        }
    }

    let at_home =
        began_at.is_some_and(|b| robot_at(state).is_some_and(|r| distance(r, b) <= HOME_M));
    if has_placed {
        if placed_at_home || at_home {
            Phase::Done
        } else {
            Phase::AfterPlace
        }
    } else if has_picked {
        Phase::AfterPick
    } else if has_spoke {
        if at_home {
            Phase::Done
        } else {
            Phase::AfterMeet
        }
    } else if has_asked_name {
        // `ask_name` alone may have queried a bystander while searching for the
        // named person; wait until `speak` completes before triggering `AfterMeet`.
        Phase::Done
    } else if has_found || has_snapshot {
        Phase::AfterFind
    } else if has_person_find {
        Phase::AfterPersonFind
    } else {
        Phase::Initial
    }
}

/// Extract the concrete object label found by the latest successful non-person
/// `scene_find` step in `run` (preferring live `outputs` JSON over `args.label`).
pub(super) fn found_object_label(
    run: &[Segment],
    outputs: &HashMap<String, String>,
) -> Option<String> {
    for seg in run.iter().rev() {
        let reply: Value = serde_json::from_str(&seg.reply).unwrap_or_default();
        let dos = crate::speculation::do_nodes(&reply["rtdl"]);
        for i in (0..seg.contracts.len()).rev() {
            if short_contract(&seg.contracts[i]) != "find"
                || seg.signature.get(i).map(String::as_str) != Some("ok")
            {
                continue;
            }
            let arg_lbl = dos
                .get(i)
                .and_then(|n| n["args"]["label"].as_str())
                .map(norm_label)
                .unwrap_or_default();
            if arg_lbl == "person" {
                continue;
            }
            if let Some(op_id) = seg.op_ids.get(i)
                && let Some(raw) = outputs.get(op_id)
                && let Ok(val) = serde_json::from_str::<Value>(raw)
                && let Some(lbl) = val["objects"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|o| o["label"].as_str())
            {
                let nl = norm_label(lbl);
                if !nl.is_empty() && nl != "person" {
                    return Some(nl);
                }
            }
            if !arg_lbl.is_empty() && !is_category_word(&arg_lbl) {
                return Some(arg_lbl);
            }
        }
    }
    None
}

fn asks_follow_or_guide(command: &str) -> bool {
    let cmd = clauses::command_line(command);
    ["follow", "guide", "escort", "lead", "accompany"]
        .iter()
        .any(|w| contains_word(cmd, w))
}

fn asks_carry_or_deliver(command: &str) -> bool {
    let cmd = clauses::command_line(command);
    [
        "bring", "give", "hand", "deliver", "place", "put", "throw", "dispose",
    ]
    .iter()
    .any(|w| contains_word(cmd, w))
}

/// Infer which room/place Tree 0 searched so `AfterFind` can identify the
/// remaining destination place unambiguously for fused `pick_place`.
fn searched_place_in_run(run: &[Segment], state: &Value) -> Option<String> {
    let seg = run.first()?;
    let reply: Value = serde_json::from_str(&seg.reply).ok()?;
    let dos = crate::speculation::do_nodes(&reply["rtdl"]);
    for (i, c) in seg.contracts.iter().enumerate() {
        if short_contract(c) == "find"
            && let Some(reg) = dos.get(i).and_then(|n| n["args"]["region"].as_str())
            && !reg.trim().is_empty()
        {
            return Some(norm_label(reg));
        }
    }
    let places = places_listed(&state["places"]);
    for (i, c) in seg.contracts.iter().enumerate() {
        if short_contract(c) == "navigate"
            && let Some(pl) = dos.get(i).and_then(|n| nearest_place(n, &places))
        {
            return Some(pl);
        }
    }
    None
}

/// Build mutually exclusive, grounded next-subtask candidates for T1 selection
/// (legacy signature without live run/outputs context, used by unit tests).
#[cfg(test)]
pub(super) fn build_candidates(
    phase: Phase,
    entities: &GroundedEntities,
    programs: &[SubtaskProgram],
    state: &Value,
    served_phases: &HashSet<String>,
) -> Vec<GoalCandidate> {
    build_candidates_for_run(
        "",
        phase,
        entities,
        programs,
        state,
        served_phases,
        &[],
        &HashMap::new(),
    )
}

/// Build mutually exclusive, grounded next-subtask candidates using live `run`
/// and `outputs` context (enables concrete category resolution & fused `AfterFind`).
#[allow(clippy::too_many_arguments)]
pub(super) fn build_candidates_for_run(
    command: &str,
    phase: Phase,
    entities: &GroundedEntities,
    programs: &[SubtaskProgram],
    state: &Value,
    served_phases: &HashSet<String>,
    run: &[Segment],
    outputs: &HashMap<String, String>,
) -> Vec<GoalCandidate> {
    if phase == Phase::Done || served_phases.contains(phase.key()) {
        return Vec::new();
    }
    let has_intent = |fam: IntentFamily| programs.iter().any(|p| fam.matches(&p.intent));
    let mut out: Vec<GoalCandidate> = Vec::new();

    match phase {
        Phase::Initial => {
            if entities.asks_qa && !entities.places.is_empty() && has_intent(IntentFamily::Inspect)
            {
                for pl in entities.places.iter().take(2) {
                    out.push(GoalCandidate {
                        family: IntentFamily::Inspect,
                        description: format!(
                            "Go to '{pl}' and capture a close-up image to inspect objects there before answering"
                        ),
                        object: None,
                        place: Some(pl.clone()),
                    });
                }
            }
            if entities.asks_meet
                && !entities.places.is_empty()
                && !entities.people.is_empty()
                && has_intent(IntentFamily::Meet)
            {
                for person in entities.people.iter().take(2) {
                    for pl in entities.places.iter().take(2) {
                        out.push(GoalCandidate {
                            family: IntentFamily::Meet,
                            description: format!("Go to '{pl}' and locate/meet '{person}'"),
                            object: None,
                            place: Some(pl.clone()),
                        });
                    }
                }
            }
            if !entities.objects.is_empty()
                && !entities.asks_qa
                && has_intent(IntentFamily::Acquire)
            {
                let mut candidate_places: Vec<String> = entities
                    .places
                    .iter()
                    .filter(|p| {
                        // Do not offer a trash bin as object source when another place exists.
                        entities.places.len() == 1
                            || entities.trash_place.as_deref() != Some(p.as_str())
                    })
                    .cloned()
                    .collect();
                // If no place was mentioned in the command, check if Scene locates the
                // concrete object uniquely in one room.
                if candidate_places.is_empty()
                    && let Some(obj_map) = state["objects"].as_object()
                {
                    let mut rooms: Vec<String> = Vec::new();
                    for (room, arr) in obj_map {
                        if room == "elsewhere" {
                            continue;
                        }
                        let found = arr.as_array().into_iter().flatten().any(|o| {
                            o["label"].as_str().is_some_and(|l| {
                                let nl = norm_label(l);
                                entities.objects.iter().any(|eo| eo == &nl)
                            })
                        });
                        if found {
                            rooms.push(norm_label(room));
                        }
                    }
                    if rooms.len() == 1 {
                        candidate_places.push(rooms.remove(0));
                    }
                }
                for obj in entities.objects.iter().take(2) {
                    for pl in candidate_places.iter().take(3) {
                        out.push(GoalCandidate {
                            family: IntentFamily::Acquire,
                            description: format!("Locate and/or pick up '{obj}' in/at '{pl}'"),
                            object: Some(obj.clone()),
                            place: Some(pl.clone()),
                        });
                    }
                }
            } else if out.is_empty()
                && entities.objects.is_empty()
                && !entities.places.is_empty()
                && has_intent(IntentFamily::Go)
            {
                for pl in entities.places.iter().take(3) {
                    out.push(GoalCandidate {
                        family: IntentFamily::Go,
                        description: format!("Navigate to '{pl}'"),
                        object: None,
                        place: Some(pl.clone()),
                    });
                }
            }
        }
        Phase::AfterPersonFind => {
            if !entities.people.is_empty() && has_intent(IntentFamily::Meet) {
                let person = &entities.people[0];
                out.push(GoalCandidate {
                    family: IntentFamily::Meet,
                    description: format!(
                        "Approach the located person and verify whether they are '{person}'"
                    ),
                    object: None,
                    place: entities.places.first().cloned(),
                });
            }
        }
        Phase::AfterMeet => {
            if has_intent(IntentFamily::ReturnHome)
                && !asks_follow_or_guide(command)
                && !asks_carry_or_deliver(command)
            {
                out.push(GoalCandidate {
                    family: IntentFamily::ReturnHome,
                    description: "Return to the instruction point".into(),
                    object: None,
                    place: None,
                });
            }
        }
        Phase::AfterFind => {
            // Pure visual QA/counting tasks never pick up objects after inspecting.
            if !entities.asks_qa {
                let found_concrete = found_object_label(run, outputs);
                let resolved_obj: Option<String> = match entities.objects.first() {
                    Some(obj) if is_category_word(obj) => {
                        found_concrete.or_else(|| Some(obj.clone()))
                    }
                    Some(obj) => Some(obj.clone()),
                    None => found_concrete,
                };
                if let Some(obj) = resolved_obj {
                    let wants_user_deliver = entities.mentions_user
                        && entities.people.is_empty()
                        && entities.trash_place.is_none()
                        && entities.places.len() <= 1;
                    let dest_place: Option<String> = if !entities.people.is_empty() {
                        None
                    } else if let Some(tp) = entities.trash_place.as_ref() {
                        Some(tp.clone())
                    } else if entities.places.len() == 2 {
                        let searched = searched_place_in_run(run, state);
                        let p0 = &entities.places[0];
                        let p1 = &entities.places[1];
                        let matches_searched = |pl: &str| {
                            searched.as_deref().is_some_and(|s| {
                                s == pl
                                    || room_of_place(pl, state).as_deref() == Some(s)
                                    || room_of_place(s, state).as_deref() == Some(pl)
                            })
                        };
                        if matches_searched(p1) && !matches_searched(p0) {
                            Some(p0.clone())
                        } else {
                            Some(p1.clone())
                        }
                    } else {
                        None
                    };

                    if wants_user_deliver && has_intent(IntentFamily::PickDeliver) {
                        out.push(GoalCandidate {
                            family: IntentFamily::PickDeliver,
                            description: format!(
                                "Approach, pick up the located '{obj}', and bring it to the user at the instruction point"
                            ),
                            object: Some(obj),
                            place: None,
                        });
                    } else if let Some(dest) = dest_place
                        && has_intent(IntentFamily::PickPlace)
                    {
                        out.push(GoalCandidate {
                            family: IntentFamily::PickPlace,
                            description: format!(
                                "Approach, pick up the located '{obj}', place it at '{dest}', and return to the instruction point"
                            ),
                            object: Some(obj),
                            place: Some(dest),
                        });
                    } else if has_intent(IntentFamily::Pick) {
                        out.push(GoalCandidate {
                            family: IntentFamily::Pick,
                            description: format!("Approach and pick up the located '{obj}'"),
                            object: Some(obj),
                            place: entities.places.first().cloned(),
                        });
                    }
                }
            }
        }
        Phase::AfterPick => {
            if has_intent(IntentFamily::Place) {
                for pl in entities.places.iter().take(4) {
                    out.push(GoalCandidate {
                        family: IntentFamily::Place,
                        description: format!(
                            "Go to '{pl}' and place/dispose the held object there"
                        ),
                        object: entities.objects.first().cloned(),
                        place: Some(pl.clone()),
                    });
                }
            }
            if !entities.people.is_empty() && has_intent(IntentFamily::Meet) {
                let person = &entities.people[0];
                let dest_places: Vec<&String> = if entities.places.len() >= 2 {
                    entities.places.iter().skip(1).take(2).collect()
                } else {
                    entities.places.iter().take(2).collect()
                };
                for pl in dest_places {
                    out.push(GoalCandidate {
                        family: IntentFamily::Meet,
                        description: format!(
                            "Go to '{pl}' and locate '{person}' to deliver the held object"
                        ),
                        object: None,
                        place: Some(pl.clone()),
                    });
                }
            }
            if has_intent(IntentFamily::Deliver)
                && (entities.mentions_user
                    || (entities.places.len() <= 1 && entities.people.is_empty()))
            {
                out.push(GoalCandidate {
                    family: IntentFamily::Deliver,
                    description: "Bring and hand the held object to the user at the instruction point"
                        .into(),
                    object: entities.objects.first().cloned(),
                    place: None,
                });
            }
        }
        Phase::AfterPlace => {
            if has_intent(IntentFamily::ReturnHome) {
                out.push(GoalCandidate {
                    family: IntentFamily::ReturnHome,
                    description: "Return to the instruction point".into(),
                    object: None,
                    place: None,
                });
            }
        }
        Phase::Done => {}
    }

    out.truncate(6);
    out
}

/// Whether a single grounded candidate is structurally unambiguous and can be
/// dispatched directly in `0ms` without paying a remote T1 HTTP round-trip.
/// Ambiguous multi-candidate turns and unsupported `follow`/`guide` commands
/// always still go through calibrated T1 (`select_goal_with_t1`).
pub(super) fn can_fast_select_single(
    command: &str,
    phase: Phase,
    entities: &GroundedEntities,
    cand: &GoalCandidate,
) -> bool {
    if asks_follow_or_guide(command) {
        return false;
    }
    match phase {
        Phase::Initial => match cand.family {
            IntentFamily::Inspect => entities.asks_qa && entities.places.len() == 1,
            IntentFamily::Meet => {
                entities.asks_meet && entities.people.len() == 1 && entities.places.len() == 1
            }
            IntentFamily::Acquire => {
                !entities.asks_qa
                    && entities.objects.len() == 1
                    && cand.place.is_some()
                    && (entities.places.len() == 1
                        || (entities.places.len() == 2 && entities.trash_place.is_some()))
            }
            _ => false,
        },
        Phase::AfterPersonFind => {
            cand.family == IntentFamily::Meet
                && cand.description.contains("verify whether")
                && entities.people.len() == 1
        }
        Phase::AfterFind => {
            !entities.asks_qa
                && cand.object.is_some()
                && matches!(
                    cand.family,
                    IntentFamily::Pick | IntentFamily::PickDeliver | IntentFamily::PickPlace
                )
        }
        Phase::AfterPick => match cand.family {
            IntentFamily::Deliver => entities.mentions_user && entities.people.is_empty(),
            IntentFamily::Place => cand.place.is_some(),
            _ => false,
        },
        Phase::AfterPlace => cand.family == IntentFamily::ReturnHome,
        Phase::AfterMeet => {
            cand.family == IntentFamily::ReturnHome && !asks_carry_or_deliver(command)
        }
        Phase::Done => false,
    }
}

/// Ask T1 (`speculation::decide`) to pick the single candidate matching the
/// command's next required step (or `"none"` to safely defer to the slow planner).
pub(super) async fn select_goal_with_t1(
    command: &str,
    run: &[Segment],
    phase: Phase,
    candidates: &[GoalCandidate],
    tau: f64,
) -> Result<usize, String> {
    let mut criteria = serde_json::Map::new();
    for (idx, cand) in candidates.iter().enumerate() {
        criteria.insert(idx.to_string(), json!(cand.description));
    }
    criteria.insert(
        "none".into(),
        json!(
            "None of the above fit the next required step (e.g., wrong entity or place role, following a moving person, the live observation needed to answer is already in hand, or an unsupported task)"
        ),
    );
    let completed: Vec<String> = run
        .iter()
        .flat_map(|seg| {
            seg.contracts
                .iter()
                .zip(&seg.signature)
                .filter(|(_, st)| st.as_str() == "ok")
                .map(|(c, _)| short_contract(c).to_string())
        })
        .collect();
    let state_payload = json!({
        "command": clauses::command_line(command),
        "phase": phase.key(),
        "completed_steps": completed,
    });
    let question = json!({
        "type": "choice",
        "instructions": "Select the single next physical subtask (with exact object, person, and location role) that directly advances the user's command from its current phase. For QA/counting/comparison commands at the initial phase, select going to the named place to inspect/observe it first; for meeting/greeting commands at the initial phase, select going to the named place to locate/meet the person first. Choose 'none' if the entity/place role is swapped, if the needed observation is already available, or if none fit cleanly.",
        "criteria": criteria,
    });
    let key =
        crate::speculation::decide("task-memory-subtask", state_payload, question, |_| tau).await?;
    key.parse::<usize>()
        .ok()
        .filter(|&i| i < candidates.len())
        .ok_or_else(|| format!("unparseable T1 subtask choice: {key}"))
}

/// Rank stored [`SubtaskProgram`]s matching `goal` and compute their slot-based
/// `(old, new)` replacement spans + extra allowed places (e.g. mapped trash bin).
pub(super) fn rank_programs_for_goal(
    goal: &GoalCandidate,
    programs: &[SubtaskProgram],
    episodes: &[Episode],
    records: &HashMap<String, Record>,
    state: &Value,
) -> Vec<(usize, Spans, Vec<String>)> {
    // Rank tuple (ascending sort = best first):
    // (intent_penalty, granularity_penalty, place_changed, Reverse(score_micros), spans.len(), prefer_steps_penalty, Reverse(episode))
    type Rank = (u8, u8, u8, Reverse<u64>, usize, u8, Reverse<usize>);
    let mut ranked: Vec<(Rank, usize, Spans, Vec<String>)> = Vec::new();

    for (idx, prog) in programs.iter().enumerate() {
        if !goal.family.matches(&prog.intent) {
            continue;
        }
        let episode = &episodes[prog.episode];
        let prog_caps: Vec<&str> = prog
            .parts
            .iter()
            .flat_map(|(seg_idx, steps)| {
                episode
                    .segments
                    .get(*seg_idx)
                    .into_iter()
                    .flat_map(move |seg| {
                        steps
                            .iter()
                            .filter_map(move |&i| seg.contracts.get(i).map(|c| short_contract(c)))
                    })
            })
            .collect();
        let has_cap = |k: &str| prog_caps.contains(&k);
        let has_forbidden_for_nav = has_cap("pick") || has_cap("place") || has_cap("run_command");
        let intent_penalty: u8 = match goal.family {
            IntentFamily::Inspect => {
                if has_forbidden_for_nav || has_cap("ask_name") || !has_cap("navigate") {
                    continue;
                }
                if !(has_cap("find") || has_cap("snapshot")) {
                    continue;
                }
                u8::from(prog.intent != "inspect")
            }
            IntentFamily::Meet => {
                if has_forbidden_for_nav {
                    continue;
                }
                let wants_verify = goal.description.contains("verify whether");
                if wants_verify {
                    if !has_cap("ask_name") {
                        continue;
                    }
                    0
                } else {
                    if !has_cap("navigate") || !has_cap("find") || has_cap("ask_name") {
                        continue;
                    }
                    u8::from(!matches!(prog.intent.as_str(), "interact" | "meet"))
                }
            }
            IntentFamily::PickDeliver => {
                if !has_cap("pick") || !has_cap("place") {
                    continue;
                }
                0
            }
            IntentFamily::PickPlace => {
                if !has_cap("pick") || !has_cap("place") || !has_cap("navigate") {
                    continue;
                }
                0
            }
            IntentFamily::Acquire => {
                // Do not let object acquisition reuse a person-search template.
                let is_person_find = prog.parts.iter().any(|(seg_idx, steps)| {
                    episode.segments.get(*seg_idx).is_some_and(|seg| {
                        let Ok(reply) = serde_json::from_str::<Value>(&seg.reply) else {
                            return false;
                        };
                        let dos = crate::speculation::do_nodes(&reply["rtdl"]);
                        steps.iter().any(|&i| {
                            seg.contracts
                                .get(i)
                                .is_some_and(|c| short_contract(c) == "find")
                                && dos
                                    .get(i)
                                    .and_then(|n| n["args"]["label"].as_str())
                                    .is_some_and(|l| norm_label(l) == "person")
                        })
                    })
                });
                if is_person_find {
                    continue;
                }
                0
            }
            _ => 0,
        };
        // Reliability check (shared with `Record` accounting).
        let anywhere = records.get(&prog.shape).copied().unwrap_or_default();
        let target_place_key = goal.place.as_deref().unwrap_or("");
        let here = if target_place_key.is_empty() {
            Record::default()
        } else {
            records
                .get(&at_place(&prog.shape, target_place_key))
                .copied()
                .unwrap_or_default()
        };
        let retired = if target_place_key.is_empty() {
            anywhere.retired()
        } else {
            here.retired()
        };
        if retired {
            continue;
        }
        let score = anywhere.score_at(here);

        let mut spans: Spans = Vec::new();
        let mut extra_places: Vec<String> = Vec::new();
        let mut granularity_penalty: u8 = 0;
        let mut place_changed: u8 = 0;

        // 1. Place slot correspondence (respecting room vs furniture granularity).
        if let Some(new_place) = goal.place.as_deref() {
            let new_norm = norm_label(new_place);
            extra_places.push(new_norm.clone());
            if let Some(nr) = room_of_place(&new_norm, state) {
                extra_places.push(nr);
            }
            let old_place = prog
                .slots
                .iter()
                .find(|s| matches!(s.role.as_str(), "source" | "target" | "place"))
                .map(|s| norm_label(&s.value));
            let Some(old_norm) = old_place else {
                // `pick`, `pick_deliver`, and `AfterPersonFind` verify-name do not require a place slot.
                let verify_person = goal.family == IntentFamily::Meet
                    && goal.description.contains("verify whether");
                if !matches!(goal.family, IntentFamily::Pick | IntentFamily::PickDeliver)
                    && !verify_person
                {
                    continue;
                }
                let ok_spans = build_object_spans(goal, prog, episode, &mut spans);
                if !ok_spans {
                    continue;
                }
                let score_key = Reverse((score * 1e6) as u64);
                ranked.push((
                    (
                        intent_penalty,
                        1,
                        0,
                        score_key,
                        spans.len(),
                        0,
                        Reverse(prog.episode),
                    ),
                    idx,
                    spans,
                    extra_places,
                ));
                continue;
            };
            if old_norm != new_norm {
                place_changed = 1;
                let old_furn = is_furniture(&old_norm, state);
                let new_furn = is_furniture(&new_norm, state);
                if old_furn == new_furn {
                    spans.push((old_norm, new_norm));
                } else if !old_furn && new_furn {
                    // Stored program searched a room; target is a furniture inside `new_room`.
                    // Map the room safely so `find.args.region` stays a valid room name.
                    let Some(new_room) = room_of_place(&new_norm, state) else {
                        continue;
                    };
                    granularity_penalty = 1;
                    if old_norm != new_room {
                        spans.push((old_norm, new_room));
                    } else {
                        place_changed = 0;
                    }
                } else {
                    // Do not turn a specific furniture pose into an arbitrary whole-room search.
                    continue;
                }
            }
        }

        // 2. Object slot correspondence (grounded directly in the sliced RTDL tree's
        //    actual `find.args.label` / `pick.args.object` / `seg.labels` values).
        if !build_object_spans(goal, prog, episode, &mut spans) {
            continue;
        }

        spans.sort();
        spans.dedup();
        // Reject conflicting rewrites of the same old string.
        if spans
            .iter()
            .any(|(o, n)| spans.iter().any(|(o2, n2)| o == o2 && n != n2))
        {
            continue;
        }

        let prefer_steps_penalty = match (goal.family, prog.intent.as_str()) {
            // Prefer dynamic `scene_goal_near` approach over static anchor navigate on `Pick`.
            (IntentFamily::Pick, "pick") => u8::from(!has_cap("goal_near")),
            // Prefer dynamic `scene_goal_near` on fused `PickDeliver`.
            (IntentFamily::PickDeliver, "pick_deliver") => u8::from(!has_cap("goal_near")),
            // Prefer `goal_near` + trailing `return_home` (6+ steps) on fused `PickPlace`.
            (IntentFamily::PickPlace, "pick_place") => {
                let total_steps: usize = prog.parts.iter().map(|(_, st)| st.len()).sum();
                let no_goal_near = u8::from(!has_cap("goal_near"));
                let no_return = u8::from(prog_caps.last() != Some(&"navigate") || total_steps < 5);
                no_goal_near * 2 + no_return
            }
            // Prefer single-step `place + return_home` (3+ steps) on `Place` so Tree 1
            // completes disposal and return in one shot when possible.
            (IntentFamily::Place, "place") => {
                let total_steps: usize = prog.parts.iter().map(|(_, st)| st.len()).sum();
                u8::from(total_steps < 3)
            }
            // Prefer `"find"` over multi-tree `"retrieve"` for category words so T1/D3
            // can verify live observations; prefer `"retrieve"` when concrete object matches.
            (IntentFamily::Acquire, "retrieve") => {
                let is_cat = goal.object.as_deref().is_some_and(is_category_word);
                u8::from(is_cat)
            }
            _ => 0,
        };
        let score_key = Reverse((score * 1e6) as u64);
        ranked.push((
            (
                intent_penalty,
                granularity_penalty,
                place_changed,
                score_key,
                spans.len(),
                prefer_steps_penalty,
                Reverse(prog.episode),
            ),
            idx,
            spans,
            extra_places,
        ));
    }

    ranked.sort_by_key(|(rank, ..)| *rank);
    ranked
        .into_iter()
        .map(|(_, idx, spans, extra)| (idx, spans, extra))
        .collect()
}

fn build_object_spans(
    goal: &GoalCandidate,
    prog: &SubtaskProgram,
    episode: &Episode,
    spans: &mut Spans,
) -> bool {
    let Some(new_obj_raw) = goal.object.as_deref() else {
        return true;
    };
    if matches!(
        goal.family,
        IntentFamily::Place
            | IntentFamily::Deliver
            | IntentFamily::Inspect
            | IntentFamily::Meet
            | IntentFamily::ReturnHome
            | IntentFamily::Go
    ) {
        // Placing/delivering acts on the currently held object; do not rewrite place targets
        // with object spans unless the sliced tree itself explicitly names a kept object.
        return true;
    }
    let new_obj = norm_label(new_obj_raw);
    let mut tree_objs: Vec<String> = Vec::new();
    for (seg_idx, steps) in &prog.parts {
        let Some(seg) = episode.segments.get(*seg_idx) else {
            continue;
        };
        let Ok(reply) = serde_json::from_str::<Value>(&seg.reply) else {
            continue;
        };
        let Some(sliced) = clauses::slice(&reply["rtdl"], steps) else {
            continue;
        };
        let mut raw_labels = Vec::new();
        collect_label_args(&sliced, &mut raw_labels);
        for id in ids_in(&sliced) {
            if let Some(lbl) = seg.labels.get(&id) {
                raw_labels.push(lbl.clone());
            }
        }
        for lbl in raw_labels {
            let nl = norm_label(&lbl);
            if !nl.is_empty() && nl != "person" && !tree_objs.contains(&nl) {
                tree_objs.push(nl);
            }
        }
    }
    if tree_objs.is_empty() {
        for slot in &prog.slots {
            if slot.role == "object" {
                let nl = norm_label(&slot.value);
                if !nl.is_empty() && !tree_objs.contains(&nl) {
                    tree_objs.push(nl);
                }
            }
        }
    }
    if tree_objs.len() > 1 {
        return false;
    }
    if let Some(old_obj) = tree_objs.into_iter().next()
        && old_obj != new_obj
    {
        spans.push((old_obj, new_obj));
    }
    true
}
