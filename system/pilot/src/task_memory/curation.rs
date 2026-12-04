//! Post-task asynchronous memory curation using the slow model (off the critical
//! path), plus deterministic safety filtering, distilled lessons, and curated
//! failure recoveries.

use super::subtasks::{self, Slot, Subtask};
use super::{Episode, Segment, clauses, log, nodes, norm_label, serves_alone};
use crate::vlm::{Message, ReplyShape, VlmClient, VlmStreamItem};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Diagnostic/inspection capabilities dropped unless a kept step references
/// their bound variable.
const DIAGNOSTIC_CAPS: &[&str] = &[
    "snapshot",
    "depth_snapshot",
    "get_object_context",
    "list_objects",
    "list_regions",
    "get_robot_context",
];

/// Timeout for the background slow-model curation request.
const CURATE_TIMEOUT: Duration = Duration::from_secs(45);

/// Maximum lessons kept in the store.
pub(super) const MAX_LESSONS: usize = 30;

/// Maximum failure recoveries kept in the store.
pub(super) const MAX_RECOVERIES: usize = 30;

const CURATION_PROMPT: &str = "You curate a household robot's reusable task memory after a completed run (off the critical path).
Decide which executed steps are clean, efficient, and self-contained enough to store for future tasks, and which noisy/wasteful steps to discard.

Rules for `segments` (positive reusable steps):
1. Output 0-based step indices (`keep_steps`) ONLY from steps whose outcome is `ok`. Never keep `empty`, `failed`, `canceled`, or `skipped` steps.
2. ALWAYS drop redundant diagnostic steps (`snapshot`, `depth_snapshot`, `get_object_context`, `list_objects`, `list_regions`, `get_robot_context`) unless a kept acting step explicitly references their `bind` variable, EXCEPT on pure observation/QA/counting/comparison episodes (no `pick`/`place`/`ask_name`), where `snapshot` is the primary inspection step and MUST be kept.
3. ALWAYS drop empty-search detours (`navigate` + `find` returning `empty`) and duplicate searches.
4. Keep preconditions intact: NEVER keep a standalone `pick` unless that same tree (or an immediately preceding kept tree) includes approaching the object (`goal_near` + `navigate`, or `navigate` to the placement).
5. Keep clean, minimal segments, INCLUDING final return-to-origin `navigate` steps (returning to the instruction point is required by the command). Omit any tree whose kept steps would be empty.
6. Set `keep_episode` to true only if at least one clean, useful segment remains.

Rules for `recoveries` (optional, 0-2 items):
- Only if a step had outcome `failed` in an earlier tree and a later tree succeeded at the same subgoal (e.g., `pick` failed out-of-reach and later `goal_near` + `navigate` + `pick` succeeded). Record `failed_tree`, `failed_step`, `failed_contract` (short name like `pick`), `place` (furniture/room name if relevant, else `\"\"`), `recovery_tree`, and `recovery_steps` (all `ok` indices, including the approach and action).

Rules for `lessons` (0-2 items, STRICTLY factual and generalizable):
- Emit a lesson ONLY if this run revealed a non-obvious environment/skill fact useful to future planning or pre-planning:
  * A failure cause and what worked (e.g., at `dishwasher`, use `goal_near` + `navigate` before `pick`; `cooking table` had no free space).
  * A category-to-concrete mapping or search trap (e.g., searching category `food` returned empty; concrete label in `living room` is `instant_noodles` or `cornflakes`).
- Omit trivial lessons when everything succeeded normally without surprises.
- NEVER include transient object IDs (`scene.object.*`) or raw `(x,y)` coordinates in `rule`.
- Each lesson: `scope` (`\"place\"|\"object\"|\"skill\"|\"general\"`), `key` (lowercase room/furniture/object/category/skill), `rule` (<= 22 words, concrete and actionable).

Respond ONLY with a valid JSON object:
{
  \"keep_episode\": true,
  \"segments\": [{\"tree\": 0, \"keep_steps\": [0, 1]}],
  \"recoveries\": [{\"failed_tree\": 0, \"failed_step\": 2, \"failed_contract\": \"pick\", \"place\": \"dishwasher\", \"recovery_tree\": 1, \"recovery_steps\": [0, 1, 2]}],
  \"lessons\": [{\"scope\": \"place\", \"key\": \"dishwasher\", \"rule\": \"Approach with goal_near and navigate before pick at the dishwasher.\"}],
  \"subtasks\": [
    {\"intent\": \"find\", \"summary\": \"locate apple in kitchen\", \"slots\": [{\"role\": \"object\", \"value\": \"apple\"}, {\"role\": \"source\", \"value\": \"kitchen\"}], \"steps\": [{\"tree\": 0, \"steps\": [0, 1]}]},
    {\"intent\": \"place\", \"summary\": \"place object on coffee table\", \"slots\": [{\"role\": \"target\", \"value\": \"coffee table\"}], \"steps\": [{\"tree\": 1, \"steps\": [0, 1]}]}
  ],
  \"drop_reasons\": [\"...\"]
}

Rules for `subtasks` (optional, 0-4 parameterized reusable subtasks covering the kept segments):
- Abstract the kept `ok` steps into self-contained subtasks independent of phrasing (`intent` in `\"find\"|\"pick\"|\"retrieve\"|\"place\"|\"deliver\"|\"go\"|\"interact\"|\"inspect\"|\"follow\"|\"return_home\"`).
- For observation/QA/counting/comparison tasks (no `pick`/`place`/`ask_name`), keep the navigation + `find`/`snapshot` inspection steps as an `\"inspect\"` subtask (`slots: [{\"role\": \"target\", \"value\": \"<furniture or room>\"}]`) so future QA tasks reuse the physical approach & perception setup without caching answers.
- List typed `slots` (`role` in `\"object\"|\"source\"|\"target\"|\"person\"|\"place\"`, lowercase concrete values; NEVER `scene.object.*` IDs or coordinates).
- Reference ONLY kept `ok` step indices in `steps`: `[{\"tree\": <orig_tree_idx>, \"steps\": [<orig_step_idx>, ...]}]`.";

/// A distilled, generalizable lesson extracted off-critical-path for
/// conditioning future slow-model planning and D3 pre-planning.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub(super) struct Lesson {
    pub(super) scope: String,
    pub(super) key: String,
    pub(super) rule: String,
    #[serde(default)]
    pub(super) when: f64,
}

/// A verified recovery segment extracted from a failed step followed by a
/// successful retry, keyed by `(failed_contract, place)`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub(super) struct Recovery {
    pub(super) failed_contract: String,
    #[serde(default)]
    pub(super) place: String,
    pub(super) command: String,
    pub(super) segment: Segment,
    #[serde(default)]
    pub(super) when: f64,
}

/// Output of curating one completed episode.
pub(super) struct Curated {
    pub(super) episode: Option<Episode>,
    pub(super) lessons: Vec<Lesson>,
    pub(super) recoveries: Vec<Recovery>,
    pub(super) kept_steps: usize,
}

#[derive(Deserialize)]
pub(super) struct CuratorOutput {
    #[serde(default)]
    keep_episode: bool,
    #[serde(default)]
    segments: Vec<CuratedSeg>,
    #[serde(default)]
    recoveries: Vec<CuratedRecovery>,
    #[serde(default)]
    lessons: Vec<CuratedLesson>,
    #[serde(default)]
    subtasks: Vec<CuratedSubtask>,
    #[serde(default)]
    drop_reasons: Vec<String>,
}

#[derive(Deserialize)]
struct CuratedSubtask {
    #[serde(default)]
    intent: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    slots: Vec<CuratedSlot>,
    #[serde(default)]
    steps: Vec<CuratedSubtaskSteps>,
}

#[derive(Deserialize)]
struct CuratedSlot {
    #[serde(default)]
    role: String,
    #[serde(default)]
    value: String,
}

#[derive(Deserialize)]
struct CuratedSubtaskSteps {
    tree: usize,
    #[serde(default)]
    steps: Vec<usize>,
}

#[derive(Deserialize)]
struct CuratedSeg {
    tree: usize,
    #[serde(default)]
    keep_steps: Vec<usize>,
}

#[derive(Deserialize)]
struct CuratedRecovery {
    failed_tree: usize,
    failed_step: usize,
    #[serde(default)]
    failed_contract: String,
    #[serde(default)]
    place: String,
    recovery_tree: usize,
    #[serde(default)]
    recovery_steps: Vec<usize>,
}

#[derive(Deserialize)]
struct CuratedLesson {
    #[serde(default)]
    scope: String,
    #[serde(default)]
    key: String,
    #[serde(default)]
    rule: String,
}

/// Curate `episode` asynchronously with `vlm`, falling back to deterministic
/// pruning if the model call fails or times out.
pub(super) async fn curate_episode(vlm: VlmClient, episode: Episode) -> Curated {
    let started = Instant::now();
    let orig_steps: usize = episode.segments.iter().map(|s| s.contracts.len()).sum();
    let summary = summarize_episode(&episode);
    let messages = [Message::system(CURATION_PROMPT), Message::user(&summary)];

    let raw = match call_curator(&vlm, &messages).await {
        Ok(text) => text,
        Err(why) => {
            let curated = prune_deterministic(&episode);
            log(json!({
                "what": "curate", "source": "fallback", "why": why,
                "ms": started.elapsed().as_millis() as u64,
                "orig_steps": orig_steps, "kept_steps": curated.kept_steps,
                "kept_segments": curated.episode.as_ref().map_or(0, |e| e.segments.len()),
            }));
            return curated;
        }
    };

    match parse_curator_json(&raw) {
        Ok(output) => {
            let drop_reasons = output.drop_reasons.clone();
            let curated = apply_curation(&episode, output);
            log(json!({
                "what": "curate", "source": "vlm",
                "ms": started.elapsed().as_millis() as u64,
                "orig_steps": orig_steps, "kept_steps": curated.kept_steps,
                "kept_segments": curated.episode.as_ref().map_or(0, |e| e.segments.len()),
                "lessons": curated.lessons.len(),
                "recoveries": curated.recoveries.len(),
                "subtasks": curated.episode.as_ref().map_or(0, |e| e.subtasks.len()),
                "drop_reasons": drop_reasons,
            }));
            curated
        }
        Err(why) => {
            let curated = prune_deterministic(&episode);
            log(json!({
                "what": "curate", "source": "fallback_parse", "why": why,
                "ms": started.elapsed().as_millis() as u64,
                "orig_steps": orig_steps, "kept_steps": curated.kept_steps,
                "kept_segments": curated.episode.as_ref().map_or(0, |e| e.segments.len()),
            }));
            curated
        }
    }
}

async fn call_curator(vlm: &VlmClient, messages: &[Message]) -> Result<String, String> {
    let mut stream = tokio::time::timeout(
        CURATE_TIMEOUT,
        vlm.chat_stream(
            messages,
            &[],
            Some("segue-memory-curate"),
            ReplyShape::RtdlJsonObject,
        ),
    )
    .await
    .map_err(|_| "curation request timed out".to_string())?
    .map_err(|e| format!("curation stream failed: {e}"))?;

    let mut text = String::new();
    while let Some(item) = tokio::time::timeout(CURATE_TIMEOUT, stream.next())
        .await
        .map_err(|_| "curation stream chunk timed out".to_string())?
    {
        match item.map_err(|e| format!("curation stream error: {e}"))? {
            VlmStreamItem::TextDelta(delta) => text.push_str(&delta),
            VlmStreamItem::Finish
            | VlmStreamItem::Usage(_)
            | VlmStreamItem::ReasoningDelta(_)
            | VlmStreamItem::ToolCall(_) => {}
        }
    }
    if text.trim().is_empty() {
        return Err("empty curation response".to_string());
    }
    Ok(text)
}

pub(super) fn parse_curator_json(raw: &str) -> Result<CuratorOutput, String> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .unwrap_or(trimmed)
        .trim();
    let json_slice = if let (Some(lo), Some(hi)) = (stripped.find('{'), stripped.rfind('}')) {
        &stripped[lo..=hi]
    } else {
        stripped
    };
    serde_json::from_str::<CuratorOutput>(json_slice).map_err(|e| format!("bad curator json: {e}"))
}

fn summarize_episode(episode: &Episode) -> String {
    let cmd = clauses::command_line(&episode.command);
    let mut lines = vec![format!("Command: {cmd}"), "Executed trees:".to_string()];
    for (t, seg) in episode.segments.iter().enumerate() {
        let reply: Value = serde_json::from_str(&seg.reply).unwrap_or_default();
        let dos = crate::speculation::do_nodes(&reply["rtdl"]);
        lines.push(format!("  Tree {t} (found={:?}):", seg.found));
        for (i, contract) in seg.contracts.iter().enumerate() {
            let short = contract.rsplit('/').next().unwrap_or(contract);
            let outcome = seg.signature.get(i).map_or("?", String::as_str);
            let node = dos.get(i).copied();
            let bind = node.and_then(|n| n["bind"].as_str());
            let args = compact_args(node.map(|n| &n["args"]));
            let bstr = bind.map_or(String::new(), |b| format!(" bind={b}"));
            lines.push(format!("    step {i}: {short}({args}){bstr} -> {outcome}"));
        }
    }
    lines.join("\n")
}

fn compact_args(args: Option<&Value>) -> String {
    let Some(map) = args.and_then(Value::as_object) else {
        return String::new();
    };
    let parts: Vec<String> = map
        .iter()
        .map(|(k, v)| {
            if k == "goal"
                && let Some(pos) = crate::watch::position(v)
            {
                return format!("goal=({:.1},{:.1})", pos.0, pos.1);
            }
            let s = v.to_string();
            if s.len() > 45 {
                let end = s.floor_char_boundary(42);
                format!("{k}={}...", &s[..end])
            } else {
                format!("{k}={s}")
            }
        })
        .collect();
    parts.join(", ")
}

/// Apply validated slow-model curation output with deterministic safety guards.
fn is_observation_only_episode(episode: &Episode) -> bool {
    !episode.segments.iter().any(|s| {
        s.contracts
            .iter()
            .any(|c| matches!(super::short_contract(c), "pick" | "place" | "ask_name"))
    })
}

pub(super) fn apply_curation(episode: &Episode, output: CuratorOutput) -> Curated {
    let mut kept_segments: Vec<Segment> = Vec::new();
    let mut step_map: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut seen_trees: HashSet<usize> = HashSet::new();
    let mut prev_approached = false;
    let keep_snapshot = is_observation_only_episode(episode);

    if output.keep_episode {
        for cur_seg in output.segments {
            if cur_seg.tree >= episode.segments.len() || !seen_trees.insert(cur_seg.tree) {
                continue;
            }
            let seg = &episode.segments[cur_seg.tree];
            let mut valid: Vec<usize> = cur_seg
                .keep_steps
                .into_iter()
                .filter(|&i| {
                    i < seg.contracts.len() && seg.signature.get(i).is_some_and(|st| st == "ok")
                })
                .collect();
            if keep_snapshot
                && valid
                    .iter()
                    .any(|&i| clauses::kind_of(seg, i) == "navigate")
                && !valid
                    .iter()
                    .any(|&i| clauses::kind_of(seg, i) == "snapshot")
                && let Some(snap_idx) = (0..seg.contracts.len()).find(|&i| {
                    clauses::kind_of(seg, i) == "snapshot"
                        && seg.signature.get(i).is_some_and(|st| st == "ok")
                })
            {
                valid.push(snap_idx);
            }
            valid.sort_unstable();
            valid.dedup();
            let valid = strip_unused_diagnostics_opts(seg, &valid, keep_snapshot);
            if valid.is_empty() {
                continue;
            }
            let acting = clauses::acting_kinds(seg, &valid);
            let final_steps =
                if matches!(acting.first().map(String::as_str), Some("pick" | "place"))
                    && !prev_approached
                {
                    // Drop leading naked `pick` / `place` steps lacking a kept `navigate` precondition.
                    valid
                        .into_iter()
                        .skip_while(|&i| {
                            matches!(
                                clauses::kind_of(seg, i).as_str(),
                                "pick" | "place" | "goal_near"
                            )
                        })
                        .collect()
                } else {
                    valid
                };
            if final_steps.is_empty() {
                continue;
            }
            if let Some(sliced) = slice_segment(seg, &final_steps) {
                let kept_idx = kept_segments.len();
                for (new_step, &orig_step) in final_steps.iter().enumerate() {
                    step_map.insert((cur_seg.tree, orig_step), (kept_idx, new_step));
                }
                prev_approached = ends_with_nav(&sliced);
                kept_segments.push(sliced);
            }
        }
    }

    let curated_subtasks = extract_subtasks(&kept_segments, &step_map, output.subtasks);
    let recoveries = extract_recoveries(episode, output.recoveries);
    let lessons = extract_lessons(output.lessons, episode.when);
    let kept_steps: usize = kept_segments.iter().map(|s| s.contracts.len()).sum();
    let curated_episode = (!kept_segments.is_empty()).then(|| {
        let mut ep = Episode {
            command: episode.command.clone(),
            segments: kept_segments,
            when: episode.when,
            subtasks: curated_subtasks,
        };
        if ep.subtasks.is_empty() {
            ep.subtasks = subtasks::extract_from_trace(&ep);
        }
        ep
    });

    Curated {
        episode: curated_episode,
        lessons,
        recoveries,
        kept_steps,
    }
}

/// Deterministic fallback pruning: keep only trees with no `empty`/`failed`/`canceled`
/// steps, strip unreferenced diagnostics, and guard against leading naked `pick`.
pub(super) fn prune_deterministic(episode: &Episode) -> Curated {
    let mut kept_segments: Vec<Segment> = Vec::new();
    let mut prev_approached = false;
    let keep_snapshot = is_observation_only_episode(episode);

    for seg in &episode.segments {
        if seg.signature.is_empty() || seg.signature.iter().any(|s| s != "ok") {
            prev_approached = false;
            continue;
        }
        let all: Vec<usize> = (0..seg.contracts.len()).collect();
        let valid = strip_unused_diagnostics_opts(seg, &all, keep_snapshot);
        if valid.is_empty() {
            continue;
        }
        let acting = clauses::acting_kinds(seg, &valid);
        if matches!(acting.first().map(String::as_str), Some("pick" | "place")) && !prev_approached
        {
            prev_approached = false;
            continue;
        }
        if let Some(sliced) = slice_segment(seg, &valid) {
            prev_approached = ends_with_nav(&sliced);
            kept_segments.push(sliced);
        }
    }

    let kept_steps: usize = kept_segments.iter().map(|s| s.contracts.len()).sum();
    let curated_episode = (!kept_segments.is_empty()).then(|| {
        let mut ep = Episode {
            command: episode.command.clone(),
            segments: kept_segments,
            when: episode.when,
            subtasks: Vec::new(),
        };
        ep.subtasks = subtasks::extract_from_trace(&ep);
        ep
    });
    Curated {
        episode: curated_episode,
        lessons: Vec::new(),
        recoveries: Vec::new(),
        kept_steps,
    }
}

/// Strip diagnostic steps (`snapshot`, `depth_snapshot`, `get_object_context`,
/// etc.) unless another kept step references their `bind` variable.
pub(super) fn strip_unused_diagnostics(seg: &Segment, steps: &[usize]) -> Vec<usize> {
    strip_unused_diagnostics_opts(seg, steps, false)
}

/// Like [`strip_unused_diagnostics`], optionally preserving `camera_snapshot`
/// for pure observation/QA episodes where visual inspection is the primary goal.
pub(super) fn strip_unused_diagnostics_opts(
    seg: &Segment,
    steps: &[usize],
    keep_snapshot: bool,
) -> Vec<usize> {
    let Ok(reply) = serde_json::from_str::<Value>(&seg.reply) else {
        return steps.to_vec();
    };
    let dos = crate::speculation::do_nodes(&reply["rtdl"]);
    let mut referenced: HashSet<String> = HashSet::new();
    for &i in steps {
        if let Some(node) = dos.get(i) {
            for v in nodes(&node["args"]) {
                if let Some(var) = v
                    .as_object()
                    .filter(|fields| crate::expression::is_reference(fields))
                    .and_then(|fields| fields.get("var"))
                    .and_then(Value::as_str)
                {
                    referenced.insert(var.to_string());
                }
            }
        }
    }
    steps
        .iter()
        .copied()
        .filter(|&i| {
            let kind = clauses::kind_of(seg, i);
            if keep_snapshot && kind == "snapshot" {
                return true;
            }
            if !DIAGNOSTIC_CAPS.contains(&kind.as_str()) {
                return true;
            }
            dos.get(i)
                .and_then(|n| n["bind"].as_str())
                .is_some_and(|b| referenced.contains(b))
        })
        .collect()
}

/// Slice a segment down to `steps` using `clauses::slice` and rebuild its
/// aligned `op_ids`, `contracts`, and `signature`.
pub(super) fn slice_segment(seg: &Segment, steps: &[usize]) -> Option<Segment> {
    if steps.is_empty() {
        return None;
    }
    let mut reply: Value = serde_json::from_str(&seg.reply).ok()?;
    let sliced = clauses::slice(&reply["rtdl"], steps)?;
    let sliced_dos = crate::speculation::do_nodes(&sliced);
    if sliced_dos.len() != steps.len() {
        return None;
    }
    reply["rtdl"] = sliced;
    Some(Segment {
        reply: reply.to_string(),
        op_ids: steps
            .iter()
            .filter_map(|&i| seg.op_ids.get(i).cloned())
            .collect(),
        contracts: steps
            .iter()
            .filter_map(|&i| seg.contracts.get(i).cloned())
            .collect(),
        signature: steps
            .iter()
            .filter_map(|&i| seg.signature.get(i).cloned())
            .collect(),
        heard: seg.heard.clone(),
        found: seg.found.clone(),
        labels: seg.labels.clone(),
        places: seg.places.clone(),
        robot: seg.robot,
        reused: false,
        plan: None,
    })
}

fn ends_with_nav(seg: &Segment) -> bool {
    let last_kind = (0..seg.contracts.len())
        .rev()
        .map(|i| clauses::kind_of(seg, i))
        .find(|k| !DIAGNOSTIC_CAPS.contains(&k.as_str()));
    matches!(last_kind.as_deref(), Some("navigate"))
}

fn extract_recoveries(episode: &Episode, items: Vec<CuratedRecovery>) -> Vec<Recovery> {
    let mut out = Vec::new();
    for item in items.into_iter().take(2) {
        let Some(failed_seg) = episode.segments.get(item.failed_tree) else {
            continue;
        };
        if failed_seg
            .signature
            .get(item.failed_step)
            .map(String::as_str)
            != Some("failed")
        {
            continue;
        }
        let actual_contract = clauses::kind_of(failed_seg, item.failed_step);
        let failed_contract = if item.failed_contract.trim().is_empty() {
            actual_contract
        } else {
            item.failed_contract.trim().to_lowercase()
        };
        let Some(rec_seg) = episode.segments.get(item.recovery_tree) else {
            continue;
        };
        let mut valid: Vec<usize> = item
            .recovery_steps
            .into_iter()
            .filter(|&i| {
                i < rec_seg.contracts.len() && rec_seg.signature.get(i).is_some_and(|st| st == "ok")
            })
            .collect();
        valid.sort_unstable();
        valid.dedup();
        let valid = strip_unused_diagnostics(rec_seg, &valid);
        let kinds: Vec<String> = valid
            .iter()
            .map(|&i| clauses::kind_of(rec_seg, i))
            .collect();
        // A valid recovery must contain both an approach/prep step and the retried action.
        let has_action = kinds.iter().any(|k| k == &failed_contract);
        let has_approach = kinds.iter().any(|k| k == "navigate");
        if !has_action || !has_approach {
            continue;
        }
        if let Some(segment) = slice_segment(rec_seg, &valid) {
            out.push(Recovery {
                failed_contract,
                place: item.place.trim().to_lowercase(),
                command: episode.command.clone(),
                segment,
                when: episode.when,
            });
        }
    }
    out
}

fn extract_subtasks(
    kept_segments: &[Segment],
    step_map: &HashMap<(usize, usize), (usize, usize)>,
    items: Vec<CuratedSubtask>,
) -> Vec<Subtask> {
    let mut out: Vec<Subtask> = Vec::new();
    for item in items.into_iter().take(6) {
        let Some(intent) = subtasks::normalize_intent(&item.intent) else {
            continue;
        };
        let mut by_seg: HashMap<usize, Vec<usize>> = HashMap::new();
        for group in item.steps {
            for orig_step in group.steps {
                if let Some(&(ks, kstep)) = step_map.get(&(group.tree, orig_step)) {
                    by_seg.entry(ks).or_default().push(kstep);
                }
            }
        }
        let mut parts: Vec<(usize, Vec<usize>)> = by_seg.into_iter().collect();
        parts.sort_by_key(|(ks, _)| *ks);
        let mut valid_parts: Vec<(usize, Vec<usize>)> = Vec::new();
        for (ks, mut steps) in parts {
            steps.sort_unstable();
            steps.dedup();
            if let Some(seg) = kept_segments.get(ks)
                && !steps.is_empty()
                && serves_alone(seg, &steps)
            {
                valid_parts.push((ks, steps));
            }
        }
        if valid_parts.is_empty() {
            continue;
        }
        let mut slots: Vec<Slot> = Vec::new();
        for s in item.slots {
            let Some(role) = subtasks::normalize_role(&s.role) else {
                continue;
            };
            let val = norm_label(s.value.trim());
            if val.is_empty()
                || val.len() > 64
                || val.contains("scene.object.")
                || has_raw_coords(&val)
            {
                continue;
            }
            if !slots.iter().any(|e| e.role == role && e.value == val) {
                slots.push(Slot { role, value: val });
            }
        }
        let summary = item.summary.trim();
        let summary = if summary.is_empty() || summary.len() > 100 {
            intent.clone()
        } else {
            summary.to_string()
        };
        out.push(Subtask {
            intent,
            summary,
            slots,
            parts: valid_parts,
        });
    }
    out
}

fn extract_lessons(items: Vec<CuratedLesson>, when: f64) -> Vec<Lesson> {
    let mut out = Vec::new();
    for item in items.into_iter().take(2) {
        let rule = item.rule.trim();
        let key = item.key.trim().to_lowercase();
        let scope = item.scope.trim().to_lowercase();
        if rule.is_empty()
            || rule.len() > 180
            || key.is_empty()
            || !matches!(scope.as_str(), "place" | "object" | "skill" | "general")
            || rule.contains("scene.object.")
            || has_raw_coords(rule)
        {
            continue;
        }
        out.push(Lesson {
            scope,
            key,
            rule: rule.to_string(),
            when,
        });
    }
    out
}

/// Reject raw `(x,y)` coordinates in generalizable lessons.
fn has_raw_coords(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            let rest = &text[i + 1..];
            if let Some(close) = rest.find(')') {
                let inside = &rest[..close];
                if let Some((a, b)) = inside.split_once(',')
                    && a.trim().parse::<f64>().is_ok()
                    && b.trim().parse::<f64>().is_ok()
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Merge new lessons into `existing`, deduplicating by `(scope, key, rule)`
/// (case-insensitive) and capping to `MAX_LESSONS`.
pub(super) fn merge_lessons(existing: &mut Vec<Lesson>, incoming: Vec<Lesson>) {
    for lesson in incoming {
        let dup = existing.iter().position(|e| {
            e.scope == lesson.scope
                && e.key == lesson.key
                && e.rule.eq_ignore_ascii_case(&lesson.rule)
        });
        if let Some(idx) = dup {
            existing[idx].when = lesson.when;
        } else {
            existing.push(lesson);
        }
    }
    if existing.len() > MAX_LESSONS {
        let over = existing.len() - MAX_LESSONS;
        existing.drain(..over);
    }
}

/// Merge new recoveries into `existing`, keeping at most 2 per
/// `(failed_contract, place)` and capping to `MAX_RECOVERIES`.
pub(super) fn merge_recoveries(existing: &mut Vec<Recovery>, incoming: Vec<Recovery>) {
    for rec in incoming {
        while existing
            .iter()
            .filter(|e| e.failed_contract == rec.failed_contract && e.place == rec.place)
            .count()
            >= 2
        {
            if let Some(idx) = existing
                .iter()
                .position(|e| e.failed_contract == rec.failed_contract && e.place == rec.place)
            {
                existing.remove(idx);
            }
        }
        existing.push(rec);
    }
    if existing.len() > MAX_RECOVERIES {
        let over = existing.len() - MAX_RECOVERIES;
        existing.drain(..over);
    }
}
