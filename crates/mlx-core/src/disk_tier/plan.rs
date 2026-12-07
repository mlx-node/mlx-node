//! Where a hybrid prefill publishes states (Splash
//! `Engine::configureDraftStatePlan`) and which rows its draft window
//! captures for them (Splash `planDraftContext`).

use napi::bindgen_prelude::*;

mod types {
    /// One planned state: a disposable point is a checkpoint (Splash
    /// `Request::StateBoundary`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct StateBoundary {
        pub tokens: u32,
        pub disposable: bool,
    }

    /// `window` is the draft's sliding window (Splash `draftContextTokens`, the
    /// minimum junction gain); `interval` the checkpoint spacing (Splash
    /// `kPrefillCheckpointTokens`); `chunk` the checkpoint margin, a constant
    /// (Splash `prefillTokenBudget`).
    #[derive(Clone, Copy, Debug)]
    pub struct PlanInputs {
        pub resume: u32,
        pub junction: u32,
        pub prompt_replay: u32,
        pub replay_state: u32,
        pub window: u32,
        pub interval: u32,
        pub chunk: u32,
    }

    /// Rows `[begin, end)` the draft window captures; `reset` starts the window
    /// empty at `begin` (Splash `DraftCaptureSpan`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CaptureSpan {
        pub begin: u32,
        pub end: u32,
        pub reset: bool,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct DraftContextPlan {
        pub spans: Vec<CaptureSpan>,
        pub restores_draft_state: bool,
    }

    /// Rows the prefill ends a chunk at, and the checkpoints it passes without
    /// a capture (Splash `reserveCaptures` `passed`).
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct CommandBreaks {
        pub breaks: Vec<u32>,
        pub passed: Vec<u32>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use types::{CaptureSpan, CommandBreaks, DraftContextPlan, PlanInputs, StateBoundary};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use types::{CaptureSpan, CommandBreaks, DraftContextPlan, PlanInputs, StateBoundary};

/// The turn's states in token order, each in `(resume, replay_state]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StatePlan {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) boundaries: Vec<StateBoundary>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub boundaries: Vec<StateBoundary>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) prompt_replay: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub prompt_replay: u32,
}

impl StatePlan {
    /// Splash `Engine::keepsCheckpoint`: true when publishing `boundaries[index]`
    /// keeps the lane's prior rolling checkpoint instead of retiring it
    /// (prompt replay point or non-zero prompt head boundary).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn keeps_checkpoint(&self, index: usize, head_boundary: u32) -> bool {
        self.keeps_checkpoint_inner(index, head_boundary)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn keeps_checkpoint(&self, index: usize, head_boundary: u32) -> bool {
        self.keeps_checkpoint_inner(index, head_boundary)
    }

    fn keeps_checkpoint_inner(&self, index: usize, head_boundary: u32) -> bool {
        self.boundaries.get(index).is_some_and(|point| {
            !point.disposable
                && (point.tokens == self.prompt_replay
                    || (head_boundary > 0 && point.tokens == head_boundary))
        })
    }
}

/// Block-aligned prompt head boundary (`head_tokens / block * block`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn head_boundary_for(head_tokens: u32, block: u32) -> u32 {
    head_boundary_for_inner(head_tokens, block)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn head_boundary_for(head_tokens: u32, block: u32) -> u32 {
    head_boundary_for_inner(head_tokens, block)
}

fn head_boundary_for_inner(head_tokens: u32, block: u32) -> u32 {
    let block = block.max(1);
    head_tokens / block * block
}

/// Splash `ExecutionLimits::draftContextTokens` (`SPLASH_DRAFT_SLIDING_WINDOW`):
/// the window a load without a draft plans its states with, so its
/// checkpoints and junction gain match a draft load's.
pub(crate) const STATE_WINDOW_TOKENS: u32 = 2048;

#[cfg(all(test, not(feature = "test-hooks")))]
thread_local! {
    /// Stands in for [`STATE_WINDOW_TOKENS`] on this thread.
    pub(crate) static STATE_WINDOW_OVERRIDE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(feature = "test-hooks")]
thread_local! {
    /// Stands in for [`STATE_WINDOW_TOKENS`] on this thread.
    #[doc(hidden)]
    pub static STATE_WINDOW_OVERRIDE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

/// [`STATE_WINDOW_TOKENS`], or the test override on this thread.
pub(crate) fn state_window_tokens() -> u32 {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(window) = STATE_WINDOW_OVERRIDE.with(std::cell::Cell::get) {
        return window;
    }
    STATE_WINDOW_TOKENS
}

/// Splash `kPrefillCheckpointTokens`: two draft windows, whole KV blocks.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn checkpoint_interval(window: u32, block: u32) -> u32 {
    checkpoint_interval_inner(window, block)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn checkpoint_interval(window: u32, block: u32) -> u32 {
    checkpoint_interval_inner(window, block)
}

fn checkpoint_interval_inner(window: u32, block: u32) -> u32 {
    window.saturating_mul(2).next_multiple_of(block.max(1))
}

/// Splash `Engine::replayStateBoundary`: the prompt's replay point while
/// the lane replays the prompt alone, else the last whole block before the
/// history's last token, a state no later request shares.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn replay_state_boundary(
    exact: u32,
    prompt_tokens: u32,
    prompt_replay: u32,
    block: u32,
) -> u32 {
    replay_state_boundary_inner(exact, prompt_tokens, prompt_replay, block)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn replay_state_boundary(
    exact: u32,
    prompt_tokens: u32,
    prompt_replay: u32,
    block: u32,
) -> u32 {
    replay_state_boundary_inner(exact, prompt_tokens, prompt_replay, block)
}

fn replay_state_boundary_inner(
    exact: u32,
    prompt_tokens: u32,
    prompt_replay: u32,
    block: u32,
) -> u32 {
    if exact == prompt_tokens {
        return prompt_replay;
    }
    let block = block.max(1);
    exact.saturating_sub(1) / block * block
}

/// Splash `plannedCheckpoints`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn planned_checkpoints(resume: u32, replay: u32, interval: u32, chunk: u32) -> Vec<u32> {
    planned_checkpoints_inner(resume, replay, interval, chunk)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn planned_checkpoints(resume: u32, replay: u32, interval: u32, chunk: u32) -> Vec<u32> {
    planned_checkpoints_inner(resume, replay, interval, chunk)
}

fn planned_checkpoints_inner(resume: u32, replay: u32, interval: u32, chunk: u32) -> Vec<u32> {
    let mut checkpoints = Vec::new();
    if interval == 0 {
        return checkpoints;
    }
    let interval = u64::from(interval);
    let chunk = u64::from(chunk);
    let mut boundary = (u64::from(resume) + chunk).div_ceil(interval) * interval;
    while boundary + chunk <= u64::from(replay) {
        checkpoints.push(boundary as u32);
        boundary += interval;
    }
    checkpoints
}

/// Splash `Engine::addStateBoundary`; false when `tokens` adds nothing.
fn add_state_boundary(
    plan: &mut Vec<StateBoundary>,
    after: u32,
    tokens: u32,
    disposable: bool,
    complete_after: bool,
    replay_state: u32,
    window: u32,
) -> bool {
    if tokens <= after || tokens > replay_state {
        return false;
    }
    let found = plan.partition_point(|point| point.tokens < tokens);
    if let Some(point) = plan.get_mut(found)
        && point.tokens == tokens
    {
        point.disposable = point.disposable && disposable;
        return false;
    }
    if !complete_after && found == 0 && tokens - after < window {
        return false;
    }
    plan.insert(found, StateBoundary { tokens, disposable });
    true
}

/// Splash `Engine::configureDraftStatePlan`, shared-prefill points aside.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn configure_draft_state_plan(inputs: &PlanInputs) -> StatePlan {
    configure_draft_state_plan_with_head(inputs, 0)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn configure_draft_state_plan(inputs: &PlanInputs) -> StatePlan {
    configure_draft_state_plan_with_head(inputs, 0)
}

/// Splash `Engine::configureDraftStatePlan` with an optional block-aligned
/// prompt `head_boundary` (`0` for none).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn configure_draft_state_plan_with_head(
    inputs: &PlanInputs,
    head_boundary: u32,
) -> StatePlan {
    configure_draft_state_plan_with_heads(inputs, &[], head_boundary)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn configure_draft_state_plan_with_head(inputs: &PlanInputs, head_boundary: u32) -> StatePlan {
    configure_draft_state_plan_with_heads(inputs, &[], head_boundary)
}

/// Splash `Engine::configureDraftStatePlan` with zero or more explicit
/// block-aligned structural head boundaries (`explicit_heads`) and an optional
/// fallback `fallback_head` (`0` for none).
///
/// Unlike `fallback_head` (which enforces `>= resume + window`), every
/// explicit structural head `hb` in `(resume, replay_state]` is added as
/// non-disposable without dropping when `< resume + window`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn configure_draft_state_plan_with_heads(
    inputs: &PlanInputs,
    explicit_heads: &[u32],
    fallback_head: u32,
) -> StatePlan {
    configure_draft_state_plan_with_heads_inner(inputs, explicit_heads, fallback_head)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn configure_draft_state_plan_with_heads(
    inputs: &PlanInputs,
    explicit_heads: &[u32],
    fallback_head: u32,
) -> StatePlan {
    configure_draft_state_plan_with_heads_inner(inputs, explicit_heads, fallback_head)
}

fn configure_draft_state_plan_with_heads_inner(
    inputs: &PlanInputs,
    explicit_heads: &[u32],
    fallback_head: u32,
) -> StatePlan {
    let PlanInputs {
        resume,
        junction,
        prompt_replay,
        replay_state,
        window,
        interval,
        chunk,
    } = *inputs;
    let mut boundaries = Vec::new();
    let mut add = |tokens: u32, disposable: bool| {
        add_state_boundary(
            &mut boundaries,
            resume,
            tokens,
            disposable,
            true,
            replay_state,
            window,
        )
    };
    for checkpoint in planned_checkpoints(resume, replay_state, interval, chunk) {
        add(checkpoint, true);
    }
    for &head_boundary in explicit_heads {
        if head_boundary > 0 {
            add(head_boundary, false);
        }
    }
    if fallback_head > 0 && u64::from(fallback_head) >= u64::from(resume) + u64::from(window) {
        add(fallback_head, false);
    }
    if u64::from(junction) >= u64::from(resume) + u64::from(window) {
        add(junction, false);
    }
    add(replay_state, replay_state != prompt_replay);
    add(prompt_replay, false);
    StatePlan {
        boundaries,
        prompt_replay,
    }
}

/// Splash `planDraftContext` over the replay `[begin, end)` and the sorted,
/// unique `boundaries` in `(begin, end]`; the active state at `end` is the
/// last point.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn plan_draft_context(
    begin: u32,
    end: u32,
    boundaries: &[u32],
    window: u32,
) -> Result<DraftContextPlan> {
    plan_draft_context_inner(begin, end, boundaries, window)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn plan_draft_context(
    begin: u32,
    end: u32,
    boundaries: &[u32],
    window: u32,
) -> Result<DraftContextPlan> {
    plan_draft_context_inner(begin, end, boundaries, window)
}

fn plan_draft_context_inner(
    begin: u32,
    end: u32,
    boundaries: &[u32],
    window: u32,
) -> Result<DraftContextPlan> {
    if end < begin {
        return Err(Error::from_reason("draft replay range is reversed"));
    }
    let mut previous: Option<u32> = None;
    for &boundary in boundaries {
        if boundary <= begin || boundary > end {
            return Err(Error::from_reason(
                "draft materialization boundary is outside replay range",
            ));
        }
        if previous.is_some_and(|previous| boundary <= previous) {
            return Err(Error::from_reason(
                "draft materialization boundaries are not sorted and unique",
            ));
        }
        previous = Some(boundary);
    }
    let mut plan = DraftContextPlan::default();
    let mut state = begin;
    let mut have_state = begin != 0;
    let mut add = |boundary: u32, plan: &mut DraftContextPlan| {
        let distance = boundary - state;
        if !(have_state && distance == 0) {
            let continue_state = have_state && distance < window;
            let capture_begin = if continue_state {
                state
            } else {
                boundary - boundary.min(window)
            };
            if boundary != capture_begin {
                match plan.spans.last_mut() {
                    Some(last) if continue_state && last.end == capture_begin => {
                        last.end = boundary;
                    }
                    _ => plan.spans.push(CaptureSpan {
                        begin: capture_begin,
                        end: boundary,
                        reset: !continue_state,
                    }),
                }
            }
        }
        state = boundary;
        have_state = true;
    };
    for &boundary in boundaries {
        if boundary < end {
            add(boundary, &mut plan);
        }
    }
    add(end, &mut plan);
    let first = boundaries
        .first()
        .copied()
        .filter(|&first| first < end)
        .unwrap_or(end);
    plan.restores_draft_state = begin != 0 && first - begin < window;
    Ok(plan)
}

/// The prefill's chunk ends from `resume` to `end` with chunks of at most
/// `chunk` rows, cut at every planned point: a checkpoint is passed when
/// the point after it lies in the same chunk and does not keep the checkpoint
/// (Splash `reserveCaptures` `passed`), since publishing that point would
/// retire it at once.
///
/// Only `plan.prompt_replay` keeps the prior rolling checkpoint; interior
/// non-disposable boundaries (junctions and explicit structural prefix heads)
/// retire it so rolling checkpoints are never orphaned in RAM.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn command_breaks(resume: u32, end: u32, chunk: u32, plan: &StatePlan) -> CommandBreaks {
    command_breaks_with_head(resume, end, chunk, plan, 0)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn command_breaks(resume: u32, end: u32, chunk: u32, plan: &StatePlan) -> CommandBreaks {
    command_breaks_with_head(resume, end, chunk, plan, 0)
}

/// [`command_breaks`] with an optional block-aligned prompt `head_boundary`
/// (`0` for none): a checkpoint before `head_boundary` in the same chunk is
/// kept because publishing the head keeps the checkpoint below it.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn command_breaks_with_head(
    resume: u32,
    end: u32,
    chunk: u32,
    plan: &StatePlan,
    head_boundary: u32,
) -> CommandBreaks {
    command_breaks_with_head_inner(resume, end, chunk, plan, head_boundary)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn command_breaks_with_head(
    resume: u32,
    end: u32,
    chunk: u32,
    plan: &StatePlan,
    head_boundary: u32,
) -> CommandBreaks {
    command_breaks_with_head_inner(resume, end, chunk, plan, head_boundary)
}

fn command_breaks_with_head_inner(
    resume: u32,
    end: u32,
    chunk: u32,
    plan: &StatePlan,
    head_boundary: u32,
) -> CommandBreaks {
    let points = &plan.boundaries;
    let chunk = chunk.max(1);
    let mut out = CommandBreaks::default();
    let mut index = points.partition_point(|point| point.tokens <= resume);
    let mut start = resume;
    while start < end {
        let limit = start.saturating_add(chunk).min(end);
        let Some(point) = points
            .get(index)
            .filter(|point| point.tokens <= limit && point.tokens < end)
        else {
            start = limit;
            continue;
        };
        let passed = point.disposable
            && points.get(index + 1).is_some_and(|next| {
                next.tokens <= limit && !plan.keeps_checkpoint(index + 1, head_boundary)
            });
        index += 1;
        if passed {
            out.passed.push(point.tokens);
            continue;
        }
        out.breaks.push(point.tokens);
        start = point.tokens;
    }
    out
}
