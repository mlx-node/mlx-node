//! Sampling penalties and the reasoning/budget tracker shared by the
//! decode loops.

use std::sync::Arc;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::engine::params::ChatParams;
use crate::sampling::{apply_frequency_penalty, apply_presence_penalty, apply_repetition_penalty};

/// Apply repetition + presence + frequency penalties to logits.
///
/// `repetition_penalty` covers the full `token_history`, whereas
/// `presence_penalty` and `frequency_penalty` follow OpenAI / vLLM / SGLang
/// semantics and apply ONLY to generated tokens
/// (`&token_history[prompt_len.min(token_history.len())..]`).
pub fn apply_all_penalties_with_prompt_len(
    mut logits: MxArray,
    token_history: &[u32],
    prompt_len: usize,
    params: &ChatParams,
) -> Result<MxArray> {
    if params.repetition_penalty != 1.0 && !token_history.is_empty() {
        logits = apply_repetition_penalty(
            &logits,
            token_history,
            params.repetition_penalty,
            Some(params.repetition_context_size),
        )?;
    }
    let generated = &token_history[prompt_len.min(token_history.len())..];
    if !generated.is_empty() {
        if params.presence_penalty != 0.0 {
            logits = apply_presence_penalty(
                &logits,
                generated,
                params.presence_penalty,
                Some(params.presence_context_size),
            )?;
        }
        if params.frequency_penalty != 0.0 {
            logits = apply_frequency_penalty(
                &logits,
                generated,
                params.frequency_penalty,
                Some(params.frequency_context_size),
            )?;
        }
    }
    Ok(logits)
}

/// Apply repetition + presence + frequency penalties to logits, treating all
/// tokens in `token_history` as generated (`prompt_len = 0`).
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
pub fn apply_all_penalties(
    logits: MxArray,
    token_history: &[u32],
    params: &ChatParams,
) -> Result<MxArray> {
    apply_all_penalties_with_prompt_len(logits, token_history, 0, params)
}

/// Mask `token_id` to `-INFINITY` along the vocabulary (last) axis of `logits`.
///
/// Works on any `ndim >= 1` tensor (`[V]`, `[R, V]`, `[B, R, V]`, etc.) in FP32,
/// BF16, or FP16, preserving the input dtype. Safely returns `logits` unchanged
/// when `logits` is empty or `token_id >= vocab`.
pub fn mask_suppressed_token(logits: &MxArray, token_id: u32) -> Result<MxArray> {
    let shape = logits.shape()?;
    let shape_slice = shape.as_ref();
    let ndim = shape_slice.len();
    if ndim == 0 || logits.size()? == 0 {
        return Ok(logits.clone());
    }
    let vocab = shape_slice[ndim - 1];
    if i64::from(token_id) >= vocab {
        return Ok(logits.clone());
    }
    let mut col_shape = shape_slice.to_vec();
    col_shape[ndim - 1] = 1;
    let ones_shape = vec![1i64; ndim];
    let indices = MxArray::from_uint32(&[token_id], &ones_shape)?.broadcast_to(&col_shape)?;
    let dtype = logits.dtype()?;
    let neg_inf_base = MxArray::from_float32(&[f32::NEG_INFINITY], &ones_shape)?;
    let neg_inf_typed = if dtype == crate::array::DType::Float32 {
        neg_inf_base
    } else {
        neg_inf_base.astype(dtype)?
    };
    let neg_inf = neg_inf_typed.broadcast_to(&col_shape)?;
    logits.put_along_axis(&indices, &neg_inf, (ndim - 1) as i32)
}

/// Mask the tracker's [`ReasoningTracker::suppressed_open_token`] to `-INFINITY`
/// when zero dynamic thinking tokens are allowed; zero-overhead no-op otherwise.
#[inline]
pub(crate) fn apply_suppressed_open_token(
    logits: MxArray,
    tracker: &ReasoningTracker,
) -> Result<MxArray> {
    match tracker.suppressed_open_token() {
        Some(open_id) => mask_suppressed_token(&logits, open_id),
        None => Ok(logits),
    }
}

/// GPU-resident presence-penalty bitset (`Uint32 [ceil(vocab / 32)]`, ~19–31 KiB).
///
/// Tracks generated token IDs directly on GPU so fused Metal AR sampling can
/// apply `presence_penalty` inline while scanning logits — eliminating per-token
/// CPU sort/dedup, H2D index uploads, and full-vocabulary logits copies.
///
/// Updates run on GPU via the 1-thread `PresenceBitmapMark` Metal primitive and
/// thread the returned `MxArray` forward through MLX's dependency graph:
/// - When no other live handle, unevaluated sibling node, or in-flight command
///   buffer retains the previous bitmap buffer (`is_donatable()`), the primitive
///   aliases it in-place (`copy_shared_buffer`, 0 bytes allocated/copied) on the
///   Metal FIFO stream.
/// - Otherwise it transparently performs a ~31 KiB GPU copy-on-write before
///   setting the bit, guaranteeing zero data races even under async pipelining
///   or un-evaluated lazy graphs.
pub struct PresenceBitmap {
    bitmap: MxArray,
    vocab_size: usize,
}

impl PresenceBitmap {
    /// Allocate an all-zero GPU presence bitmap for `vocab_size` tokens.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn new(vocab_size: usize) -> Result<Self> {
        Self::from_tokens(vocab_size, &[])
    }

    /// Allocate a GPU presence bitmap pre-populated with `tokens` (ignoring IDs
    /// outside `0..vocab_size`).
    pub fn from_tokens(vocab_size: usize, tokens: &[u32]) -> Result<Self> {
        let words = vocab_size.div_ceil(32);
        let mut host = vec![0u32; words];
        for &token_id in tokens {
            let idx = token_id as usize;
            if idx < vocab_size {
                host[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        let bitmap = MxArray::from_uint32(&host, &[words as i64])?;
        Ok(Self { bitmap, vocab_size })
    }

    /// Vocabulary size covered by this bitmap.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Underlying `Uint32 [ceil(vocab / 32)]` GPU array.
    #[inline]
    pub fn as_array(&self) -> &MxArray {
        &self.bitmap
    }

    /// Mark `token_id` as present on GPU via the 1-thread `PresenceBitmapMark`
    /// Metal primitive, threading the returned `MxArray` forward through MLX's
    /// dependency graph. Out-of-range IDs (`>= vocab_size`) are ignored.
    pub fn mark_token(&mut self, token_id: u32) -> Result<()> {
        if (token_id as usize) >= self.vocab_size {
            return Ok(());
        }
        let handle = unsafe { mlx_sys::mlx_presence_bitmap_mark(self.bitmap.handle.0, token_id) };
        if handle.is_null() {
            return Err(Error::new(
                Status::GenericFailure,
                "mlx_presence_bitmap_mark failed (Metal unavailable or invalid bitmap)",
            ));
        }
        self.bitmap = MxArray::from_handle(handle, "presence_bitmap_mark")?;
        Ok(())
    }
}

/// Fused zero-sort Metal AR sampling with GPU-resident [`PresenceBitmap`],
/// optional 1-element GPU `pending_token`, and optional `suppressed_token`.
///
/// Returns `Ok(None)` when unsupported so the caller falls back cleanly to
/// `apply_all_penalties_with_prompt_len` + `apply_suppressed_open_token` + `sample`.
pub fn try_sample_with_presence_bitmap(
    logits: &MxArray,
    bitmap: &PresenceBitmap,
    pending_token: Option<&MxArray>,
    presence_penalty: f64,
    suppressed_token: Option<u32>,
    config: Option<crate::sampling::SamplingConfig>,
) -> Result<Option<MxArray>> {
    crate::sampling::try_metal_sample_with_presence(
        logits,
        Some(bitmap.as_array()),
        pending_token,
        presence_penalty,
        suppressed_token,
        config,
    )
}

/// The longest cycle the guard looks for, in tokens.
const CYCLE_MAX_PERIOD: usize = 2048;
/// Copies of a cycle, in a row, that make a hit.
const CYCLE_MIN_REPEATS: u32 = 2;
/// The fewest tokens the repeated stretch must span.
const CYCLE_MIN_SPAN: u32 = 512;
/// Thinking tokens a hit still allows before the end is forced. A speculative
/// cycle commits up to 8 tokens (7 drafts and the bonus) after it read the
/// cut; the grace is wider, so a hit inside a cycle never puts the cut among
/// the tokens that cycle already chose.
pub const CYCLE_CUT_GRACE: i32 = 64;

/// Exact cycles in the thinking tokens: the last [`CYCLE_MAX_PERIOD`] tokens
/// and, for each period `p`, how many tokens in a row equal the token `p`
/// places back.
#[derive(Clone)]
struct CycleDetector {
    history: Box<[u32]>,
    runs: Box<[u32]>,
    seen: usize,
}

impl CycleDetector {
    fn new() -> Self {
        Self {
            history: vec![0; CYCLE_MAX_PERIOD].into_boxed_slice(),
            runs: vec![0; CYCLE_MAX_PERIOD + 1].into_boxed_slice(),
            seen: 0,
        }
    }

    /// Feed one thinking token; the smallest period whose cycle is now there
    /// [`CYCLE_MIN_REPEATS`] times over at least [`CYCLE_MIN_SPAN`] tokens.
    fn push(&mut self, token: u32) -> Option<u32> {
        let n = self.seen;
        let mut hit = None;
        for p in 1..=n.min(CYCLE_MAX_PERIOD) {
            let run = if self.history[(n - p) % CYCLE_MAX_PERIOD] == token {
                self.runs[p] + 1
            } else {
                0
            };
            self.runs[p] = run;
            let period = p as u32;
            if hit.is_none()
                && run >= (CYCLE_MIN_REPEATS - 1) * period
                && run + period >= CYCLE_MIN_SPAN
            {
                hit = Some(period);
            }
        }
        self.history[n % CYCLE_MAX_PERIOD] = token;
        self.seen += 1;
        hit
    }
}

/// How a turn's thinking ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningClose {
    /// The model wrote the close itself.
    Model,
    /// The budget ran out and the end was forced.
    Budget,
    /// The cycle guard lowered the budget, and the end was forced.
    Cycle,
    /// The turn ended in thinking.
    Open,
}

impl ReasoningClose {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Budget => "budget",
            Self::Cycle => "cycle",
            Self::Open => "open",
        }
    }
}

/// What a turn's thinking did, read from the tracker when the turn ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReasoningOutcome {
    /// Tokens generated during reasoning before the close, the end tokens a
    /// cut forces included (Splash `count_reasoning_tokens`).
    pub tokens: u32,
    /// `None` when the turn did not start in thinking or has no close token.
    pub close: Option<ReasoningClose>,
    /// Thinking tokens when a cut began.
    pub cut_at: Option<u32>,
    /// Period in tokens of the cycle the guard saw.
    pub cycle_period: Option<u32>,
    /// Close tokens observed after thinking ended.
    pub stray_closes: u32,
}

impl ReasoningOutcome {
    /// An outcome with a count only.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn counted(tokens: u32) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }

    /// `ChatResult::reasoning_close`.
    pub fn close_name(&self) -> Option<String> {
        self.close.map(|close| close.as_str().to_string())
    }

    /// `ChatResult::reasoning_stray_closes`: present with the close.
    pub fn reported_stray_closes(&self) -> Option<u32> {
        self.close.map(|_| self.stray_closes)
    }
}

/// Tracks reasoning vs content state during token-by-token generation.
///
/// The template opens `<think>` when thinking is on; the model thinks, then
/// emits the close token, then content. When a thinking budget runs out the
/// turn ends thinking with `end` (Splash `ThinkingBudget.end`: an end text when
/// the request set one, then the chat template's close, e.g. Qwen's
/// `"\n</think>"`), by an AR loop one token per step, by a speculative cycle
/// as its rows from the cut row on ([`ThinkingCut`]), so the next request's
/// re-render of the reply matches the tokens decoded.
///
/// With the cycle guard on, an exact repeat in the thinking tokens lowers the
/// budget to [`CYCLE_CUT_GRACE`] tokens past the hit; the cut then runs the
/// same way.
///
/// An end token is in flight from [`Self::take_forced_token`] until it is
/// observed, and the next one is handed out only after that (Splash
/// `commitSelected` advances the end on commit). A loop that picks the next
/// token before observing the current one and a loop that observes first both
/// emit the end once, in order. A speculative cycle takes nothing: it observes
/// the end tokens its cut rows selected.
#[derive(Clone)]
pub struct ReasoningTracker {
    pub in_thinking: bool,
    started_in_thinking: bool,
    thinking_token_count: i32,
    budget: Option<i32>,
    /// The tokens a budget ends thinking with, the close token last.
    end: Arc<[u32]>,
    /// Additional token ids that also END reasoning without being the
    /// budget's close. K2-Horizon opens one of three `<ifm|think*>`
    /// blocks per turn but the model may close with a different member
    /// of the family.
    extra_think_end_ids: Vec<u32>,
    /// Optional dynamic thinking-open token id (e.g. Inkling2 `<|content_thought|>`).
    /// When `Some`, the tracker starts outside thinking and enters thinking upon
    /// observing this token instead of assuming the prompt opened `<think>`.
    open_id: Option<u32>,
    /// Whether observing `open_id` transitions into thinking (`setup.enabled && open_id.is_some()`).
    allow_dynamic_open: bool,
    /// Preserved from `ThinkingSetup::cycle_guard` so dynamic open-token blocks can
    /// arm a fresh [`CycleDetector`] when thinking opens.
    cycle_guard_enabled: bool,
    /// The budget ran out and thinking has not closed yet.
    cut: bool,
    /// End tokens handed out, and end tokens observed, since the cut.
    taken: usize,
    observed: usize,
    cycles: Option<Box<CycleDetector>>,
    cycle_period: Option<u32>,
    cycle_lowered: bool,
    cut_at: Option<u32>,
    close: Option<ReasoningClose>,
    stray_closes: u32,
}

impl ReasoningTracker {
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn with_end(
        setup: &crate::engine::backend::ThinkingSetup,
        end: Arc<[u32]>,
        extra_think_end_ids: Vec<u32>,
    ) -> Self {
        Self::with_end_and_open(setup, end, extra_think_end_ids, None)
    }

    fn with_end_and_open(
        setup: &crate::engine::backend::ThinkingSetup,
        end: Arc<[u32]>,
        extra_think_end_ids: Vec<u32>,
        open_id: Option<u32>,
    ) -> Self {
        let allow_dynamic_open = setup.enabled && open_id.is_some();
        let starts_in_thinking = setup.enabled && open_id.is_none();
        // Budget 0 ends thinking before any thinking token (static prompt-opened thinking only;
        // dynamic open-token models cut immediately once `open_id` is observed).
        let cut = starts_in_thinking && setup.budget == Some(0) && !end.is_empty();
        let cycles = (setup.cycle_guard && starts_in_thinking && !end.is_empty() && !cut)
            .then(|| Box::new(CycleDetector::new()));
        Self {
            in_thinking: starts_in_thinking,
            started_in_thinking: starts_in_thinking,
            thinking_token_count: 0,
            budget: setup.budget,
            end,
            extra_think_end_ids,
            open_id,
            allow_dynamic_open,
            cycle_guard_enabled: setup.cycle_guard,
            cut,
            taken: 0,
            observed: 0,
            cycles,
            cycle_period: None,
            cycle_lowered: false,
            cut_at: cut.then_some(0),
            close: None,
            stray_closes: 0,
        }
    }

    /// A tracker over explicit end tokens, for tests.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn new(starts_in_thinking: bool, budget: Option<i32>, end: &[u32]) -> Self {
        Self::guarded(starts_in_thinking, budget, end, false)
    }

    /// [`Self::new`] with the cycle guard set, for tests.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn guarded(
        starts_in_thinking: bool,
        budget: Option<i32>,
        end: &[u32],
        cycle_guard: bool,
    ) -> Self {
        Self::with_end(
            &crate::engine::backend::ThinkingSetup {
                enabled: starts_in_thinking,
                budget,
                cycle_guard,
            },
            Arc::from(end),
            Vec::new(),
        )
    }

    /// The one production construction point: the turn's thinking state and
    /// its close of thinking (`ChatBackend::think_end_for_turn`, or
    /// `Qwen3Tokenizer::think_end` where a family core resolves no override).
    pub fn from_setup(
        setup: &crate::engine::backend::ThinkingSetup,
        close: &crate::engine::backend::ThinkEndResolution,
    ) -> Self {
        Self::with_end_and_open(
            setup,
            close.thinking_end.clone(),
            close.think_end_extra_ids.clone(),
            close.think_open_id,
        )
    }

    fn is_close(&self, token_id: u32) -> bool {
        self.end.last() == Some(&token_id) || self.extra_think_end_ids.contains(&token_id)
    }

    /// Process a generated token. Returns whether this token is reasoning content.
    ///
    /// Call AFTER extracting the token ID from the GPU each decode step.
    pub fn observe_token(&mut self, token_id: u32) -> bool {
        if !self.in_thinking {
            if self.allow_dynamic_open && self.open_id == Some(token_id) {
                self.in_thinking = true;
                self.started_in_thinking = true;
                self.close = None;
                self.taken = 0;
                self.observed = 0;
                if self
                    .budget
                    .is_some_and(|budget| self.thinking_token_count >= budget)
                    && !self.end.is_empty()
                {
                    self.cut = true;
                    self.cut_at.get_or_insert(self.thinking_token_count as u32);
                    self.cycles = None;
                } else if self.cycle_guard_enabled && !self.end.is_empty() {
                    self.cycles = Some(Box::new(CycleDetector::new()));
                }
                return true;
            }
            if self.open_id.is_none()
                && self.started_in_thinking
                && !self.end.is_empty()
                && self.is_close(token_id)
            {
                self.stray_closes += 1;
            }
            return false;
        }

        if self.is_close(token_id) {
            self.close = Some(match (self.cut, self.cycle_lowered) {
                (false, _) => ReasoningClose::Model,
                (true, false) => ReasoningClose::Budget,
                (true, true) => ReasoningClose::Cycle,
            });
            self.in_thinking = false;
            self.cut = false;
            self.taken = 0;
            self.observed = 0;
            self.cycles = None;
            return true; // the close itself is part of reasoning
        }

        self.thinking_token_count += 1;
        if self.cut {
            if self.end.get(self.observed) == Some(&token_id) {
                self.observed += 1;
                self.taken = self.taken.max(self.observed);
            } else if self.open_id.is_some() && self.taken == 0 && self.observed == 0 {
                // Dynamic open-token speculative waves can open thinking and cross a small
                // budget within one already-verified wave before the next wave reads
                // `thinking_cut()`. Stay armed at `observed == 0` so the next step forces `end`.
            } else {
                debug_assert!(false, "thinking went past its budget");
            }
        } else if !self.end.is_empty() {
            if let Some(cycles) = self.cycles.as_mut()
                && let Some(period) = cycles.push(token_id)
            {
                self.cycles = None;
                self.cycle_period = Some(period);
                let limit = self.thinking_token_count + CYCLE_CUT_GRACE;
                if self.budget.is_none_or(|budget| limit < budget) {
                    self.budget = Some(limit);
                    self.cycle_lowered = true;
                }
            }
            if let Some(budget) = self.budget
                && self.thinking_token_count >= budget
            {
                self.cut = true;
                self.cut_at.get_or_insert(self.thinking_token_count as u32);
                self.cycles = None;
            }
        }
        true
    }

    /// Dynamic thinking-open token id that must be masked to `-INFINITY` in
    /// target logits when zero thinking tokens are allowed for this turn
    /// (`allow_dynamic_open && budget == Some(0)`).
    #[inline]
    pub fn suppressed_open_token(&self) -> Option<u32> {
        if self.allow_dynamic_open && self.budget == Some(0) {
            self.open_id
        } else {
            None
        }
    }

    /// Thinking is being ended: the budget ran out and the close has not been
    /// observed. No token may be drafted or sampled until it closes.
    pub fn ending(&self) -> bool {
        self.in_thinking && self.cut
    }

    /// Whether [`Self::ending`] would be true right after observing `token_id`,
    /// without mutating or cloning `self`.
    pub(crate) fn ending_after(&self, token_id: u32) -> bool {
        if !self.in_thinking {
            return self.allow_dynamic_open
                && self.open_id == Some(token_id)
                && self
                    .budget
                    .is_some_and(|budget| self.thinking_token_count >= budget)
                && !self.end.is_empty();
        }
        if self.is_close(token_id) {
            return false;
        }
        if self.cut {
            return true;
        }
        !self.end.is_empty()
            && self
                .budget
                .is_some_and(|budget| self.thinking_token_count + 1 >= budget)
    }

    /// The end token the next step must emit, without taking it. `None` while
    /// a taken end token is still in flight.
    pub fn peek_forced_token(&self) -> Option<u32> {
        if self.ending() && self.taken == self.observed {
            self.end.get(self.taken).copied()
        } else {
            None
        }
    }

    /// Take the end token the next step must emit; it is in flight until
    /// [`Self::observe_token`] sees it.
    pub fn take_forced_token(&mut self) -> Option<u32> {
        let token = self.peek_forced_token()?;
        self.taken += 1;
        Some(token)
    }

    /// Replace a not-yet-committed sample at the reasoning boundary. Finish its
    /// dependency graph before discarding it so lazy cache writes are retained.
    pub(crate) fn enforce_next_token(&mut self, token: &mut MxArray) -> Result<()> {
        if let Some(forced) = self.take_forced_token() {
            token.eval();
            *token = MxArray::from_int32(&[forced as i32], &[1])?;
        }
        Ok(())
    }

    /// Largest unforced output prefix whose tokens can be emitted before the
    /// budget requires a forced end token.
    pub fn unforced_token_budget(&self) -> Option<usize> {
        if !self.in_thinking || self.end.is_empty() {
            return None;
        }
        if self.cut {
            return Some(0);
        }
        self.budget
            .map(|budget| budget.saturating_sub(self.thinking_token_count).max(0) as usize)
    }

    /// The cut a speculative cycle starting now must apply: `None` with no
    /// budget, no close, outside thinking, or once every end token is out.
    /// Read when a cycle starts; a guard hit inside the cycle lowers the
    /// budget at least [`CYCLE_CUT_GRACE`] tokens past the cycle's last row.
    pub fn thinking_cut(&self) -> Option<ThinkingCut> {
        let row = self.unforced_token_budget()?;
        let from = self.taken.max(self.observed);
        (from < self.end.len()).then(|| ThinkingCut {
            row,
            end: Arc::clone(&self.end),
            from,
            extra: self.extra_think_end_ids.clone(),
        })
    }

    /// Provisional thinking-budget cap for one already-accepted speculative wave.
    ///
    /// [`Self::thinking_cut`] is computed before proposal/verify and only covers
    /// turns that already entered thinking before the wave began. For dynamic
    /// open-token families (`self.allow_dynamic_open`), a wave that starts
    /// outside thinking (or closes and re-opens thinking mid-wave) can accept
    /// the open marker AND thought tokens past `self.budget` (including any
    /// budget lowered by the cycle guard) in a single wave.
    ///
    /// Simulates [`Self::observe_token`] across `tokens` without mutating
    /// `self` or allocating, returning the prefix length
    /// `1 <= len <= tokens.len()` before the first token that would violate the
    /// live budget or skip remaining forced `self.end` tokens.
    pub fn speculative_wave_limit(&self, tokens: &[u32]) -> usize {
        if !self.allow_dynamic_open || self.end.is_empty() {
            return tokens.len();
        }
        let mut in_thinking = self.in_thinking;
        let mut thinking_token_count = self.thinking_token_count;
        let mut cut = self.cut;
        let mut observed = self.observed;
        let budget = self.budget;

        for (idx, &token_id) in tokens.iter().enumerate() {
            if in_thinking
                && cut
                && let Some(&forced) = self.end.get(observed)
                && token_id != forced
            {
                return idx.max(1);
            }
            if !in_thinking {
                if self.open_id == Some(token_id) {
                    in_thinking = true;
                    observed = 0;
                    if budget == Some(0) || budget.is_some_and(|b| thinking_token_count >= b) {
                        cut = true;
                    }
                }
                continue;
            }
            if self.is_close(token_id) {
                in_thinking = false;
                cut = false;
                observed = 0;
                continue;
            }
            thinking_token_count += 1;
            if cut {
                if self.end.get(observed) == Some(&token_id) {
                    observed += 1;
                } else {
                    return idx.max(1);
                }
            } else if budget.is_some_and(|b| thinking_token_count >= b) {
                cut = true;
            }
        }
        tokens.len()
    }

    /// The turn's thinking as it stands.
    pub fn outcome(&self) -> ReasoningOutcome {
        let close = if !self.started_in_thinking || self.end.is_empty() {
            None
        } else if self.in_thinking {
            Some(ReasoningClose::Open)
        } else {
            self.close
        };
        ReasoningOutcome {
            tokens: self.thinking_token_count.max(0) as u32,
            close,
            cut_at: close.and(self.cut_at),
            cycle_period: close.and(self.cycle_period),
            stray_closes: self.stray_closes,
        }
    }
}

/// Where a thinking budget cuts one speculative cycle (Splash
/// `ThinkingCutoff`). The cycle keeps its depth: rows before `row` are the
/// model's, rows from `row` on select the end tokens not yet emitted, one
/// each, and rows after the close are the model's again. At `row == 0` the end
/// tokens also take the place of the cycle's first proposals, so one cycle
/// commits up to `drafts + 1` of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThinkingCut {
    /// Thinking tokens left before the end.
    pub row: usize,
    end: Arc<[u32]>,
    /// `end[from..]`: the end tokens not yet emitted, the close last.
    pub from: usize,
    extra: Vec<u32>,
}

impl ThinkingCut {
    pub fn left(&self) -> usize {
        self.end.len() - self.from
    }

    fn is_close(&self, token: i32) -> bool {
        u32::try_from(token)
            .is_ok_and(|token| self.end.last() == Some(&token) || self.extra.contains(&token))
    }

    /// The cut row is one of a cycle's `drafts + 1` rows.
    pub fn touches(&self, drafts: usize) -> bool {
        self.row <= drafts
    }

    /// Proposals the end tokens replace (Splash `replacedProposals`); they
    /// are not counted as drafted.
    pub fn replaced(&self, drafts: usize) -> usize {
        if self.row != 0 {
            0
        } else {
            self.left().min(drafts)
        }
    }

    /// The end tokens that take the place of a cycle's first proposals.
    pub fn proposals(&self, drafts: usize) -> &[u32] {
        &self.end[self.from..self.from + self.replaced(drafts)]
    }

    /// The token each verify row must select, for a cycle that verifies
    /// `drafts`; row `drafts.len()` is the bonus row. No row is decided when
    /// a draft before the cut row closes thinking: that row, if accepted,
    /// ends the thought by the model.
    pub fn targets(&self, drafts: &[i32]) -> CutTargets {
        let before = &drafts[..self.row.min(drafts.len())];
        let closed = before.iter().any(|&d| self.is_close(d));
        CutTargets {
            first: self.row,
            tokens: if closed {
                Vec::new()
            } else {
                self.end[self.from..].to_vec()
            },
        }
    }
}

/// The rows of one cycle that a [`ThinkingCut`] decides.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CutTargets {
    first: usize,
    tokens: Vec<u32>,
}

impl CutTargets {
    /// The end token row `row` selects; `None` for a row that is the model's.
    pub fn at(&self, row: usize) -> Option<u32> {
        row.checked_sub(self.first)
            .and_then(|index| self.tokens.get(index).copied())
    }
}
