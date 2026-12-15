//! Decode loop performance profiler.
//!
//! Provides structured timing for token generation decode loops.
//! Activated via `MLX_PROFILE_DECODE=1` environment variable, or
//! programmatically via the `profiling` module's `set_profiling_enabled()`.
//!
//! # Usage
//!
//! ```rust,ignore
//! use crate::decode_profiler::DecodeProfiler;
//!
//! let mut profiler = DecodeProfiler::new("chat_compiled", "qwen3_5");
//! profiler.set_prompt_tokens(42);
//! profiler.snapshot_memory_before();
//! profiler.begin_prefill();
//! // ... prefill ...
//! profiler.end_prefill();
//!
//! for step in 0..max_tokens {
//!     profiler.begin("eval_token");
//!     y.eval();
//!     profiler.end();
//!
//!     profiler.begin("extract");
//!     let token_id = y.item_at_int32(0)?;
//!     profiler.end();
//!
//!     profiler.mark_first_token();
//!
//!     profiler.begin("forward");
//!     let logits = forward_inner(...);
//!     profiler.end();
//!
//!     profiler.begin("sample");
//!     let next = sample(&logits, ...)?;
//!     profiler.end();
//!
//!     profiler.begin("async_eval");
//!     MxArray::async_eval_arrays(&[&next]);
//!     profiler.end();
//!
//!     profiler.step();
//! }
//!
//! profiler.snapshot_memory_after();
//! profiler.report();
//! ```

use std::time::Instant;

use crate::profiling;
use crate::profiling::{GenerationProfile, ItlStall, ItlStats, MemorySnapshot, PhaseProfile};

/// Inter-token latency stall threshold in microseconds (strictly > 500 ms).
const STALL_THRESHOLD_US: u32 = 500_000;

/// `std::chrono::steady_clock` seconds, the clock of the
/// `MLX_METAL_COMMAND_TRACE` command stamps, so host spans and GPU command
/// intervals land on one timeline.
fn steady_now_s() -> f64 {
    unsafe { mlx_sys::mlx_steady_clock_now_s() }
}

/// Controls whether decode profiling is active via env var.
/// Cached on first access for fast repeated checks.
fn is_env_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLX_PROFILE_DECODE").is_ok())
}

/// Lightweight decode loop profiler.
///
/// When enabled (env var or programmatic API), records per-phase wall-clock
/// times, prefill timing, TTFT, and memory snapshots. When disabled, all
/// methods are no-ops with ~1ns overhead (branch predictor eliminates).
pub struct DecodeProfiler {
    enabled: bool,
    request_enabled: bool,
    itl_enabled: bool,
    env_enabled: bool,
    record_spans: bool,
    inference_logging_enabled: bool,
    label: &'static str,
    model_type: &'static str,
    phases: Vec<(&'static str, PhaseStats)>,
    /// Stack of in-flight phases. Each frame stores its own `(phase_idx, start,
    /// steady-clock start)`, so nested begin/end pairs compose correctly
    /// (e.g. outer `mtp_cycle` can wrap inner `draft`, `verify`, etc.
    /// without losing the cycle total) without hashing on `end()`.
    phase_stack: Vec<(usize, Instant, f64)>,
    /// Every closed phase as a timestamped span, for the per-cycle timeline
    /// dump (`[dspark-span]`). Populated only when `record_spans` is true.
    spans: Vec<Span>,
    /// One entry per `record_mtp_cycle` while `record_spans` is true.
    cycle_marks: Vec<CycleMark>,
    /// Current cycle index for spans; `begin_cycle` advances it (1-based,
    /// `0` = before the first cycle).
    cycle_index: u32,
    loop_start: Option<Instant>,
    /// Number of emitted generated output tokens, including the first token.
    /// Decode throughput derives its numerator as `num_tokens - 1` because the
    /// first token belongs to TTFT.
    num_tokens: u64,
    prompt_tokens: u32,
    first_prefill_start: Option<Instant>,
    prefill_start: Option<Instant>,
    prefill_ms: f64,
    first_token_time: Option<Instant>,
    first_token_marked: bool,
    /// Timestamp of the previous committed token (or first-token TTFT mark).
    /// Only updated when `itl_enabled == true`.
    last_token_at: Option<Instant>,
    /// Wall-clock origin for `ItlStall.offset_ms`, anchored to the same instant
    /// `TurnProgress::first_token()` is stamped (falling back to the first
    /// committed token when `note_progress_first_token()` was not called).
    /// Only populated when `itl_enabled == true`.
    stall_origin: Option<Instant>,
    /// Per-token inter-token latency deltas in microseconds.
    /// Remains empty (`Vec::new()`, 0 heap allocation) when `itl_enabled == false`.
    itl_us: Vec<u32>,
    /// Stalls strictly exceeding [`STALL_THRESHOLD_US`] recorded during `step()`
    /// as `(token_index, dt_us, offset_ms)`. Remains empty (`Vec::new()`, 0 heap
    /// allocation) on stall-free turns.
    stall_records: Vec<(u32, u32, f64)>,
    #[cfg(any(test, feature = "test-hooks"))]
    report_count: std::cell::Cell<u64>,
    memory_before: Option<MemorySnapshot>,
    memory_after: Option<MemorySnapshot>,
    /// MTP speculative-decode acceptance counters. Updated by
    /// `record_mtp_cycle` once per draft+verify cycle. `mtp_cycles == 0`
    /// means no MTP cycle ran (a plain autoregressive decode).
    mtp_cycles: u64,
    /// Sum of accepted draft tokens (K) across all cycles.
    mtp_accepted_drafts_total: u64,
    /// Sum of attempted draft depth (D) across all cycles.
    mtp_depth_total: u64,
    /// Per draft-position: how many cycles attempted that position.
    mtp_attempt_by_position: Vec<u64>,
    /// Per draft-position: how many cycles accepted that position.
    mtp_accept_by_position: Vec<u64>,
}

struct PhaseStats {
    total_us: u64,
    count: u64,
}

/// One closed phase on the steady clock (seconds), tagged with the cycle
/// it ran in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub phase: &'static str,
    pub cycle: u32,
    pub start_s: f64,
    pub end_s: f64,
}

/// Per-cycle acceptance marker: `keep = accepted drafts + 1` committed
/// tokens out of `depth` drafted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CycleMark {
    pub cycle: u32,
    pub depth: u32,
    pub keep: u32,
}

impl DecodeProfiler {
    /// Create a new profiler. `label` identifies the decode loop variant
    /// (e.g. "chat_compiled", "chat_rust", "generate_compiled").
    /// `model_type` identifies the model (e.g. "qwen3_5", "qwen3_5_moe", "qwen3").
    pub fn new(label: &'static str, model_type: &'static str) -> Self {
        Self::new_for_request(label, model_type, false)
    }

    /// Create a profiler with independent controls for per-turn phase timing
    /// (`profile_phases`, behind `perfMetrics: true`) and cheap per-token ITL
    /// tracking (`itl_enabled`, active whenever `reportPerformance || perfMetrics`).
    ///
    /// When `profile_phases == false` (and no global profiling flag is active),
    /// `is_enabled()` stays `false` so `begin()`/`end()`/phase timing incur zero
    /// overhead while `step()` still records per-token ITL intervals when
    /// `itl_enabled == true`.
    /// When both are `false`, ITL tracking allocates zero heap memory and incurs
    /// zero runtime cost.
    pub fn new_for_turn(
        label: &'static str,
        model_type: &'static str,
        profile_phases: bool,
        itl_enabled: bool,
    ) -> Self {
        let env_enabled = is_env_enabled();
        let inference_logging_enabled =
            tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO);
        let global_active = env_enabled || inference_logging_enabled || profiling::is_active();
        let request_enabled = profile_phases;
        let enabled = request_enabled || global_active;
        let itl_enabled = itl_enabled || profile_phases;
        if global_active {
            tracing::info!(target: "mlx_core::decode", label, "decode profiling enabled");
        }
        Self {
            enabled,
            request_enabled,
            itl_enabled,
            env_enabled,
            record_spans: env_enabled,
            inference_logging_enabled,
            label,
            model_type,
            phases: Vec::new(),
            phase_stack: Vec::new(),
            spans: Vec::new(),
            cycle_marks: Vec::new(),
            cycle_index: 0,
            loop_start: enabled.then(Instant::now),
            num_tokens: 0,
            prompt_tokens: 0,
            first_prefill_start: None,
            prefill_start: None,
            prefill_ms: 0.0,
            first_token_time: None,
            first_token_marked: false,
            last_token_at: None,
            stall_origin: None,
            itl_us: Vec::new(),
            stall_records: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            report_count: std::cell::Cell::new(0),
            memory_before: None,
            memory_after: None,
            mtp_cycles: 0,
            mtp_accepted_drafts_total: 0,
            mtp_depth_total: 0,
            mtp_attempt_by_position: Vec::new(),
            mtp_accept_by_position: Vec::new(),
        }
    }

    /// Create a profiler with optional per-request perf profiling (`perfMetrics: true`).
    ///
    /// Delegates to [`Self::new_for_turn`] with both `profile_phases` and
    /// `itl_enabled` set to `request_enabled`.
    pub fn new_for_request(
        label: &'static str,
        model_type: &'static str,
        request_enabled: bool,
    ) -> Self {
        Self::new_for_turn(label, model_type, request_enabled, request_enabled)
    }

    /// Whether timing instrumentation is enabled for this turn.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Update the label (e.g. after branching compiled vs rust).
    #[inline]
    pub fn set_label(&mut self, label: &'static str) {
        self.label = label;
    }

    /// Record the number of prompt tokens.
    #[inline]
    pub fn set_prompt_tokens(&mut self, n: u32) {
        if !self.enabled {
            return;
        }
        self.prompt_tokens = n;
    }

    /// Start timing a prefill slice.
    ///
    /// Multi-slice scheduled turns call `begin_prefill` / `end_prefill` once per
    /// chunk: `first_prefill_start` stays pinned to the first slice so `ttft_ms`
    /// measures full wall time from prefill entry to the first emitted token,
    /// while `prefill_ms` accumulates every slice before the first token.
    #[inline]
    pub fn begin_prefill(&mut self) {
        if !self.enabled || self.first_token_marked {
            return;
        }
        let now = Instant::now();
        self.first_prefill_start.get_or_insert(now);
        self.prefill_start = Some(now);
    }

    /// End timing the current prefill slice and accumulate its duration into
    /// `prefill_ms`.
    #[inline]
    pub fn end_prefill(&mut self) {
        if !self.enabled {
            return;
        }
        if self.first_token_marked {
            self.prefill_start = None;
            return;
        }
        let now = Instant::now();
        if let Some(start) = self.prefill_start.take() {
            self.prefill_ms += now.saturating_duration_since(start).as_secs_f64() * 1000.0;
        }
        // Reset loop_start to measure decode time from here
        self.loop_start = Some(now);
    }

    /// Take a memory snapshot before generation.
    #[inline]
    pub fn snapshot_memory_before(&mut self) {
        if !(self.enabled && profiling::is_active()) {
            return;
        }
        self.memory_before = Some(profiling::snapshot_memory());
    }

    /// Take a memory snapshot after generation.
    #[inline]
    pub fn snapshot_memory_after(&mut self) {
        if !(self.enabled && profiling::is_active()) {
            return;
        }
        self.memory_after = Some(profiling::snapshot_memory());
    }

    /// Anchor `ItlStall.offset_ms` to the same instant `TurnProgress::first_token()`
    /// is stamped (idempotent).
    ///
    /// Keeps `firstTokenTs + stall.offsetMs` aligned with wall-clock time even
    /// when an intervening decode forward separates prefill sampling from first
    /// token commit, without inflating committed inter-token latency (`itl_us`).
    #[inline]
    pub fn note_progress_first_token(&mut self) {
        if self.itl_enabled && self.stall_origin.is_none() {
            self.stall_origin = Some(Instant::now());
        }
    }

    /// Mark that the first token has been extracted (for TTFT).
    /// Only records the first call; subsequent calls are no-ops.
    #[inline]
    pub fn mark_first_token(&mut self) {
        if (!self.enabled && !self.itl_enabled) || self.first_token_marked {
            return;
        }
        let now = Instant::now();
        self.first_token_marked = true;
        if self.enabled {
            self.first_token_time = Some(now);
        }
        if self.itl_enabled {
            if self.stall_origin.is_none() {
                self.stall_origin = Some(now);
            }
            if self.num_tokens <= 1 {
                self.last_token_at = Some(now);
            }
        }
    }

    /// Start timing a named phase. Pairs with `end()`.
    ///
    /// Nestable: each `begin` pushes a new frame onto an internal stack so an
    /// outer phase (e.g. `mtp_cycle`) can wrap inner sub-phases. Each frame
    /// carries its own start `Instant`; `end()` pops the top frame.
    ///
    /// First-seen ordering is established here on `begin()` so that an outer
    /// phase (begun first, ended last) still appears before inner phases in
    /// `phases`.
    #[inline]
    pub fn begin(&mut self, phase: &'static str) {
        if !self.enabled {
            return;
        }
        let idx = self.register_phase(phase);
        let start_s = if self.record_spans {
            steady_now_s()
        } else {
            0.0
        };
        self.phase_stack.push((idx, Instant::now(), start_s));
    }

    /// `begin` for the phase that wraps one speculative cycle: every span
    /// closed until the next `begin_cycle` carries the new cycle index.
    #[inline]
    pub fn begin_cycle(&mut self, phase: &'static str) {
        if !self.enabled {
            return;
        }
        self.cycle_index += 1;
        self.begin(phase);
    }

    /// End the most-recently-begun phase and accumulate its time. No-op if
    /// the stack is empty (matches prior behavior on stray `end()`).
    #[inline]
    pub fn end(&mut self) {
        if !self.enabled {
            return;
        }
        if let Some((idx, start, start_s)) = self.phase_stack.pop() {
            let elapsed_us = start.elapsed().as_micros() as u64;
            let (phase, stats) = &mut self.phases[idx];
            stats.total_us += elapsed_us;
            stats.count += 1;
            if self.record_spans {
                self.spans.push(Span {
                    phase,
                    cycle: self.cycle_index,
                    start_s,
                    end_s: steady_now_s(),
                });
            }
        }
    }

    /// Record a precomputed duration under `name` without touching the
    /// begin/end stack. Useful for paths that already have an
    /// `Instant::elapsed()` (e.g. FFI calls that return their own timings).
    /// Same enabled/disabled gating and accumulation semantics as `end()`.
    #[inline]
    pub fn record_duration(&mut self, name: &'static str, dur: std::time::Duration) {
        if !self.enabled {
            return;
        }
        let idx = self.register_phase(name);
        let elapsed_us = dur.as_micros() as u64;
        let stats = &mut self.phases[idx].1;
        stats.total_us += elapsed_us;
        stats.count += 1;
    }

    /// Ensure a `PhaseStats` entry exists for `name` (in first-seen order)
    /// and return its index. Idempotent on repeated calls.
    #[inline]
    fn register_phase(&mut self, name: &'static str) -> usize {
        if let Some(idx) = self.phases.iter().position(|(k, _)| *k == name) {
            return idx;
        }
        let idx = self.phases.len();
        self.phases.push((
            name,
            PhaseStats {
                total_us: 0,
                count: 0,
            },
        ));
        idx
    }

    /// Record one emitted generated output token, including the first token.
    ///
    /// Call exactly once, immediately after that token is committed to the
    /// generated-token output. Do not call at cycle/forward boundaries: one
    /// MTP cycle may commit several tokens, while a chained cycle can skip a
    /// forward without emitting anything. [`Self::mark_first_token`] is timing
    /// only; `report()` derives the decode numerator as `num_tokens - 1`.
    #[inline]
    pub fn step(&mut self) {
        self.num_tokens += 1;
        if self.itl_enabled {
            let now = Instant::now();
            if self.stall_origin.is_none() {
                self.stall_origin = Some(now);
            }
            if self.num_tokens > 1
                && let Some(prev) = self.last_token_at
            {
                let dt_us = now
                    .saturating_duration_since(prev)
                    .as_micros()
                    .min(u128::from(u32::MAX)) as u32;
                self.itl_us.push(dt_us);
                if dt_us > STALL_THRESHOLD_US {
                    let token_index = self.itl_us.len().min(u32::MAX as usize) as u32;
                    let offset_ms = self.stall_origin.map_or(0.0, |origin| {
                        now.saturating_duration_since(origin).as_secs_f64() * 1000.0
                    });
                    self.stall_records.push((token_index, dt_us, offset_ms));
                }
            }
            self.last_token_at = Some(now);
        }
    }

    /// Record one MTP speculative draft+verify cycle: `depth` draft
    /// tokens were attempted and `accepted_drafts` (K) of them were
    /// accepted by verify. Acceptance is prefix-monotone — positions
    /// `0..K` accepted, positions `K..depth` attempted-but-rejected.
    ///
    /// Unlike the timing methods, this is **not** gated on `enabled`:
    /// it is pure CPU integer arithmetic (negligible cost) and the
    /// resulting acceptance summary must reach `PerformanceMetrics`
    /// whenever `reportPerformance` is set, independent of whether
    /// `MLX_PROFILE_DECODE` enabled the timing profiler.
    #[inline]
    pub fn record_mtp_cycle(&mut self, depth: usize, accepted_drafts: usize) {
        let k = accepted_drafts.min(depth);
        if self.record_spans {
            self.cycle_marks.push(CycleMark {
                cycle: self.cycle_index,
                depth: depth as u32,
                keep: k as u32 + 1,
            });
        }
        self.mtp_cycles += 1;
        self.mtp_accepted_drafts_total += k as u64;
        self.mtp_depth_total += depth as u64;
        if self.mtp_attempt_by_position.len() < depth {
            self.mtp_attempt_by_position.resize(depth, 0);
        }
        if self.mtp_accept_by_position.len() < depth {
            self.mtp_accept_by_position.resize(depth, 0);
        }
        for slot in self.mtp_attempt_by_position.iter_mut().take(depth) {
            *slot += 1;
        }
        for slot in self.mtp_accept_by_position.iter_mut().take(k) {
            *slot += 1;
        }
    }

    /// Closed spans so far, in close order.
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// Cycle markers so far, in call order.
    pub fn cycle_marks(&self) -> &[CycleMark] {
        &self.cycle_marks
    }

    /// Test-only: force the profiler on so `begin`/`end` record phases and spans.
    /// `begin` no-ops while `!enabled`, so a test that wants to observe
    /// which decode branch ran (via [`ran_phase`]) must call this first.
    /// Enabling only turns on timing instrumentation — it never changes
    /// decode control flow or which tokens are committed.
    ///
    /// [`ran_phase`]: Self::ran_phase
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn enable_for_test(&mut self) {
        self.enabled = true;
        self.record_spans = true;
        self.loop_start.get_or_insert_with(Instant::now);
    }

    /// Test-only: did a phase with this exact name run (i.e. was
    /// `begin(name)` reached while the profiler was enabled)? Used by
    /// accept-path coverage tests to assert which decode branch executed
    /// — e.g. `"mtp_accept_argmax"` is unique to the sparse-accept path.
    /// Requires [`enable_for_test`] to have been called on this profiler.
    ///
    /// [`enable_for_test`]: Self::enable_for_test
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn ran_phase(&self, name: &str) -> bool {
        self.phases.iter().any(|(k, _)| *k == name)
    }

    /// Test-only view of `(generated tokens, post-first decode tokens)`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn token_counts_for_test(&self) -> (u64, u64) {
        (self.num_tokens, self.num_tokens.saturating_sub(1))
    }

    /// Test-only count of completed `report()` calls. A report that returns
    /// early because profiling is disabled or no token was committed does not
    /// count.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn report_count_for_test(&self) -> u64 {
        self.report_count.get()
    }

    /// MTP acceptance summary: `(mean_accepted_per_cycle,
    /// per_position_rate, cycles)`. `None` when no MTP cycle ran.
    pub fn mtp_acceptance_summary(&self) -> Option<(f64, Vec<f64>, u32)> {
        if self.mtp_cycles == 0 {
            return None;
        }
        let mean = self.mtp_accepted_drafts_total as f64 / self.mtp_cycles as f64;
        let per_pos: Vec<f64> = self
            .mtp_accept_by_position
            .iter()
            .zip(self.mtp_attempt_by_position.iter())
            .map(|(&a, &t)| if t > 0 { a as f64 / t as f64 } else { 0.0 })
            .collect();
        Some((
            mean,
            per_pos,
            self.mtp_cycles.min(u64::from(u32::MAX)) as u32,
        ))
    }

    /// Mean *committed* tokens per MTP cycle INCLUDING the always-verified
    /// token: `mtp_accepted_drafts_total / mtp_cycles + 1.0`. `None` when
    /// no MTP cycle ran. This is the mlx-vlm-comparable headline accept
    /// rate — it equals mlx-vlm's `mean_accepted_tokens =
    /// (accepted_drafts + rounds) / rounds`
    /// (`mlx-vlm/mlx_vlm/speculative/common.py:247`), with `mtp_cycles`
    /// the 1:1 analog of mlx-vlm's `rounds`. The drafts-only value
    /// (`mtp_acceptance_summary().0`) stays available as the historical
    /// secondary metric.
    pub fn mtp_mean_accepted_tokens_total(&self) -> Option<f64> {
        if self.mtp_cycles == 0 {
            return None;
        }
        Some(self.mtp_accepted_drafts_total as f64 / self.mtp_cycles as f64 + 1.0)
    }

    /// Mean attempted draft depth per MTP cycle. `None` when no MTP
    /// cycle ran.
    pub fn mtp_mean_depth(&self) -> Option<f64> {
        if self.mtp_cycles == 0 {
            return None;
        }
        Some(self.mtp_depth_total as f64 / self.mtp_cycles as f64)
    }

    /// Raw accepted / attempted counts at draft slot 0 (the first draft),
    /// for the MTP acceptance gate's confidence-aware decision. `None`
    /// when no MTP cycle ran. The gate aggregates these across depth-1
    /// turns and only disables speculation when a 95% confidence bound on
    /// the first-draft acceptance rate is below the break-even threshold,
    /// so a single undersampled turn (or a 2-of-4 streak from a healthy
    /// head) cannot wrongly gate.
    pub fn mtp_first_draft_counts(&self) -> Option<(u64, u64)> {
        if self.mtp_cycles == 0 {
            return None;
        }
        let accepted = self.mtp_accept_by_position.first().copied().unwrap_or(0);
        let attempted = self.mtp_attempt_by_position.first().copied().unwrap_or(0);
        Some((accepted, attempted))
    }

    /// Build the public phase profile vector for `PerformanceMetrics`
    /// and `GenerationProfile`.
    fn phase_profiles(&self) -> Vec<PhaseProfile> {
        let n = (self.num_tokens as f64).max(1.0);
        self.phases
            .iter()
            .map(|(name, stats)| PhaseProfile {
                name: (*name).to_string(),
                total_ms: stats.total_us as f64 / 1000.0,
                avg_us_per_token: stats.total_us as f64 / n,
                count: stats.count as u32,
            })
            .collect()
    }

    /// Compute inter-token latency (ITL) summary statistics for this turn.
    ///
    /// Returns `None` when ITL tracking was disabled or fewer than
    /// 2 generated tokens were recorded (no inter-token intervals).
    /// `top_stalls` contains up to 8 intervals strictly exceeding 500 ms,
    /// sorted descending by `ms`, with 1-based `token_index` after the first
    /// emitted token (i.e. interval 1..2 has `token_index = 1`) and
    /// `offset_ms` recording milliseconds elapsed from `stall_origin`
    /// (`progress.first_token()`, or the first committed token if unset) to
    /// the stalled token's completion.
    pub fn itl_stats(&self) -> Option<ItlStats> {
        if !self.itl_enabled || self.itl_us.is_empty() {
            return None;
        }
        const MAX_TOP_STALLS: usize = 8;

        let n = self.itl_us.len();
        let sum_us: u64 = self.itl_us.iter().map(|&us| u64::from(us)).sum();
        let mean = (sum_us as f64) / (n as f64) / 1000.0;

        let mut sorted = self.itl_us.clone();
        sorted.sort_unstable();
        let quantile = |q: f64| -> f64 {
            let idx = ((q * (n as f64)).ceil() as usize)
                .saturating_sub(1)
                .min(n - 1);
            sorted[idx] as f64 / 1000.0
        };
        let p50 = quantile(0.50);
        let p95 = quantile(0.95);
        let p99 = quantile(0.99);
        let max = sorted[n - 1] as f64 / 1000.0;

        let mut stalls_over_500ms: u32 = 0;
        let mut stalls: Vec<ItlStall> = Vec::new();
        let mut cumulative_us: u64 = 0;
        let mut record_cursor = 0usize;
        for (idx, &us) in self.itl_us.iter().enumerate() {
            cumulative_us = cumulative_us.saturating_add(u64::from(us));
            if us > STALL_THRESHOLD_US {
                stalls_over_500ms = stalls_over_500ms.saturating_add(1);
                let token_index = (idx + 1).min(u32::MAX as usize) as u32;
                while record_cursor < self.stall_records.len()
                    && self.stall_records[record_cursor].0 < token_index
                {
                    record_cursor += 1;
                }
                let offset_ms = if record_cursor < self.stall_records.len()
                    && self.stall_records[record_cursor].0 == token_index
                {
                    let recorded = self.stall_records[record_cursor].2;
                    record_cursor += 1;
                    recorded
                } else {
                    (cumulative_us as f64) / 1000.0
                };
                stalls.push(ItlStall {
                    token_index,
                    ms: us as f64 / 1000.0,
                    offset_ms: Some(offset_ms),
                });
            }
        }
        stalls.sort_by(|a, b| {
            b.ms.total_cmp(&a.ms)
                .then_with(|| a.token_index.cmp(&b.token_index))
        });
        stalls.truncate(MAX_TOP_STALLS);

        Some(ItlStats {
            samples: n.min(u32::MAX as usize) as u32,
            mean,
            p50,
            p95,
            p99,
            max,
            stalls_over_500ms,
            top_stalls: (!stalls.is_empty()).then_some(stalls),
        })
    }

    /// Populate per-turn telemetry (`itl_ms` whenever ITL tracking is active;
    /// `profile_phases` only when per-request `perfMetrics: true` phase timing
    /// is active).
    ///
    /// Called independently of `ChatBackend::augment_performance` so families
    /// with no-op `augment_performance` overrides still populate both fields.
    pub fn fill_request_perf_metrics(&self, m: &mut crate::profiling::PerformanceMetrics) {
        if self.request_enabled && self.num_tokens > 0 {
            let phases = self.phase_profiles();
            if !phases.is_empty() {
                m.profile_phases = Some(phases);
            }
        }
        if self.itl_enabled
            && let Some(itl) = self.itl_stats()
        {
            m.itl_ms = Some(itl);
        }
    }

    /// Test-only: append a synthetic ITL delta (microseconds) for deterministic
    /// quantile and stall tests without wall-clock sleeps.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn push_itl_us_for_test(&mut self, us: u32) {
        if self.itl_enabled {
            self.itl_us.push(us);
        }
    }

    /// Test-only: current allocated capacity of the ITL buffer (0 when disabled).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn itl_capacity_for_test(&self) -> usize {
        self.itl_us.capacity()
    }

    /// Test-only: current allocated capacity of the stall-records buffer
    /// (0 when disabled or stall-free).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn stall_records_capacity_for_test(&self) -> usize {
        self.stall_records.capacity()
    }

    /// Copy the MTP acceptance summary into a `PerformanceMetrics`.
    /// No-op when no MTP cycle ran (leaves the fields `None`).
    pub fn fill_mtp_acceptance(&self, m: &mut crate::profiling::PerformanceMetrics) {
        if let Some((mean, per_pos, cycles)) = self.mtp_acceptance_summary() {
            m.mtp_mean_accepted_tokens = Some(mean);
            m.mtp_mean_accepted_tokens_total = self.mtp_mean_accepted_tokens_total();
            m.mtp_acceptance_by_position = Some(per_pos);
            m.mtp_cycles = Some(cycles);
            m.mtp_mean_depth = self.mtp_mean_depth();
        }
        if self.enabled && self.num_tokens > 0 {
            let phases = self.phase_profiles();
            if !phases.is_empty() {
                m.profile_phases = Some(phases);
            }
        }
    }

    /// Print a summary and/or push to the global profiling store.
    ///
    /// - If env var is set → print to stderr (backward compat)
    /// - If programmatic profiling is active → push `GenerationProfile` to store
    ///
    /// The headline decode rate uses this profiler's internal timing window:
    /// `first_token_time` (or `loop_start` when unmarked) through the instant
    /// `report()` begins. Callers may expose a separate end-to-end terminal
    /// metric whose window also includes post-loop cache save/finalization.
    pub fn report(&self) {
        let generated_tokens = self.num_tokens;
        if !self.enabled || generated_tokens == 0 {
            return;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        self.report_count.set(self.report_count.get() + 1);

        // Same convention as `compute_performance_metrics`: the first token is
        // charged to TTFT, and only subsequent emitted tokens contribute to
        // decode throughput.
        let n = self.num_tokens.saturating_sub(1) as f64;
        let report_time = Instant::now();
        let loop_start = self.loop_start.unwrap_or(report_time);
        let decode_start = self.first_token_time.unwrap_or(loop_start);
        let decode_ms = report_time
            .saturating_duration_since(decode_start)
            .as_secs_f64()
            * 1000.0;
        let tok_s = if decode_ms > 0.0 && n > 0.0 {
            n / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let ttft_ms = self
            .first_token_time
            .map(|t| {
                // TTFT measures wall time from the first prefill slice start
                // (or decode loop start when no prefill slice ran) to the first
                // emitted token, so multi-slice prefills include all slices and
                // any inter-slice scheduling/sync gaps.
                let origin = self.first_prefill_start.unwrap_or(loop_start);
                t.saturating_duration_since(origin).as_secs_f64() * 1000.0
            })
            .unwrap_or(0.0);
        let total_ms = if self.first_token_time.is_some() {
            ttft_ms + decode_ms
        } else {
            self.prefill_ms + decode_ms
        };

        // Stderr output (backward compat when env var set)
        if self.env_enabled {
            self.print_stderr_report(n, decode_ms, tok_s);
            if self.cycle_index > 0 {
                self.print_span_dump();
            }
        }

        // Structured inference diagnostics retain the profiler's aggregate
        // timings without writing to stderr (which would corrupt the TUI) or
        // adding per-token I/O.
        if self.inference_logging_enabled {
            let (mtp_drafts, mtp_total, mtp_cycles, mtp_depth) = self
                .mtp_acceptance_summary()
                .map(|(drafts, _, cycles)| {
                    (
                        drafts,
                        self.mtp_mean_accepted_tokens_total()
                            .unwrap_or(drafts + 1.0),
                        cycles,
                        self.mtp_mean_depth().unwrap_or(0.0),
                    )
                })
                .unwrap_or((0.0, 0.0, 0, 0.0));
            tracing::info!(
                target: "mlx_core::inference",
                event = "decode_profile_summary",
                label = self.label,
                model = self.model_type,
                prompt_tokens = self.prompt_tokens,
                generated_tokens,
                prefill_ms = self.prefill_ms,
                decode_ms,
                ttft_ms,
                decode_tok_s = tok_s,
                mtp_cycles,
                mtp_mean_drafts = mtp_drafts,
                mtp_mean_total = mtp_total,
                mtp_mean_depth = mtp_depth,
                "decode profile completed"
            );
            for phase in self.phase_profiles() {
                tracing::info!(
                    target: "mlx_core::inference",
                    event = "decode_profile_phase",
                    label = self.label,
                    phase = phase.name,
                    total_ms = phase.total_ms,
                    avg_us = phase.avg_us_per_token,
                    calls = phase.count,
                    "decode profile phase completed"
                );
            }
        }

        // Push to global store (when programmatic profiling is active)
        if profiling::is_active() {
            let phases = self.phase_profiles();
            let (mtp_mean_accepted_tokens, mtp_acceptance_by_position, mtp_cycles) = self
                .mtp_acceptance_summary()
                .map(|(mean, per_pos, cycles)| (Some(mean), Some(per_pos), Some(cycles)))
                .unwrap_or((None, None, None));

            profiling::push_generation(GenerationProfile {
                label: self.label.to_string(),
                model_type: self.model_type.to_string(),
                num_tokens: generated_tokens.min(u64::from(u32::MAX)) as u32,
                prompt_tokens: self.prompt_tokens,
                prefill_ms: self.prefill_ms,
                decode_ms,
                total_ms,
                tokens_per_second: tok_s,
                time_to_first_token_ms: ttft_ms,
                phases,
                mtp_mean_accepted_tokens,
                mtp_mean_accepted_tokens_total: self.mtp_mean_accepted_tokens_total(),
                mtp_acceptance_by_position,
                mtp_cycles,
                mtp_mean_depth: self.mtp_mean_depth(),
                memory_before: self.memory_before.clone(),
                memory_after: self.memory_after.clone(),
            });
        }
    }

    fn format_stderr_report(&self, n: f64, wall_ms: f64, wall_tok_s: f64) -> String {
        let mut lines = Vec::new();

        if self.prefill_ms > 0.0 {
            lines.push(format!(
                "\n[PROFILE] {} ({} prompt tokens, prefill {:.1}ms):",
                self.label, self.prompt_tokens, self.prefill_ms
            ));
        }

        lines.push(format!(
            "\n[PROFILE] {} decode loop ({} tokens, {:.0}ms wall, {:.1} tok/s):",
            self.label, self.num_tokens, wall_ms, wall_tok_s
        ));

        let mut cpu_total_us: u64 = 0;
        for (phase, stats) in &self.phases {
            cpu_total_us += stats.total_us;
            let ms = stats.total_us as f64 / 1000.0;
            let us_per_tok = if n > 0.0 {
                stats.total_us as f64 / n
            } else {
                0.0
            };
            lines.push(format!(
                "  {:<20} {:>8.1}ms ({:>7.1}us/tok, {} calls)",
                phase, ms, us_per_tok, stats.count
            ));
        }

        let cpu_ms = cpu_total_us as f64 / 1000.0;
        let cpu_us_per_tok = if n > 0.0 {
            cpu_total_us as f64 / n
        } else {
            0.0
        };
        let cpu_tok_s = if n > 0.0 && cpu_total_us > 0 {
            n / (cpu_total_us as f64 / 1_000_000.0)
        } else {
            0.0
        };
        lines.push(format!(
            "  {:<20} {:>8.1}ms ({:>7.1}us/tok = {:.1} tok/s)",
            "TOTAL (measured)", cpu_ms, cpu_us_per_tok, cpu_tok_s
        ));

        if let Some((mean, per_pos, cycles)) = self.mtp_acceptance_summary() {
            let mean_depth = self.mtp_depth_total as f64 / self.mtp_cycles as f64;
            let mean_total = self.mtp_mean_accepted_tokens_total().unwrap_or(mean + 1.0);
            let per_pos_str: Vec<String> = per_pos.iter().map(|p| format!("{:.3}", p)).collect();
            // Headline: mlx-vlm-comparable mean accepted tokens/cycle
            // (incl. the always-verified token) — matches mlx-vlm's
            // `(accepted_drafts + rounds)/rounds` (common.py:247).
            lines.push(format!(
                "  [PROFILE] MTP accept: cycles={} mean accepted tokens/cycle={:.2} \
                 (incl. verified, mlx-vlm-comparable) mean_drafts/cycle={:.2} \
                 mean_depth={:.2} per_position=[{}]",
                cycles,
                mean_total,
                mean,
                mean_depth,
                per_pos_str.join(", "),
            ));
        }

        lines.join("\n")
    }

    /// JSON lines for the per-cycle timeline: a `turn` header, then one
    /// `span` per closed phase and one `cycle` marker per recorded cycle,
    /// all on the `[metal-command]` steady clock (`%.9f` seconds, same as
    /// `device.cpp`). Prefixed so one stderr log carries both traces.
    fn format_span_dump(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + self.spans.len() + self.cycle_marks.len());
        out.push(format!(
            "[dspark-span] {{\"kind\":\"turn\",\"label\":\"{}\",\"model\":\"{}\",\"cycles\":{},\"spans\":{}}}\n",
            self.label,
            self.model_type,
            self.cycle_index,
            self.spans.len()
        ));
        out.extend(self.spans.iter().map(|s| {
            format!(
                "[dspark-span] {{\"kind\":\"span\",\"phase\":\"{}\",\"cycle\":{},\"start\":{:.9},\"end\":{:.9}}}\n",
                s.phase, s.cycle, s.start_s, s.end_s
            )
        }));
        out.extend(self.cycle_marks.iter().map(|m| {
            format!(
                "[dspark-span] {{\"kind\":\"cycle\",\"cycle\":{},\"depth\":{},\"keep\":{}}}\n",
                m.cycle, m.depth, m.keep
            )
        }));
        out
    }

    /// One `write` per line: the Metal trace writes stderr from its
    /// completion-handler thread, so a line must never split across writes.
    fn print_span_dump(&self) {
        use std::io::Write;
        let mut err = std::io::stderr().lock();
        for line in self.format_span_dump() {
            let _ = err.write_all(line.as_bytes());
        }
    }

    fn print_stderr_report(&self, n: f64, wall_ms: f64, wall_tok_s: f64) {
        let report = self.format_stderr_report(n, wall_ms, wall_tok_s);
        eprintln!("{}", report);
        tracing::info!(target: "mlx_core::decode", "{}", report);
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn steady_now_s_for_test() -> f64 {
    steady_now_s()
}

#[cfg(feature = "test-hooks")]
impl DecodeProfiler {
    #[doc(hidden)]
    pub fn format_stderr_report_for_test(&self, n: f64, wall_ms: f64, wall_tok_s: f64) -> String {
        self.format_stderr_report(n, wall_ms, wall_tok_s)
    }

    #[doc(hidden)]
    pub fn format_span_dump_for_test(&self) -> Vec<String> {
        self.format_span_dump()
    }

    #[doc(hidden)]
    pub fn first_token_time_for_test(&self) -> Option<Instant> {
        self.first_token_time
    }

    #[doc(hidden)]
    pub fn cycle_index_for_test(&self) -> u32 {
        self.cycle_index
    }

    #[doc(hidden)]
    pub fn phase_stack_is_empty_for_test(&self) -> bool {
        self.phase_stack.is_empty()
    }

    #[doc(hidden)]
    pub fn prompt_tokens_for_test(&self) -> u32 {
        self.prompt_tokens
    }

    #[doc(hidden)]
    pub fn prefill_ms_for_test(&self) -> f64 {
        self.prefill_ms
    }

    #[doc(hidden)]
    pub fn first_prefill_start_for_test(&self) -> Option<Instant> {
        self.first_prefill_start
    }

    #[doc(hidden)]
    pub fn loop_start_for_test(&self) -> Option<Instant> {
        self.loop_start
    }
}

#[cfg(test)]
mod request_perf_tests {
    use super::*;
    use crate::profiling::PerformanceMetrics;
    use std::time::Duration;

    fn empty_metrics() -> PerformanceMetrics {
        PerformanceMetrics {
            ttft_ms: 10.0,
            prefill_tokens_per_second: 1000.0,
            decode_tokens_per_second: 50.0,
            mtp_mean_accepted_tokens: None,
            mtp_mean_accepted_tokens_total: None,
            mtp_acceptance_by_position: None,
            mtp_cycles: None,
            mtp_mean_depth: None,
            profile_phases: None,
            itl_ms: None,
            ttft_parts_ms: None,
            decode_gap_causes: None,
            pool_grow: None,
            prefix_match_source: None,
        }
    }

    #[test]
    fn request_disabled_has_zero_itl_allocation_and_no_perf_fill() {
        let mut profiler = DecodeProfiler::new_for_request("test_off", "qwen3_5", false);
        profiler.begin("forward");
        profiler.end();
        profiler.mark_first_token();
        profiler.step();
        profiler.step();
        profiler.step();

        assert_eq!(profiler.itl_capacity_for_test(), 0);
        assert!(profiler.itl_stats().is_none());

        let mut metrics = empty_metrics();
        profiler.fill_request_perf_metrics(&mut metrics);
        assert!(metrics.profile_phases.is_none());
        assert!(metrics.itl_ms.is_none());
    }

    #[test]
    fn request_enabled_records_phases_itl_and_does_not_pollute_global_store() {
        let store_len_before = profiling::PROFILING_STORE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len();

        let mut profiler = DecodeProfiler::new_for_request("test_on", "qwen3_5", true);
        assert!(profiler.is_enabled());
        assert!(!profiler.record_spans || is_env_enabled());

        profiler.record_duration("forward", Duration::from_micros(2500));
        profiler.record_duration("sample", Duration::from_micros(300));
        // Order A: step() before mark_first_token() (decode.rs / hybrid_scheduler.rs)
        profiler.step();
        profiler.mark_first_token();
        profiler.step();
        profiler.step();
        profiler.report();

        if !profiling::is_active() {
            let store_len_after = profiling::PROFILING_STORE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len();
            assert_eq!(
                store_len_before, store_len_after,
                "request-scoped perf_metrics must not push to global PROFILING_STORE"
            );
        }

        let mut metrics = empty_metrics();
        profiler.fill_request_perf_metrics(&mut metrics);
        let phases = metrics
            .profile_phases
            .as_ref()
            .expect("profile_phases populated");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].name, "forward");
        assert_eq!(phases[1].name, "sample");

        let itl = metrics.itl_ms.as_ref().expect("itl_ms populated");
        assert_eq!(itl.samples, 2, "3 tokens must yield 2 ITL intervals");
        assert!(itl.mean >= 0.0 && itl.max >= itl.mean);

        // Order B: mark_first_token() before step() (mtp_turn.rs / dspark_turn.rs)
        let mut profiler_b = DecodeProfiler::new_for_request("test_on_b", "qwen3_5", true);
        profiler_b.mark_first_token();
        profiler_b.step();
        profiler_b.step();
        profiler_b.step();
        let itl_b = profiler_b.itl_stats().expect("itl_stats for order B");
        assert_eq!(itl_b.samples, 2, "3 tokens must yield 2 ITL intervals");
    }

    #[test]
    fn itl_quantiles_and_top_8_stalls_are_exact() {
        let mut profiler = DecodeProfiler::new_for_request("test_quantiles", "qwen3_5", true);
        // 100 samples: 90 normal (10ms..=99ms) + 10 stalls strictly over 500ms.
        for i in 1..=90u32 {
            profiler.push_itl_us_for_test(i * 1_000);
        }
        // Index 91..=100 (1-based token_index): 10 stalls with distinct durations.
        let stall_ms = [600u32, 950, 501, 1200, 750, 800, 1500, 620, 510, 1100];
        for &ms in &stall_ms {
            profiler.push_itl_us_for_test(ms * 1_000);
        }

        let stats = profiler.itl_stats().expect("itl_stats");
        assert_eq!(stats.samples, 100);
        // Nearest-rank on 100 sorted samples:
        // p50 -> 50th element = 50ms
        // p95 -> 95th element = 5th stall in sorted order:
        //   sorted stalls: 501, 510, 600, 620, 750, 800, 950, 1100, 1200, 1500
        //   95th element = 750ms; 99th element = 1200ms; max = 1500ms.
        assert!((stats.p50 - 50.0).abs() < 1e-6, "p50={}", stats.p50);
        assert!((stats.p95 - 750.0).abs() < 1e-6, "p95={}", stats.p95);
        assert!((stats.p99 - 1200.0).abs() < 1e-6, "p99={}", stats.p99);
        assert!((stats.max - 1500.0).abs() < 1e-6, "max={}", stats.max);
        assert_eq!(stats.stalls_over_500ms, 10);

        let top = stats.top_stalls.expect("top_stalls");
        assert_eq!(top.len(), 8, "top_stalls must cap at 8 entries");
        let expected: &[(u32, f64)] = &[
            (97, 1500.0),
            (94, 1200.0),
            (100, 1100.0),
            (92, 950.0),
            (96, 800.0),
            (95, 750.0),
            (98, 620.0),
            (91, 600.0),
        ];
        for (got, &(exp_idx, exp_ms)) in top.iter().zip(expected.iter()) {
            assert_eq!(got.token_index, exp_idx);
            assert!((got.ms - exp_ms).abs() < 1e-6);
        }
    }

    #[test]
    fn itl_boundary_500ms_is_not_counted_as_stall() {
        let mut profiler = DecodeProfiler::new_for_request("test_boundary", "qwen3_5", true);
        profiler.push_itl_us_for_test(500_000); // exactly 500.0 ms -> not > 500ms
        let stats = profiler.itl_stats().expect("itl_stats");
        assert_eq!(stats.stalls_over_500ms, 0);
        assert!(stats.top_stalls.is_none());
    }
}
