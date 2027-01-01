//! Global profiling store and NAPI exports.
//!
//! Provides programmatic control over decode loop profiling.
//! When enabled, `DecodeProfiler` pushes `GenerationProfile` entries
//! into a global store which can be retrieved from JavaScript.
//!
//! Zero overhead when disabled: a single `AtomicBool::load(Relaxed)` (~1ns).

use std::sync::atomic::Ordering;
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use napi_derive::napi;

mod store {
    use std::sync::atomic::AtomicBool;
    use std::sync::{LazyLock, Mutex};

    use super::GenerationProfile;

    /// Fast check — inlined, ~1ns per call.
    pub static PROFILING_ENABLED: AtomicBool = AtomicBool::new(false);

    /// Accumulated generation profiles.
    pub static PROFILING_STORE: LazyLock<Mutex<Vec<GenerationProfile>>> =
        LazyLock::new(|| Mutex::new(Vec::new()));
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use store::{PROFILING_ENABLED, PROFILING_STORE};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use store::{PROFILING_ENABLED, PROFILING_STORE};

/// Session start time (reset on `reset_profiling_data`).
pub(crate) static SESSION_START: LazyLock<Mutex<Instant>> =
    LazyLock::new(|| Mutex::new(Instant::now()));

// ── Data structures ────────────────────────────────────────────────

/// Single inter-token latency stall exceeding 500 ms.
#[napi(object)]
#[derive(Clone, Debug, PartialEq)]
pub struct ItlStall {
    /// 1-based token index after the first emitted token (token #2 is index 1).
    pub token_index: u32,
    /// Inter-token latency in milliseconds.
    pub ms: f64,
    /// Milliseconds elapsed from the first emitted token to this stalled token's completion.
    pub offset_ms: Option<f64>,
}

/// Per-request inter-token latency (ITL) summary statistics (in milliseconds).
#[napi(object)]
#[derive(Clone, Debug, PartialEq)]
pub struct ItlStats {
    /// Number of inter-token intervals measured (`generated_tokens - 1`).
    pub samples: u32,
    /// Arithmetic mean ITL (ms).
    pub mean: f64,
    /// Median (50th percentile) ITL (ms).
    pub p50: f64,
    /// 95th percentile ITL (ms).
    pub p95: f64,
    /// 99th percentile ITL (ms).
    pub p99: f64,
    /// Maximum ITL (ms).
    pub max: f64,
    /// Count of inter-token intervals strictly exceeding 500 ms.
    pub stalls_over_500ms: u32,
    /// Up to 8 worst stalls exceeding 500 ms, sorted descending by `ms`.
    pub top_stalls: Option<Vec<ItlStall>>,
}

/// Per-turn TTFT breakdown (in milliseconds) attributed by the scheduler.
#[napi(object)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnTtftPartsMs {
    /// Time spent executing this turn's own prefill slices (ms).
    pub own_prefill: f64,
    /// Time spent waiting on a governor memory/concurrency claim (ms).
    pub claim_wait: f64,
    /// Time held behind other lanes' decode steps before first token (ms).
    pub decode: f64,
    /// Time held behind other lanes' prefill slices before first token (ms).
    pub other_prefill: f64,
}

/// Per-turn decode-gap cause counters (intervals exceeding the decode-gap target)
/// attributed by the scheduler.
#[napi(object)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnDecodeGapCauses {
    /// Gaps caused by sibling prefill units running beside this decoding lane.
    pub prefill_unit: u32,
    /// Gaps caused by memory/concurrency claim waits.
    pub claim_wait: u32,
    /// Gaps caused by cold-tier SSD reads.
    pub ssd_read: u32,
    /// Gaps caused by KV pool releases.
    pub pool_release: u32,
    /// Gaps caused by scheduler replans.
    pub replan: u32,
    /// Gaps with no specific attributed scheduler cause.
    pub other: u32,
    /// Total time (ms) spent in sibling prefill units during `prefill_unit`-caused gaps.
    pub prefill_ms: f64,
}

/// Paged-KV pool-grow timings from the `[MLX_TRACE] paged pool_grow` line.
///
/// The adapter keeps these counters cumulative since load; the scheduler
/// takes a snapshot at a turn's admission baseline and reports the delta at
/// finish. Only successful grows that reach the trace line are counted. A
/// grow that fails (including one that swapped some layers before failing)
/// logs a warning without grow stats and is not represented here.
///
/// `alloc_ms` / `copy_ms` / `sync_ms` / `oom_retries` are only accumulated
/// when the grow reports batches > 0, mirroring the trace line's stats.
#[napi(object)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoolGrowStats {
    /// Successful pool grows recorded.
    pub count: u32,
    /// Wall time from `try_grow_pool` start to the trace point (ms).
    pub total_ms: f64,
    /// `try_grow_pool` start to `grow_to` start: GPU stream drains, pending
    /// pool-write flush and admission/headroom waits (ms).
    pub drain_ms: f64,
    /// `grow_to`, allocator growth and notification time (ms).
    pub grow_ms: f64,
    /// Per-layer allocation time inside `grow_to` (ms).
    pub alloc_ms: f64,
    /// Per-layer old-buffer copy time inside `grow_to` (ms).
    pub copy_ms: f64,
    /// Per-layer allocation/copy synchronization inside `grow_to` (ms).
    pub sync_ms: f64,
    /// OOM retries inside `grow_to`.
    pub oom_retries: u32,
}

impl PoolGrowStats {
    /// Add one successful grow's measured timings. `batches` is the layer
    /// batch count from `LayerKVPool::last_grow_stats`; the per-layer
    /// breakdown is ignored when it is zero, exactly like the trace line.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_grow(
        &mut self,
        drain_ms: f64,
        grow_ms: f64,
        total_ms: f64,
        batches: u32,
        alloc_ms: f64,
        copy_ms: f64,
        sync_ms: f64,
        oom_retries: u64,
    ) {
        self.count = self.count.saturating_add(1);
        self.drain_ms += drain_ms.max(0.0);
        self.grow_ms += grow_ms.max(0.0);
        self.total_ms += total_ms.max(0.0);
        if batches > 0 {
            self.alloc_ms += alloc_ms.max(0.0);
            self.copy_ms += copy_ms.max(0.0);
            self.sync_ms += sync_ms.max(0.0);
            self.oom_retries = self
                .oom_retries
                .saturating_add(u32::try_from(oom_retries).unwrap_or(u32::MAX));
        }
    }

    /// Accumulate another [`PoolGrowStats`] snapshot into `self` (e.g. summing
    /// Group 0 + Group 1 counters across a hybrid KV coordinator).
    pub fn add_stats(&mut self, other: Self) {
        self.count = self.count.saturating_add(other.count);
        self.total_ms = (self.total_ms + other.total_ms.max(0.0)).max(0.0);
        self.drain_ms = (self.drain_ms + other.drain_ms.max(0.0)).max(0.0);
        self.grow_ms = (self.grow_ms + other.grow_ms.max(0.0)).max(0.0);
        self.alloc_ms = (self.alloc_ms + other.alloc_ms.max(0.0)).max(0.0);
        self.copy_ms = (self.copy_ms + other.copy_ms.max(0.0)).max(0.0);
        self.sync_ms = (self.sync_ms + other.sync_ms.max(0.0)).max(0.0);
        self.oom_retries = self.oom_retries.saturating_add(other.oom_retries);
    }

    /// This total minus an earlier snapshot, saturating so an out-of-order
    /// baseline yields zero rather than negative values.
    pub fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            count: self.count.saturating_sub(earlier.count),
            total_ms: (self.total_ms - earlier.total_ms).max(0.0),
            drain_ms: (self.drain_ms - earlier.drain_ms).max(0.0),
            grow_ms: (self.grow_ms - earlier.grow_ms).max(0.0),
            alloc_ms: (self.alloc_ms - earlier.alloc_ms).max(0.0),
            copy_ms: (self.copy_ms - earlier.copy_ms).max(0.0),
            sync_ms: (self.sync_ms - earlier.sync_ms).max(0.0),
            oom_retries: self.oom_retries.saturating_sub(earlier.oom_retries),
        }
    }
}

/// Lightweight performance metrics returned by chat/chatStream when
/// `reportPerformance: true` or `perfMetrics: true` is set in the config.
#[napi(object)]
#[derive(Clone, Debug)]
pub struct PerformanceMetrics {
    /// Time to first token (ms) — wall-clock from generation start to
    /// first token extracted. Includes tokenization, prefill (lazy graph
    /// construction + first GPU eval), and first sample.
    pub ttft_ms: f64,
    /// Prefill throughput: prompt_tokens / (ttft_ms / 1000).
    pub prefill_tokens_per_second: f64,
    /// Decode throughput: (generated_tokens - 1) / decode_time.
    /// Excludes the first token (counted as prefill).
    pub decode_tokens_per_second: f64,
    /// MTP speculative decode: mean accepted *draft* tokens per cycle
    /// (range `[0, depth]`). EXCLUDES the always-verified token each cycle
    /// commits. `None` on plain autoregressive runs where no MTP cycle
    /// executed. This is the historical drafts-only metric; for the
    /// mlx-vlm-comparable headline see [`Self::mtp_mean_accepted_tokens_total`].
    pub mtp_mean_accepted_tokens: Option<f64>,
    /// MTP speculative decode: mean *committed* tokens per cycle, INCLUDING
    /// the single always-verified token each cycle emits — i.e.
    /// `mtp_accepted_drafts_total / mtp_cycles + 1.0`. This is the
    /// mlx-vlm-comparable headline accept rate: it equals mlx-vlm's
    /// `mean_accepted_tokens = (accepted_drafts + rounds) / rounds`
    /// (`mlx-vlm/mlx_vlm/speculative/common.py:247`), where our
    /// `mtp_cycles` is the 1:1 analog of mlx-vlm's `rounds` (one
    /// draft+verify iteration; `record_mtp_cycle` is called exactly once
    /// per cycle). The per-cycle `+1.0` matches mlx-vlm's `+rounds`
    /// assumption — every round commits exactly one verified token
    /// (the residual on partial-accept, the bonus on full-accept), even
    /// when the final cycle's tail is EOS/length-truncated downstream
    /// (mlx-vlm makes the same assumption: it appends to `accept_lens`
    /// once per round regardless of truncation). `None` on plain
    /// autoregressive runs.
    pub mtp_mean_accepted_tokens_total: Option<f64>,
    /// MTP speculative decode: per-draft-position acceptance rate
    /// (index = draft position). `None` on plain autoregressive runs.
    pub mtp_acceptance_by_position: Option<Vec<f64>>,
    /// MTP speculative decode: number of draft+verify cycles executed.
    /// `None` on plain autoregressive runs.
    pub mtp_cycles: Option<u32>,
    /// MTP speculative decode: mean attempted draft depth per cycle.
    /// `None` on plain autoregressive runs.
    pub mtp_mean_depth: Option<f64>,
    /// Optional decode phase breakdown. Present when decode profiling
    /// is enabled via `MLX_PROFILE_DECODE=1`, `setProfilingEnabled(true)`,
    /// or per-request `perfMetrics: true`.
    pub profile_phases: Option<Vec<PhaseProfile>>,
    /// Optional per-request inter-token latency distribution and stall summary.
    /// Present when `reportPerformance: true` or `perfMetrics: true` and at
    /// least 2 tokens were emitted.
    pub itl_ms: Option<ItlStats>,
    /// Optional per-turn scheduler TTFT attribution (ms). Present on scheduled
    /// turns when `reportPerformance: true` or `perfMetrics: true`.
    pub ttft_parts_ms: Option<TurnTtftPartsMs>,
    /// Optional per-turn scheduler decode-gap cause counters. Present on
    /// scheduled turns when `reportPerformance: true` or `perfMetrics: true`.
    pub decode_gap_causes: Option<TurnDecodeGapCauses>,
    /// Optional per-turn paged-KV pool-grow timing. Present on scheduled
    /// paged turns when `reportPerformance: true` or `perfMetrics: true`.
    pub pool_grow: Option<PoolGrowStats>,
    /// Where the reused prompt prefix came from: "warm_live", "ram_state",
    /// "ssd_state", "cold_cache", or "none".
    pub prefix_match_source: Option<String>,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct MemorySnapshot {
    /// Active (non-cached) memory in bytes.
    pub active_bytes: f64,
    /// Peak memory usage in bytes.
    pub peak_bytes: f64,
    /// Cache memory in bytes.
    pub cache_bytes: f64,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct PhaseProfile {
    /// Phase name (e.g. "forward", "sample", "eval_token").
    pub name: String,
    /// Total wall-clock time spent in this phase (ms).
    pub total_ms: f64,
    /// Average time per invocation (µs).
    pub avg_us_per_token: f64,
    /// Number of invocations.
    pub count: u32,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct GenerationProfile {
    /// Label identifying the decode loop variant.
    pub label: String,
    /// Model type (e.g. "qwen3_5", "qwen3_5_moe", "qwen3").
    pub model_type: String,
    /// Number of tokens generated.
    pub num_tokens: u32,
    /// Number of prompt tokens.
    pub prompt_tokens: u32,
    /// Prefill wall-clock time (ms).
    pub prefill_ms: f64,
    /// Decode wall-clock time (ms).
    pub decode_ms: f64,
    /// Total wall-clock time (prefill + decode) (ms).
    pub total_ms: f64,
    /// Tokens per second (decode only).
    pub tokens_per_second: f64,
    /// Time to first token (ms) — from decode loop start to first token extracted.
    pub time_to_first_token_ms: f64,
    /// Per-phase breakdown.
    pub phases: Vec<PhaseProfile>,
    /// MTP speculative decode: mean accepted *draft* tokens per cycle
    /// (excludes the always-verified token). Historical drafts-only metric.
    pub mtp_mean_accepted_tokens: Option<f64>,
    /// MTP speculative decode: mean *committed* tokens per cycle, INCLUDING
    /// the always-verified token (`mtp_accepted_drafts_total / mtp_cycles
    /// + 1.0`). mlx-vlm-comparable headline; equals mlx-vlm's
    /// `(accepted_drafts + rounds) / rounds` (`common.py:247`).
    pub mtp_mean_accepted_tokens_total: Option<f64>,
    /// MTP speculative decode: per-draft-position acceptance rate.
    pub mtp_acceptance_by_position: Option<Vec<f64>>,
    /// MTP speculative decode: number of draft+verify cycles executed.
    pub mtp_cycles: Option<u32>,
    /// MTP speculative decode: mean attempted draft depth per cycle.
    pub mtp_mean_depth: Option<f64>,
    /// Memory snapshot before generation.
    pub memory_before: Option<MemorySnapshot>,
    /// Memory snapshot after generation.
    pub memory_after: Option<MemorySnapshot>,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct GpuInfo {
    /// GPU architecture generation (M1=13, M2=14, M3=15, M4=16, M5=17).
    pub architecture_gen: i32,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct ProfilingSummary {
    /// Total tokens generated across all generations.
    pub total_tokens: u32,
    /// Total prompt tokens across all generations.
    pub total_prompt_tokens: u32,
    /// Average tokens per second.
    pub avg_tokens_per_second: f64,
    /// Average time to first token (ms).
    pub avg_time_to_first_token_ms: f64,
    /// Average prefill time (ms).
    pub avg_prefill_ms: f64,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct ProfilingSession {
    /// GPU hardware info.
    pub gpu_info: GpuInfo,
    /// Total session duration (ms).
    pub total_duration_ms: f64,
    /// Individual generation profiles.
    pub generations: Vec<GenerationProfile>,
    /// Aggregate summary.
    pub summary: ProfilingSummary,
}

// ── NAPI exports ───────────────────────────────────────────────────

/// Enable or disable profiling globally.
#[napi]
pub fn set_profiling_enabled(enabled: bool) {
    PROFILING_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Check whether profiling is currently enabled.
#[napi]
pub fn is_profiling_enabled() -> bool {
    PROFILING_ENABLED.load(Ordering::Relaxed)
}

/// Retrieve all collected profiling data as a `ProfilingSession`.
#[napi]
pub fn get_profiling_data() -> ProfilingSession {
    let generations = PROFILING_STORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let session_ms = SESSION_START
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .elapsed()
        .as_secs_f64()
        * 1000.0;

    let gpu_info = GpuInfo {
        architecture_gen: unsafe { mlx_sys::mlx_gpu_architecture_gen() },
    };

    let summary = build_summary(&generations);

    ProfilingSession {
        gpu_info,
        total_duration_ms: session_ms,
        generations,
        summary,
    }
}

/// Snapshot of MLX's GPU memory counters at this instant. All values
/// are in bytes. On Apple Silicon, GPU and CPU share unified memory,
/// so these are NOT a separate "VRAM" pool — they reflect MLX's own
/// tracking of `StorageModePrivate` Metal buffers (model weights,
/// `LayerKVPool`, transient intermediate tensors) attributed to the
/// MLX runtime in this process.
///
/// Useful for live observability during long-running sessions:
///
/// ```js
/// const { getMemorySnapshot } = require('@mlx-node/core');
/// setInterval(() => {
///   const m = getMemorySnapshot();
///   console.log(`active=${(m.activeBytes/1e9).toFixed(2)}GB peak=${(m.peakBytes/1e9).toFixed(2)}GB cache=${(m.cacheBytes/1e9).toFixed(2)}GB`);
/// }, 1000);
/// ```
#[napi(object)]
pub struct GpuMemorySnapshot {
    /// Current actively-used GPU buffer bytes (excludes cache pool).
    pub active_bytes: f64,
    /// Peak GPU buffer bytes since the last `resetPeakMemory()` call.
    pub peak_bytes: f64,
    /// Bytes held in MLX's caching allocator (released by `clearCache`).
    pub cache_bytes: f64,
}

/// Sample MLX's GPU memory counters. See [`GpuMemorySnapshot`].
#[napi]
pub fn get_memory_snapshot() -> GpuMemorySnapshot {
    use crate::array::{get_active_memory, get_cache_memory, get_peak_memory};
    GpuMemorySnapshot {
        active_bytes: get_active_memory(),
        peak_bytes: get_peak_memory(),
        cache_bytes: get_cache_memory(),
    }
}

/// Reset MLX's peak-memory counter to the current active level.
/// Useful for measuring per-request peak memory in a long-running
/// process — call before a request, sample
/// `getMemorySnapshot().peakBytes` after.
#[napi]
pub fn reset_peak_memory() {
    crate::array::reset_peak_memory();
}

/// Clear all collected profiling data and reset session timer.
#[napi]
pub fn reset_profiling_data() {
    PROFILING_STORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    *SESSION_START.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
}

// ── Internal API (called by DecodeProfiler) ────────────────────────

/// Fast inline check used by `DecodeProfiler` to decide whether to record.
#[inline]
pub fn is_active() -> bool {
    PROFILING_ENABLED.load(Ordering::Relaxed)
}

/// Push a completed generation profile into the global store.
pub fn push_generation(profile: GenerationProfile) {
    PROFILING_STORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(profile);
}

/// Take a memory snapshot at this instant.
pub fn snapshot_memory() -> MemorySnapshot {
    use crate::array::{get_active_memory, get_cache_memory, get_peak_memory};
    MemorySnapshot {
        active_bytes: get_active_memory(),
        peak_bytes: get_peak_memory(),
        cache_bytes: get_cache_memory(),
    }
}

// ── Helpers ────────────────────────────────────────────────────────

#[cfg(not(feature = "test-hooks"))]
fn build_summary(generations: &[GenerationProfile]) -> ProfilingSummary {
    build_summary_impl(generations)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn build_summary(generations: &[GenerationProfile]) -> ProfilingSummary {
    build_summary_impl(generations)
}

fn build_summary_impl(generations: &[GenerationProfile]) -> ProfilingSummary {
    if generations.is_empty() {
        return ProfilingSummary {
            total_tokens: 0,
            total_prompt_tokens: 0,
            avg_tokens_per_second: 0.0,
            avg_time_to_first_token_ms: 0.0,
            avg_prefill_ms: 0.0,
        };
    }

    let n = generations.len() as f64;
    let total_tokens: u32 = generations.iter().map(|g| g.num_tokens).sum();
    let total_prompt_tokens: u32 = generations.iter().map(|g| g.prompt_tokens).sum();
    let avg_tps: f64 = generations.iter().map(|g| g.tokens_per_second).sum::<f64>() / n;
    let avg_ttft: f64 = generations
        .iter()
        .map(|g| g.time_to_first_token_ms)
        .sum::<f64>()
        / n;
    let avg_prefill: f64 = generations.iter().map(|g| g.prefill_ms).sum::<f64>() / n;

    ProfilingSummary {
        total_tokens,
        total_prompt_tokens,
        avg_tokens_per_second: avg_tps,
        avg_time_to_first_token_ms: avg_ttft,
        avg_prefill_ms: avg_prefill,
    }
}
