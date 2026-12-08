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

/// Lightweight performance metrics returned by chat/chatStream when
/// `reportPerformance: true` is set in the config.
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
    /// is enabled via `MLX_PROFILE_DECODE=1` or `setProfilingEnabled(true)`.
    pub profile_phases: Option<Vec<PhaseProfile>>,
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
