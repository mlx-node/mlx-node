//! Single canonical backend & hardware capability layer for `mlx-core`.
//!
//! Covers `(macOS | Linux | Windows) x (Metal | CUDA | CPU)` with:
//! - Lazy `OnceLock` initialization of static host hardware topology (`dlopen` safe).
//! - Zero-FFI hot-path `active_backend()` via a relaxed `AtomicU8` mirror of MLX's
//!   default device, mutated exclusively through [`set_default_device`].
//! - Dynamic free-memory probing (`query_free_device_memory`) and budget-driven
//!   transient dense-weight retention (`can_retain_dense_prefill`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use napi_derive::napi;

use crate::array::MxArray;
use crate::stream::DeviceType;

/// Runtime backend and feature capabilities reported to TypeScript callers.
///
/// Replaces `process.platform === 'darwin' | 'linux'` heuristics in higher-level
/// packages with concrete, backend-truthful capabilities across
/// `(macOS | Linux | Windows) x (Metal | CUDA | CPU)`.
#[napi(object)]
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeCapabilities {
    /// Active host GPU backend: `"metal"`, `"cuda"`, or `"cpu"`.
    pub backend: String,
    /// Whether the active device shares unified memory with the host CPU.
    pub is_unified_memory: bool,
    /// Total usable device memory in bytes (or host RAM on CPU-only hosts).
    pub total_memory_bytes: f64,
    /// Whether block-paged KV attention is available on this host (Metal or CUDA).
    pub supports_paged_attention: bool,
    /// Whether fused Gated Delta Net (GDN) kernels are available on this host.
    pub supports_fused_gdn: bool,
    /// Whether dense Qwen3.5/Qwen3.8 DFlash2 speculative decoding is supported.
    pub supports_dense_dflash2: bool,
    /// Whether MoE DFlash2 speculative decoding is supported.
    pub supports_moe_dflash2: bool,
    /// Human-readable GPU device name (e.g. `"Apple M4 Max"`, `"NVIDIA GB10"`), if available.
    pub gpu_name: Option<String>,
    /// GPU core count (Metal GPU cores on Apple Silicon; CUDA SM count on NVIDIA), if reported.
    pub gpu_core_count: Option<u32>,
    /// Apple GPU architecture generation (e.g. M1=13 .. M5=17), or absent off Metal.
    pub apple_gpu_gen: Option<u32>,
    /// Whether Metal NAX kernels are available on this device, or absent off Metal.
    pub metal_nax: Option<bool>,
    /// CUDA compute capability major version, or absent off CUDA.
    pub cuda_sm_major: Option<u32>,
    /// CUDA compute capability minor version, or absent off CUDA.
    pub cuda_sm_minor: Option<u32>,
    /// Linked MLX C++ library version string (e.g. `"0.33.0"`), if available.
    pub mlx_version: Option<String>,
    /// Short lowercase git commit SHA compiled into the native addon, if available.
    pub git_sha: Option<String>,
}

/// Query static host backend and runtime feature capabilities (context-free).
#[napi]
pub fn get_runtime_capabilities() -> RuntimeCapabilities {
    let c = caps();
    let backend = match c.host_gpu {
        HostGpuBackend::Metal => "metal",
        HostGpuBackend::Cuda => "cuda",
        HostGpuBackend::None => "cpu",
    };
    let is_metal = c.host_gpu == HostGpuBackend::Metal;
    let is_cuda = c.host_gpu == HostGpuBackend::Cuda;
    RuntimeCapabilities {
        backend: backend.to_string(),
        is_unified_memory: c.is_unified_memory,
        total_memory_bytes: c.total_device_bytes as f64,
        supports_paged_attention: is_metal || is_cuda,
        supports_fused_gdn: is_metal || is_cuda,
        supports_dense_dflash2: is_metal || is_cuda,
        supports_moe_dflash2: is_metal,
        gpu_name: c.gpu_name.clone(),
        gpu_core_count: c.gpu_core_count,
        apple_gpu_gen: c.apple_gpu_gen,
        metal_nax: is_metal.then_some(c.metal_nax),
        cuda_sm_major: c.cuda_sm.map(|(major, _)| u32::from(major)),
        cuda_sm_minor: c.cuda_sm.map(|(_, minor)| u32::from(minor)),
        mlx_version: c.mlx_version.clone(),
        git_sha: option_env!("MLX_BUILD_GIT_SHA")
            .filter(|s| !s.is_empty())
            .map(String::from),
    }
}

/// Query dynamic free GPU memory in bytes (NVML-first on discrete CUDA), if available.
#[napi]
pub fn query_free_device_memory_bytes() -> Option<f64> {
    query_free_device_memory().map(|b| b as f64)
}

/// Static GPU backend compiled into and detected on this host (constant per process).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostGpuBackend {
    Metal,
    Cuda,
    None,
}

/// Active execution backend for the current op (honors dynamic `CpuConvertGuard`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBackend {
    MetalGpu,
    CudaGpu,
    Cpu,
}

/// Static device capabilities cached once lazily on first query.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BackendCaps {
    pub host_gpu: HostGpuBackend,
    pub total_device_bytes: u64,
    pub is_unified_memory: bool,
    pub cuda_sm: Option<(u8, u8)>,
    pub apple_gpu_gen: Option<u32>,
    pub metal_nax: bool,
    pub gpu_name: Option<String>,
    pub gpu_core_count: Option<u32>,
    pub mlx_version: Option<String>,
}

const DEV_UNINIT: u8 = 2;
const DEV_CPU: u8 = 0;
const DEV_GPU: u8 = 1;

static CAPS: OnceLock<BackendCaps> = OnceLock::new();
static DEFAULT_DEVICE: AtomicU8 = AtomicU8::new(DEV_UNINIT);
static RETAINED_DENSE_BYTES: AtomicU64 = AtomicU64::new(0);
static RETAINED_BASE_ACTIVE: AtomicU64 = AtomicU64::new(0);

fn probe_caps() -> BackendCaps {
    // SAFETY: All FFI probes below catch C++ exceptions internally.
    let has_metal = unsafe { mlx_sys::mlx_metal_is_available() };
    let host_gpu = if has_metal {
        HostGpuBackend::Metal
    } else if unsafe { mlx_sys::mlx_cuda_is_available() } {
        HostGpuBackend::Cuda
    } else {
        HostGpuBackend::None
    };

    let mut total_device_bytes = 0u64;
    let mut is_unified_memory = true;
    let mem_rc = unsafe {
        mlx_sys::mlx_device_static_memory_info(&mut total_device_bytes, &mut is_unified_memory)
    };
    if mem_rc != 0 || total_device_bytes == 0 {
        total_device_bytes = crate::utils::host::physical_memory().unwrap_or(0);
        if host_gpu == HostGpuBackend::None {
            is_unified_memory = true;
        }
    }

    let cuda_sm = if host_gpu == HostGpuBackend::Cuda {
        let mut major = 0i32;
        let mut minor = 0i32;
        if unsafe { mlx_sys::mlx_cuda_compute_capability(&mut major, &mut minor) } && major > 0 {
            Some((major.clamp(0, 255) as u8, minor.clamp(0, 255) as u8))
        } else {
            None
        }
    } else {
        None
    };

    let (apple_gpu_gen, metal_nax) = if host_gpu == HostGpuBackend::Metal {
        let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
        let nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
        ((gpu_gen > 0).then_some(gpu_gen as u32), nax)
    } else {
        (None, false)
    };

    let gpu_name = if host_gpu != HostGpuBackend::None {
        let mut buf = [0u8; 256];
        let rc = unsafe {
            mlx_sys::mlx_gpu_device_name(buf.as_mut_ptr() as *mut std::ffi::c_char, buf.len())
        };
        if rc == 0 {
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let name = String::from_utf8_lossy(&buf[..nul]).trim().to_string();
            (!name.is_empty()).then_some(name)
        } else {
            None
        }
    } else {
        None
    };

    let gpu_core_count = match host_gpu {
        HostGpuBackend::Metal => {
            let count = unsafe { mlx_sys::mlx_gpu_reported_core_count() };
            (count > 0).then_some(count as u32)
        }
        HostGpuBackend::Cuda => {
            let count = unsafe { mlx_sys::mlx_cuda_sm_count() };
            (count > 0).then_some(count as u32)
        }
        HostGpuBackend::None => None,
    };

    let mlx_version = {
        let ptr = unsafe { mlx_sys::mlx_version() };
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `mlx_version()` returns a static NUL-terminated C string (or `""`).
            let version = unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_string_lossy()
                .trim()
                .to_string();
            (!version.is_empty()).then_some(version)
        }
    };

    // Seed the default-device atomic mirror lazily on first probe.
    let raw_dev = unsafe { mlx_sys::mlx_default_device() };
    let mirrored = if raw_dev == 0 { DEV_CPU } else { DEV_GPU };
    let _ =
        DEFAULT_DEVICE.compare_exchange(DEV_UNINIT, mirrored, Ordering::Release, Ordering::Relaxed);

    BackendCaps {
        host_gpu,
        total_device_bytes,
        is_unified_memory,
        cuda_sm,
        apple_gpu_gen,
        metal_nax,
        gpu_name,
        gpu_core_count,
        mlx_version,
    }
}

/// Cached static host capabilities (probed lazily once per process).
#[inline]
pub fn caps() -> &'static BackendCaps {
    CAPS.get_or_init(probe_caps)
}

/// Read the mirrored active default device without crossing FFI on the hot path.
#[inline]
pub(crate) fn default_device() -> DeviceType {
    let cur = DEFAULT_DEVICE.load(Ordering::Relaxed);
    let val = if cur == DEV_UNINIT {
        let _ = caps();
        DEFAULT_DEVICE.load(Ordering::Relaxed)
    } else {
        cur
    };
    if val == DEV_CPU {
        DeviceType::Cpu
    } else {
        DeviceType::Gpu
    }
}

/// Update MLX's default device and keep the zero-FFI atomic mirror synchronized.
pub(crate) fn set_default_device(device: DeviceType) {
    let raw = match device {
        DeviceType::Cpu => 0,
        DeviceType::Gpu => 1,
    };
    unsafe { mlx_sys::mlx_set_default_device(raw) };
    // Re-read the actual device MLX selected in case GPU selection was ignored.
    let actual = unsafe { mlx_sys::mlx_default_device() };
    DEFAULT_DEVICE.store(
        if actual == 0 { DEV_CPU } else { DEV_GPU },
        Ordering::Release,
    );
}

/// Active backend for the current op: single atomic load + cached host enum.
#[inline]
pub fn active_backend() -> ActiveBackend {
    let c = caps();
    if default_device() == DeviceType::Cpu {
        return ActiveBackend::Cpu;
    }
    match c.host_gpu {
        HostGpuBackend::Metal => ActiveBackend::MetalGpu,
        HostGpuBackend::Cuda => ActiveBackend::CudaGpu,
        HostGpuBackend::None => ActiveBackend::Cpu,
    }
}

/// Whether Metal is available on this host (constant per process).
#[inline]
pub fn host_has_metal() -> bool {
    caps().host_gpu == HostGpuBackend::Metal
}

/// Whether CUDA is compiled in and has at least one visible GPU (constant per process).
#[inline]
pub fn host_has_cuda() -> bool {
    caps().host_gpu == HostGpuBackend::Cuda
}

/// Whether Metal GPU kernels may run right now (Metal host AND active device is GPU).
#[inline]
pub fn metal_ops_available() -> bool {
    active_backend() == ActiveBackend::MetalGpu
}

/// Whether mlx-node CUDA kernels may run right now (CUDA host AND active device is GPU).
#[inline]
pub fn cuda_ops_available() -> bool {
    active_backend() == ActiveBackend::CudaGpu
}

/// Whether CUDA `Sym8` (IMMA `m16n8k32` + `cp.async`) kernels are supported
/// on the active GPU (requires CUDA backend with Ampere SM >= 8.0).
#[inline]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn cuda_sym8_available() -> bool {
    cuda_ops_available() && caps().cuda_sm.is_some_and(|(major, _)| major >= 8)
}

#[inline]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn cuda_sym8_available() -> bool {
    cuda_ops_available() && caps().cuda_sm.is_some_and(|(major, _)| major >= 8)
}

/// Whether async eval overlap across streams is safe (Metal only; MLX-CUDA segfaults
/// in `cu::AtomicEvent::wait` on cross-stream async eval).
#[inline]
pub fn supports_async_overlap() -> bool {
    host_has_metal()
}

/// Whether secondary GPU streams are safe (Metal only).
#[inline]
pub(crate) fn supports_secondary_gpu_streams() -> bool {
    host_has_metal()
}

/// Static draft compiled-graph fusion policy: CUDA uses `CompileMode::no_fuse`
/// for BF16 rounding bit-parity; Metal stays fused. Keyed on static host backend
/// so a temporary `CpuConvertGuard` never flips compile mode mid-process.
#[inline]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn cuda_draft_no_fuse() -> bool {
    host_has_cuda()
}

#[inline]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn cuda_draft_no_fuse() -> bool {
    host_has_cuda()
}

/// Default stream device for this host (CPU on CPU-only hosts, GPU otherwise).
#[inline]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn default_stream_device() -> DeviceType {
    match caps().host_gpu {
        HostGpuBackend::None => DeviceType::Cpu,
        HostGpuBackend::Metal | HostGpuBackend::Cuda => DeviceType::Gpu,
    }
}

#[inline]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn default_stream_device() -> DeviceType {
    match caps().host_gpu {
        HostGpuBackend::None => DeviceType::Cpu,
        HostGpuBackend::Metal | HostGpuBackend::Cuda => DeviceType::Gpu,
    }
}

/// Apple GPU generation (M1=13 .. M5=17), or `None` off Metal.
#[inline]
#[allow(dead_code)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn apple_gpu_gen() -> Option<u32> {
    caps().apple_gpu_gen
}

#[inline]
#[allow(dead_code)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apple_gpu_gen() -> Option<u32> {
    caps().apple_gpu_gen
}

/// Query dynamic free GPU memory in bytes (NVML-first on CUDA), if available.
pub(crate) fn query_free_device_memory() -> Option<u64> {
    let mut free = 0u64;
    let rc = unsafe { mlx_sys::mlx_device_free_memory(&mut free) };
    (rc == 0 && free > 0).then_some(free)
}

/// Pure threshold policy for [`cuda_cache_clear_threshold_bytes`].
///
/// - On large unified-memory CUDA systems (e.g. 128 GB GB10 Spark / N1X), MLX's
///   allocator pool legitimately holds several GiB of recycled prefill/decode
///   scratch buffers, so trimming at 1 GiB triggers `cudaMemPoolTrimTo` stalls
///   between slices and every 256 tokens; scale to `max(total / 12, 8 GiB)`.
/// - On high-VRAM discrete CUDA GPUs (`>= 32 GiB`, e.g. 32–192 GiB RTX 5090 /
///   RTX 6000 / H100 / B200), scale to `clamp(total / 16, 1 GiB, 4 GiB)` so
///   back-to-back prefill slices avoid `cudaMemPoolTrimTo(0)` thrashing.
/// - On tight-VRAM discrete GPUs (`< 32 GiB`, e.g. 8–24 GiB), retain the 1 GiB cap.
pub(crate) fn cuda_cache_clear_threshold_for(
    is_unified_memory: bool,
    total_device_bytes: u64,
) -> f64 {
    const GIB_1: u64 = 1u64 << 30;
    const GIB_4: u64 = 4u64 << 30;
    const GIB_8: u64 = 8u64 << 30;
    const GIB_32: u64 = 32u64 << 30;
    if is_unified_memory && total_device_bytes > 0 {
        (total_device_bytes / 12).max(GIB_8) as f64
    } else if total_device_bytes >= GIB_32 {
        (total_device_bytes / 16).clamp(GIB_1, GIB_4) as f64
    } else {
        GIB_1 as f64
    }
}

/// Cache-memory threshold above which periodic CUDA prefill-slice and decode
/// cache clears run.
pub(crate) fn cuda_cache_clear_threshold_bytes() -> f64 {
    let c = caps();
    cuda_cache_clear_threshold_for(c.is_unified_memory, c.total_device_bytes)
}

/// Pure threshold policy for [`metal_cache_clear_threshold_bytes`].
///
/// `CacheLimitCoordinator` already bounds MLX's Metal freelist ceiling and the
/// memory governor drains under pressure; wiping a small 100–500 MiB freelist
/// between back-to-back prefill slices or before decode causes multi-ms dead
/// GPU gaps while MLX releases and immediately re-allocates buffers.
///
/// - When `CacheLimitCoordinator` has an applied cap `C`: clear only above
///   `min(C / 2, 4 GiB)` when `C >= 8 GiB` or `min(C / 2, 2 GiB)` otherwise
///   (so `C = 0` clears immediately, tight-fit `C = 1 GiB` clears above
///   `512 MiB`, `C = 6 GiB` clears above `2 GiB`, and large-RAM Macs with
///   `C >= 8 GiB` clear above `4 GiB` without stalling after long cold prefills).
/// - When no coordinator cap is applied: `2 GiB` on `>= 64 GiB` hosts,
///   `1 GiB` on `>= 32 GiB` hosts, and `512 MiB` otherwise.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn metal_cache_clear_threshold_for(
    active_cap: Option<usize>,
    total_device_bytes: u64,
) -> f64 {
    metal_cache_clear_threshold_for_impl(active_cap, total_device_bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn metal_cache_clear_threshold_for(active_cap: Option<usize>, total_device_bytes: u64) -> f64 {
    metal_cache_clear_threshold_for_impl(active_cap, total_device_bytes)
}

fn metal_cache_clear_threshold_for_impl(active_cap: Option<usize>, total_device_bytes: u64) -> f64 {
    const MIB_512: u64 = 512 << 20;
    const GIB_1: u64 = 1u64 << 30;
    const GIB_2: u64 = 2u64 << 30;
    const GIB_4: u64 = 4u64 << 30;
    const GIB_8: u64 = 8u64 << 30;
    const GIB_32: u64 = 32u64 << 30;
    const GIB_64: u64 = 64u64 << 30;
    if let Some(cap) = active_cap {
        let cap = cap as u64;
        let max_threshold = if cap >= GIB_8 { GIB_4 } else { GIB_2 };
        (cap / 2).min(max_threshold) as f64
    } else if total_device_bytes >= GIB_64 {
        GIB_2 as f64
    } else if total_device_bytes >= GIB_32 {
        GIB_1 as f64
    } else {
        MIB_512 as f64
    }
}

/// Cache-memory threshold above which Metal prefill-slice / first-token
/// boundaries call `mlx_clear_cache()`.
pub(crate) fn metal_cache_clear_threshold_bytes() -> f64 {
    metal_cache_clear_threshold_for(
        crate::cache_limit::coordinator().active_cap_bytes(),
        caps().total_device_bytes,
    )
}

/// `(active_guard_depth, saved_graphs_enabled)` protected by a mutex so nested
/// or out-of-order [`CudaGraphsGuard`] scopes never race or prematurely
/// re-enable CUDA Graphs while another guard is still active.
static CUDA_GRAPHS_DISABLE_STATE: Mutex<(usize, bool)> = Mutex::new((0, false));

mod cuda_graphs_guard {
    use std::sync::Mutex;

    use super::{CUDA_GRAPHS_DISABLE_STATE, cuda_ops_available};

    pub fn acquire_cuda_graphs_disable(
        state_mutex: &Mutex<(usize, bool)>,
        get_enabled: impl FnOnce() -> bool,
        set_enabled: impl FnOnce(bool),
    ) {
        let mut state = state_mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.0 == 0 {
            let enabled = get_enabled();
            state.1 = enabled;
            if enabled {
                set_enabled(false);
            }
        }
        state.0 = state.0.saturating_add(1);
    }

    pub fn release_cuda_graphs_disable(
        state_mutex: &Mutex<(usize, bool)>,
        set_enabled: impl FnOnce(bool),
    ) {
        let mut state = state_mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.0 = state.0.saturating_sub(1);
        if state.0 == 0 && state.1 {
            state.1 = false;
            set_enabled(true);
        }
    }

    /// RAII guard that temporarily disables MLX CUDA Graph capture for dynamic-shape
    /// prefill passes or dynamic-topology batches and restores the previous state
    /// once the last active guard drops.
    ///
    /// Complete no-op on Metal/CPU. Nested and out-of-order drops are reference-counted.
    pub struct CudaGraphsGuard {
        active: bool,
    }

    impl CudaGraphsGuard {
        pub fn disable_for_prefill() -> Self {
            if !cuda_ops_available() {
                return Self { active: false };
            }
            acquire_cuda_graphs_disable(
                &CUDA_GRAPHS_DISABLE_STATE,
                // SAFETY: FFI helpers catch all C++ exceptions and return false on non-CUDA builds.
                || unsafe { mlx_sys::mlx_cuda_get_use_graphs() },
                |enabled| unsafe {
                    mlx_sys::mlx_cuda_set_use_graphs(enabled);
                },
            );
            Self { active: true }
        }

        /// Disable MLX CUDA Graph capture for dynamic-topology batches (e.g.
        /// multi-lane speculative commit) whose combinatorial graph keys would
        /// otherwise thrash MLX's CUDA graph cache.
        #[allow(dead_code)]
        pub fn disable_for_dynamic_batch() -> Self {
            Self::disable_for_prefill()
        }
    }

    impl Drop for CudaGraphsGuard {
        fn drop(&mut self) {
            if !self.active {
                return;
            }
            release_cuda_graphs_disable(&CUDA_GRAPHS_DISABLE_STATE, |enabled| {
                // SAFETY: FFI helper catches all C++ exceptions.
                unsafe {
                    mlx_sys::mlx_cuda_set_use_graphs(enabled);
                }
            });
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use cuda_graphs_guard::CudaGraphsGuard;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cuda_graphs_guard::{
    CudaGraphsGuard, acquire_cuda_graphs_disable, release_cuda_graphs_disable,
};

mod retained_dense_weight {
    use std::sync::atomic::Ordering;

    use crate::array::MxArray;

    use super::RETAINED_DENSE_BYTES;

    /// RAII handle for a retained BF16 dense prefill weight on CUDA.
    ///
    /// Tracks the total pending + materialized retained dense weight footprint
    /// across all projections via a lock-free `AtomicU64` so lazy multi-layer
    /// prefill graphs cannot overshoot discrete VRAM before the first chunk eval,
    /// while automatically returning the bytes when the weight is cleared or dropped.
    pub struct RetainedDenseWeight {
        pub(super) array: MxArray,
        pub(super) bytes: u64,
    }

    impl RetainedDenseWeight {
        #[inline]
        pub fn array(&self) -> &MxArray {
            &self.array
        }
    }

    impl Drop for RetainedDenseWeight {
        fn drop(&mut self) {
            RETAINED_DENSE_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use retained_dense_weight::RetainedDenseWeight;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use retained_dense_weight::RetainedDenseWeight;

/// Budget-driven admission for retaining a transient BF16 dense prefill weight
/// across chunks/turns on CUDA (prevents OOM on discrete 16-24 GB GPUs while
/// preserving full cross-turn retention on large unified-memory hosts).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn try_retain_dense_prefill_weight(
    array: MxArray,
    weight_bytes: u64,
) -> Option<RetainedDenseWeight> {
    try_retain_dense_prefill_weight_impl(array, weight_bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn try_retain_dense_prefill_weight(
    array: MxArray,
    weight_bytes: u64,
) -> Option<RetainedDenseWeight> {
    try_retain_dense_prefill_weight_impl(array, weight_bytes)
}

fn try_retain_dense_prefill_weight_impl(
    array: MxArray,
    weight_bytes: u64,
) -> Option<RetainedDenseWeight> {
    let c = caps();
    if c.host_gpu != HostGpuBackend::Cuda || weight_bytes == 0 || c.total_device_bytes == 0 {
        return None;
    }
    let total = c.total_device_bytes;
    // Keep comfortable headroom (10% of total, at least 4 GiB on unified or 2 GiB on discrete)
    // beyond the projected live + retained dense footprint.
    let headroom = if c.is_unified_memory {
        (total / 10).max(4 * 1024 * 1024 * 1024)
    } else {
        (total / 8).max(2 * 1024 * 1024 * 1024)
    };
    let budget = total.saturating_sub(headroom);
    if weight_bytes > budget {
        return None;
    }
    let mut active = 0u64;
    let active_ok = unsafe { mlx_sys::mlx_get_active_memory(&mut active) } == 0;
    let active = if active_ok { active } else { 0 };

    // Atomically reserve weight_bytes and roll back if over budget.
    let prev_retained = RETAINED_DENSE_BYTES.fetch_add(weight_bytes, Ordering::AcqRel);
    if prev_retained == 0 {
        RETAINED_BASE_ACTIVE.store(active, Ordering::Release);
    }
    let base = RETAINED_BASE_ACTIVE.load(Ordering::Acquire);
    // Avoid double-counting: before eval(), retained weights are not yet in `active`
    // (so `base + new_retained` bounds projected footprint); after eval(), they are
    // already included in `active` (so `active + weight_bytes` bounds the delta).
    let new_retained = prev_retained.saturating_add(weight_bytes);
    let projected = active
        .saturating_add(weight_bytes)
        .max(base.saturating_add(new_retained));
    if projected > budget {
        RETAINED_DENSE_BYTES.fetch_sub(weight_bytes, Ordering::AcqRel);
        return None;
    }

    // On discrete GPUs, also verify system-wide free VRAM via NVML so we don't
    // crowd out co-resident processes. Skip NVML on unified-memory GPUs where
    // Windows WDDM NVML only reports the tiny dedicated carveout (e.g. 8 GiB on
    // a 128 GiB Spark N1X) and Linux NVML excludes reclaimable page cache.
    if !c.is_unified_memory
        && let Some(free) = query_free_device_memory()
        && free < weight_bytes.saturating_add(headroom / 2)
    {
        RETAINED_DENSE_BYTES.fetch_sub(weight_bytes, Ordering::AcqRel);
        return None;
    }

    Some(RetainedDenseWeight {
        array,
        bytes: weight_bytes,
    })
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn retained_dense_bytes_for_test() -> u64 {
    RETAINED_DENSE_BYTES.load(Ordering::Acquire)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn cuda_graphs_disable_depth_for_test() -> usize {
    CUDA_GRAPHS_DISABLE_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .0
}

#[cfg(test)]
mod tests {
    use super::{
        CUDA_GRAPHS_DISABLE_STATE, CudaGraphsGuard, cuda_cache_clear_threshold_for,
        cuda_ops_available,
    };

    #[test]
    fn cuda_cache_clear_threshold_scales_with_memory_headroom() {
        const GIB: u64 = 1u64 << 30;
        // Tight-VRAM discrete GPUs (< 32 GiB) keep the 1 GiB threshold.
        assert_eq!(cuda_cache_clear_threshold_for(false, 8 * GIB), GIB as f64);
        assert_eq!(cuda_cache_clear_threshold_for(false, 16 * GIB), GIB as f64);
        assert_eq!(cuda_cache_clear_threshold_for(false, 24 * GIB), GIB as f64);
        // High-VRAM discrete GPUs (>= 32 GiB) scale smoothly up to 4 GiB.
        assert_eq!(
            cuda_cache_clear_threshold_for(false, 32 * GIB),
            (2 * GIB) as f64
        );
        assert_eq!(
            cuda_cache_clear_threshold_for(false, 48 * GIB),
            (3 * GIB) as f64
        );
        assert_eq!(
            cuda_cache_clear_threshold_for(false, 80 * GIB),
            (4 * GIB) as f64
        );
        assert_eq!(
            cuda_cache_clear_threshold_for(false, 128 * GIB),
            (4 * GIB) as f64
        );
        // Large unified-memory CUDA hosts (e.g. 128 GiB GB10 / N1X) keep max(total/12, 8 GiB).
        assert_eq!(
            cuda_cache_clear_threshold_for(true, 128 * GIB),
            ((128 * GIB) / 12) as f64
        );
        assert_eq!(
            cuda_cache_clear_threshold_for(true, 64 * GIB),
            (8 * GIB) as f64
        );
    }

    #[test]
    fn cuda_graphs_guard_disable_for_dynamic_batch_restores_state_and_nests() {
        let initial = cuda_ops_available() && unsafe { mlx_sys::mlx_cuda_get_use_graphs() };
        let g1 = CudaGraphsGuard::disable_for_dynamic_batch();
        if cuda_ops_available() {
            assert!(!unsafe { mlx_sys::mlx_cuda_get_use_graphs() });
            assert_eq!(CUDA_GRAPHS_DISABLE_STATE.lock().unwrap().0, 1);
        }
        let g2 = CudaGraphsGuard::disable_for_dynamic_batch();
        let g3 = CudaGraphsGuard::disable_for_prefill();
        if cuda_ops_available() {
            assert!(!unsafe { mlx_sys::mlx_cuda_get_use_graphs() });
            assert_eq!(CUDA_GRAPHS_DISABLE_STATE.lock().unwrap().0, 3);
        }
        // Out-of-order drops keep graphs disabled until the final guard drops.
        drop(g2);
        if cuda_ops_available() {
            assert!(!unsafe { mlx_sys::mlx_cuda_get_use_graphs() });
            assert_eq!(CUDA_GRAPHS_DISABLE_STATE.lock().unwrap().0, 2);
        }
        drop(g1);
        if cuda_ops_available() {
            assert!(!unsafe { mlx_sys::mlx_cuda_get_use_graphs() });
            assert_eq!(CUDA_GRAPHS_DISABLE_STATE.lock().unwrap().0, 1);
        }
        drop(g3);
        if cuda_ops_available() {
            assert_eq!(CUDA_GRAPHS_DISABLE_STATE.lock().unwrap().0, 0);
            assert_eq!(unsafe { mlx_sys::mlx_cuda_get_use_graphs() }, initial);
        }
    }

    #[test]
    fn runtime_capabilities_static_fields_are_consistent() {
        let caps = super::get_runtime_capabilities();
        assert!(
            matches!(caps.backend.as_str(), "metal" | "cuda" | "cpu"),
            "unexpected backend: {}",
            caps.backend
        );
        if let Some(ref version) = caps.mlx_version {
            assert!(!version.is_empty());
        }
        if let Some(ref sha) = caps.git_sha {
            assert!(
                (7..=40).contains(&sha.len())
                    && sha
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "unexpected git_sha: {sha:?}"
            );
        }
        match caps.backend.as_str() {
            "metal" => {
                assert!(caps.metal_nax.is_some());
                assert!(caps.cuda_sm_major.is_none());
                assert!(caps.cuda_sm_minor.is_none());
            }
            "cuda" => {
                assert!(caps.metal_nax.is_none());
                assert!(caps.apple_gpu_gen.is_none());
                assert!(caps.cuda_sm_major.is_some());
                assert!(caps.cuda_sm_minor.is_some());
                assert!(caps.gpu_name.as_deref().is_some_and(|s| !s.is_empty()));
                assert!(caps.gpu_core_count.is_some_and(|c| c > 0));
            }
            "cpu" => {
                assert!(caps.metal_nax.is_none());
                assert!(caps.apple_gpu_gen.is_none());
                assert!(caps.cuda_sm_major.is_none());
                assert!(caps.cuda_sm_minor.is_none());
                assert!(caps.gpu_name.is_none());
                assert!(caps.gpu_core_count.is_none());
            }
            _ => unreachable!(),
        }
        // query_free_device_memory_bytes must not panic and, when Some, is positive.
        if let Some(free) = super::query_free_device_memory_bytes() {
            assert!(free > 0.0);
        }
    }

    mod build_git_sha {
        include!("../build_git_sha.rs");

        #[test]
        fn resolve_git_sha_prefers_explicit_then_checkout_head_then_github_sha() {
            let explicit = "ABCDEF1234567890";
            let head = "112233445566";
            let github = "99887766554433221100aabbccddeeff00112233";

            // 1. Explicit MLX_BUILD_GIT_SHA wins over both checkout_head and GITHUB_SHA.
            assert_eq!(
                resolve_git_sha(Some(explicit), Some(head), Some(github)),
                Some("abcdef1234567890".to_string())
            );
            // Explicit full 40-char override is preserved verbatim (lowercased).
            assert_eq!(
                resolve_git_sha(Some(github), Some(head), None),
                Some(github.to_string())
            );

            // 2. Checked-out git HEAD wins over GITHUB_SHA (e.g. tag-checkout release CI).
            assert_eq!(
                resolve_git_sha(None, Some(head), Some(github)),
                Some("112233445566".to_string())
            );
            // Invalid explicit env falls through to checkout_head.
            assert_eq!(
                resolve_git_sha(Some("not-a-sha!"), Some(head), Some(github)),
                Some("112233445566".to_string())
            );

            // 3. GITHUB_SHA is used only when both explicit and checkout_head are absent/invalid,
            //    and full 40-char SHAs truncate to 12 lowercase hex chars.
            assert_eq!(
                resolve_git_sha(None, None, Some(github)),
                Some("998877665544".to_string())
            );
            assert_eq!(
                resolve_git_sha(Some("short"), Some(""), Some("  AABBCCDDEEFF  ")),
                Some("aabbccddeeff".to_string())
            );
            assert_eq!(resolve_git_sha(None, None, None), None);
            assert_eq!(
                resolve_git_sha(Some("zzzzzzz"), Some("123456"), Some("invalid")),
                None
            );
        }
    }
}
