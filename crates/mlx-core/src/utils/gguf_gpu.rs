//! GPU repack of GGUF raw blocks into the runtime packed arrays, one band of
//! rows at a time, into destination buffers allocated up front
//! (`mlx_gguf_repack.cpp`, kernels in `paged_attn.metallib`). The output bytes
//! equal the CPU loader's: `KQuantRepacker` (then `kquant_tile_rows` for
//! Tiled64) for the K-quants, `load_quantized_tensor` for the affine / MXFP4
//! formats. `Q8_0Bias` additionally derives qwen4_exp's bias bank without
//! changing the ordinary bias-free Q8_0 route.

use crate::array::{DType, MxArray};
use crate::utils::gguf::{GgufTensorInfo, GgufTensorType, symmetric_zero_point};
use napi::bindgen_prelude::*;
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub(crate) use crate::array::alloc::{DstPtrs, OutLayout};

/// Minimum VRAM headroom kept free on discrete CUDA GPUs for KV cache,
/// activations, cuBLAS workspaces, and CUDA graph capture.
const CUDA_BUDGET_MIN_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Interval of reserved bytes between live free-VRAM probes on discrete CUDA.
const CUDA_BUDGET_REFRESH_INTERVAL_BYTES: u64 = 256 * 1024 * 1024;
/// Alignment granularity matching `CudaAllocator::page_size`.
const CUDA_ALLOC_ALIGN_BYTES: u64 = 16 * 1024;

mod cuda_device_budget_vis {
    use std::sync::atomic::{AtomicBool, AtomicU64};

    /// Shared CUDA device-memory budget for one GGUF load.
    ///
    /// - On unified-memory CUDA hosts (e.g. RTX Spark N1X 128 GB), `unlimited` is
    ///   `true` and every reservation succeeds with zero NVML/CUDA query overhead.
    /// - On discrete CUDA GPUs, reserves `max(total / 8, 2 GiB)` clamped at
    ///   `total / 2` for inference headroom, shrinks against co-resident VRAM
    ///   usage via live free-memory probes, and denies allocations that would eat
    ///   into the reserve so callers fall back cleanly to host-backed storage.
    /// - On non-CUDA hosts (Metal / CPU), starts exhausted as a zero-cost no-op.
    pub struct CudaDeviceBudget {
        pub(super) unlimited: bool,
        pub(super) probe_live_memory: bool,
        pub(super) reserve_bytes: u64,
        pub(super) total_cap_bytes: u64,
        pub(super) remaining_bytes: AtomicU64,
        pub(super) bytes_since_refresh: AtomicU64,
        pub(super) exhausted: AtomicBool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use cuda_device_budget_vis::CudaDeviceBudget;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cuda_device_budget_vis::CudaDeviceBudget;

impl CudaDeviceBudget {
    pub fn for_current_device() -> Self {
        if !crate::accelerator::cuda_ops_available() {
            return Self {
                unlimited: false,
                probe_live_memory: false,
                reserve_bytes: 0,
                total_cap_bytes: 0,
                remaining_bytes: AtomicU64::new(0),
                bytes_since_refresh: AtomicU64::new(0),
                exhausted: AtomicBool::new(true),
            };
        }
        let caps = crate::accelerator::caps();
        if caps.is_unified_memory {
            return Self::from_limits(caps.total_device_bytes, None, true, false);
        }
        if caps.total_device_bytes == 0 {
            return Self::from_limits(0, None, false, false);
        }
        // Flush leftover MLX pool memory from a prior unloaded model so the
        // initial free-VRAM probe reflects true available device memory.
        if crate::array::memory::cache_memory_bytes() > 0 {
            crate::array::clear_cache();
        }
        let free = crate::accelerator::query_free_device_memory();
        Self::from_limits(caps.total_device_bytes, free, false, true)
    }

    fn from_limits(
        total: u64,
        free: Option<u64>,
        is_unified: bool,
        probe_live_memory: bool,
    ) -> Self {
        if is_unified {
            return Self {
                unlimited: true,
                probe_live_memory: false,
                reserve_bytes: 0,
                total_cap_bytes: u64::MAX,
                remaining_bytes: AtomicU64::new(u64::MAX),
                bytes_since_refresh: AtomicU64::new(0),
                exhausted: AtomicBool::new(false),
            };
        }
        if total == 0 {
            return Self {
                unlimited: false,
                probe_live_memory: false,
                reserve_bytes: 0,
                total_cap_bytes: 0,
                remaining_bytes: AtomicU64::new(0),
                bytes_since_refresh: AtomicU64::new(0),
                exhausted: AtomicBool::new(true),
            };
        }
        let reserve = (total / 8)
            .max(CUDA_BUDGET_MIN_RESERVE_BYTES)
            .min(total / 2);
        let total_cap = total.saturating_sub(reserve);
        let initial_remaining = total_cap.min(free.unwrap_or(total).saturating_sub(reserve));
        Self {
            unlimited: false,
            probe_live_memory,
            reserve_bytes: reserve,
            total_cap_bytes: total_cap,
            remaining_bytes: AtomicU64::new(initial_remaining),
            bytes_since_refresh: AtomicU64::new(0),
            exhausted: AtomicBool::new(initial_remaining == 0),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_unlimited(&self) -> bool {
        self.unlimited
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_unlimited(&self) -> bool {
        self.unlimited
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn align_bytes(bytes: u64) -> Option<u64> {
        Self::align_bytes_inner(bytes)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn align_bytes(bytes: u64) -> Option<u64> {
        Self::align_bytes_inner(bytes)
    }

    fn align_bytes_inner(bytes: u64) -> Option<u64> {
        if bytes == 0 {
            Some(0)
        } else {
            bytes.checked_next_multiple_of(CUDA_ALLOC_ALIGN_BYTES)
        }
    }

    pub(crate) fn can_fit(&self, bytes: u64) -> bool {
        if bytes == 0 || self.unlimited {
            return true;
        }
        if self.exhausted.load(Ordering::Acquire) {
            return false;
        }
        let Some(needed) = Self::align_bytes(bytes) else {
            return false;
        };
        self.remaining_bytes.load(Ordering::Acquire) >= needed
    }

    pub fn is_exhausted(&self) -> bool {
        !self.unlimited
            && (self.exhausted.load(Ordering::Acquire)
                || self.remaining_bytes.load(Ordering::Acquire) == 0)
    }

    pub fn try_reserve(&self, bytes: u64) -> bool {
        if bytes == 0 || self.unlimited {
            return true;
        }
        if self.exhausted.load(Ordering::Acquire) {
            return false;
        }
        let Some(needed) = bytes.checked_next_multiple_of(CUDA_ALLOC_ALIGN_BYTES) else {
            return false;
        };

        if self.probe_live_memory {
            let prev = self.bytes_since_refresh.load(Ordering::Relaxed);
            if (prev >= CUDA_BUDGET_REFRESH_INTERVAL_BYTES
                || (prev > 0 && prev.saturating_add(needed) >= CUDA_BUDGET_REFRESH_INTERVAL_BYTES))
                && self
                    .bytes_since_refresh
                    .compare_exchange(prev, 0, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                self.refresh_from_free();
            }
        }

        let mut cur = self.remaining_bytes.load(Ordering::Acquire);
        loop {
            if cur < needed {
                return false;
            }
            match self.remaining_bytes.compare_exchange_weak(
                cur,
                cur - needed,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if self.probe_live_memory {
                        self.bytes_since_refresh
                            .fetch_add(needed, Ordering::Relaxed);
                    }
                    return true;
                }
                Err(observed) => cur = observed,
            }
        }
    }

    pub fn release(&self, bytes: u64) {
        if self.unlimited || bytes == 0 || self.exhausted.load(Ordering::Acquire) {
            return;
        }
        let Some(aligned) = bytes.checked_next_multiple_of(CUDA_ALLOC_ALIGN_BYTES) else {
            return;
        };
        let mut cur = self.remaining_bytes.load(Ordering::Acquire);
        loop {
            if self.exhausted.load(Ordering::Acquire) {
                return;
            }
            let next = cur.saturating_add(aligned).min(self.total_cap_bytes);
            match self.remaining_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    pub(crate) fn refresh_from_free(&self) {
        if self.unlimited || !self.probe_live_memory || self.exhausted.load(Ordering::Acquire) {
            return;
        }
        self.bytes_since_refresh.store(0, Ordering::Relaxed);
        let Some(mut free) = crate::accelerator::query_free_device_memory() else {
            return;
        };
        let cur_remaining = self.remaining_bytes.load(Ordering::Acquire);
        if free.saturating_sub(self.reserve_bytes) < cur_remaining
            && crate::array::memory::cache_memory_bytes() > 0
        {
            crate::array::clear_cache();
            if let Some(refreshed) = crate::accelerator::query_free_device_memory() {
                free = refreshed;
            }
        }
        self.apply_live_free(free);
    }

    fn apply_live_free(&self, live_free: u64) {
        if self.unlimited || self.exhausted.load(Ordering::Acquire) {
            return;
        }
        let live_headroom = live_free
            .saturating_sub(self.reserve_bytes)
            .min(self.total_cap_bytes);
        let mut cur = self.remaining_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.min(live_headroom);
            if next == cur {
                break;
            }
            match self.remaining_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    pub fn mark_exhausted(&self) {
        if !self.unlimited {
            self.exhausted.store(true, Ordering::Release);
            self.remaining_bytes.store(0, Ordering::Release);
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub fn from_limits_for_test(total: u64, free: Option<u64>, is_unified: bool) -> Self {
        Self::from_limits(total, free, is_unified, false)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub fn apply_live_free_for_test(&self, live_free: u64) {
        self.apply_live_free(live_free);
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.remaining_bytes.load(Ordering::Acquire)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub fn reserve_bytes(&self) -> u64 {
        self.reserve_bytes
    }
}

/// GGUF types with a GPU repack kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuRepackKind {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Q3K,
    Iq4Nl,
    Iq3S,
    Q8_0,
    Mxfp4,
    Nvfp4,
    Q4_0,
    Q5_1,
    /// Q8_0 with qwen4_exp's materialized `-128 * d` bias bank.
    Q8_0Bias,
}

impl GpuRepackKind {
    pub(crate) fn gguf_type(self) -> GgufTensorType {
        match self {
            Self::Q4K => GgufTensorType::Q4K,
            Self::Q5K => GgufTensorType::Q5K,
            Self::Q6K => GgufTensorType::Q6K,
            Self::Iq4Xs => GgufTensorType::IQ4XS,
            Self::Q3K => GgufTensorType::Q3K,
            Self::Iq4Nl => GgufTensorType::IQ4NL,
            Self::Iq3S => GgufTensorType::IQ3S,
            Self::Q8_0 => GgufTensorType::Q8_0,
            Self::Mxfp4 => GgufTensorType::MXFP4,
            Self::Nvfp4 => GgufTensorType::NVFP4,
            Self::Q4_0 => GgufTensorType::Q4_0,
            Self::Q5_1 => GgufTensorType::Q5_1,
            Self::Q8_0Bias => GgufTensorType::Q8_0,
        }
    }

    /// Affine, MXFP4 and NVFP4 formats are row-major only. `Q8_0Bias` is explicit:
    /// the ordinary importer keeps its bias-free Q8_0 route.
    pub(crate) fn is_kquant(self) -> bool {
        !matches!(
            self,
            Self::Q4_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_0Bias | Self::Mxfp4 | Self::Nvfp4
        )
    }

    fn has_biases(self) -> bool {
        self.is_kquant() || matches!(self, Self::Q5_1 | Self::Q8_0Bias)
    }
}

/// Metal (`paged_attn.metallib`) or CUDA (`gguf_repack.cu.inc`) GPU repack
/// is available on this host.
pub fn gpu_repack_available() -> bool {
    // SAFETY: nullary predicates that catch internally.
    unsafe {
        (mlx_sys::mlx_metal_is_available() || mlx_sys::mlx_cuda_is_available())
            && mlx_sys::mlx_gguf_repack_available()
    }
}

/// Whether the active GPU backend implements a repack kernel for `kind`.
/// Metal supports all 13 kinds; CUDA implements `Q4K`, `Q5K`, `Q6K`, `Q5_1`,
/// `Q8_0`, `Q8_0Bias`, and `Nvfp4`, and falls back to CPU for others.
pub(crate) fn gpu_repack_supports_kind(kind: GpuRepackKind) -> bool {
    if crate::accelerator::host_has_metal() {
        true
    } else if crate::accelerator::host_has_cuda() {
        matches!(
            kind,
            GpuRepackKind::Q4K
                | GpuRepackKind::Q5K
                | GpuRepackKind::Q6K
                | GpuRepackKind::Q5_1
                | GpuRepackKind::Q8_0
                | GpuRepackKind::Q8_0Bias
                | GpuRepackKind::Nvfp4
        )
    } else {
        false
    }
}

pub(crate) fn gpu_kind_for(t: GgufTensorType) -> Option<GpuRepackKind> {
    let kind = match t {
        GgufTensorType::Q4K => Some(GpuRepackKind::Q4K),
        GgufTensorType::Q5K => Some(GpuRepackKind::Q5K),
        GgufTensorType::Q6K => Some(GpuRepackKind::Q6K),
        GgufTensorType::IQ4XS => Some(GpuRepackKind::Iq4Xs),
        GgufTensorType::Q3K => Some(GpuRepackKind::Q3K),
        GgufTensorType::IQ4NL => Some(GpuRepackKind::Iq4Nl),
        GgufTensorType::IQ3S => Some(GpuRepackKind::Iq3S),
        GgufTensorType::Q8_0 => Some(GpuRepackKind::Q8_0),
        GgufTensorType::MXFP4 => Some(GpuRepackKind::Mxfp4),
        GgufTensorType::NVFP4 => Some(GpuRepackKind::Nvfp4),
        GgufTensorType::Q4_0 => Some(GpuRepackKind::Q4_0),
        GgufTensorType::Q5_1 => Some(GpuRepackKind::Q5_1),
        _ => None,
    };
    if crate::accelerator::host_has_cuda() && !crate::accelerator::host_has_metal() {
        kind.filter(|&k| gpu_repack_supports_kind(k))
    } else {
        kind
    }
}

/// A band's staging byte offset must be a multiple of this. The 32-value
/// affine kernels align word loads down and use 16-bit scale/tail loads, so
/// 2 bytes suffice.
pub(crate) fn band_offset_rule(kind: GpuRepackKind) -> usize {
    match kind {
        GpuRepackKind::Q4K | GpuRepackKind::Q5K => 16,
        GpuRepackKind::Iq4Xs => 8,
        GpuRepackKind::Nvfp4 => 4,
        GpuRepackKind::Q6K
        | GpuRepackKind::Q3K
        | GpuRepackKind::Iq4Nl
        | GpuRepackKind::Iq3S
        | GpuRepackKind::Q8_0
        | GpuRepackKind::Q8_0Bias
        | GpuRepackKind::Q4_0
        | GpuRepackKind::Q5_1 => 2,
        GpuRepackKind::Mxfp4 => 1,
    }
}

/// Kernel id of `mlx_gguf_repack.cpp`'s table.
fn kernel_id(kind: GpuRepackKind, layout: OutLayout) -> Result<i32> {
    let tiled = layout == OutLayout::Tiled64;
    let base = match kind {
        GpuRepackKind::Q4K => 0,
        GpuRepackKind::Q5K => 2,
        GpuRepackKind::Q6K => 4,
        GpuRepackKind::Iq4Xs => 6,
        GpuRepackKind::Q3K => 8,
        GpuRepackKind::Iq4Nl => 10,
        GpuRepackKind::Iq3S => 12,
        GpuRepackKind::Q4_0
        | GpuRepackKind::Q5_1
        | GpuRepackKind::Q8_0
        | GpuRepackKind::Q8_0Bias
        | GpuRepackKind::Mxfp4
        | GpuRepackKind::Nvfp4
            if tiled =>
        {
            return Err(Error::from_reason(format!(
                "{kind:?} has no Tiled64 repack kernel"
            )));
        }
        GpuRepackKind::Q8_0 => return Ok(14),
        GpuRepackKind::Mxfp4 => return Ok(15),
        GpuRepackKind::Q4_0 => return Ok(16),
        GpuRepackKind::Q5_1 => return Ok(17),
        GpuRepackKind::Q8_0Bias => return Ok(18),
        GpuRepackKind::Nvfp4 => return Ok(19),
    };
    Ok(base + i32::from(tiled))
}

mod repack_dst_vis {
    use crate::array::MxArray;

    /// One tensor's destination arrays.
    pub struct RepackDst {
        pub weight: MxArray,
        pub scales: Option<MxArray>,
        pub biases: Option<MxArray>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use repack_dst_vis::RepackDst;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use repack_dst_vis::RepackDst;

mod gpu_dst_meta_vis {
    use super::OutLayout;

    /// Geometry of a GPU-repacked tensor's destination arrays (without exposing
    /// CPU-writable host pointers).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[allow(dead_code)]
    pub struct GpuDstMeta {
        pub rows: usize,
        pub k: usize,
        pub layout: OutLayout,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use gpu_dst_meta_vis::GpuDstMeta;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gpu_dst_meta_vis::GpuDstMeta;

/// Destination columns of one row of `k` values, and the `.scales` dtype.
struct DstCols {
    weight: usize,
    scales: usize,
    scales_dtype: DType,
    biases: Option<usize>,
}

struct ValidatedDst {
    shape: Vec<i64>,
    cols: DstCols,
    meta: GpuDstMeta,
}

impl ValidatedDst {
    fn row_shape(&self, cols: usize) -> Vec<i64> {
        let mut s = self.shape.clone();
        if let Some(last) = s.last_mut() {
            *last = cols as i64;
        }
        s
    }
}

fn validate_kind(t: &GgufTensorInfo, kind: GpuRepackKind) -> Result<()> {
    if t.tensor_type != kind.gguf_type() {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' of type {} cannot use {kind:?} repack",
            t.name,
            t.tensor_type.name()
        )));
    }
    Ok(())
}

fn validate_dst(t: &GgufTensorInfo, layout: OutLayout, q8_bias_bank: bool) -> Result<ValidatedDst> {
    let ty = t.tensor_type;
    let block = ty.block_size();
    let shape = t.mlx_shape();
    let k = shape.last().copied().unwrap_or(0);
    if k <= 0 || !(k as usize).is_multiple_of(block) {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' has last dimension {k}; expected a positive multiple of {block}",
            t.name
        )));
    }
    let k = k as usize;
    let mut cols = dst_cols(ty, k).ok_or_else(|| {
        Error::from_reason(format!(
            "no packed destination contract for GGUF tensor '{}' of type {}",
            t.name,
            ty.name()
        ))
    })?;
    if q8_bias_bank {
        cols.biases = Some(k / ty.block_size());
    }
    let rows = usize::try_from(t.num_elements()?).map_err(|_| {
        Error::from_reason(format!(
            "GGUF tensor '{}' element count exceeds usize",
            t.name
        ))
    })? / k;
    if layout == OutLayout::Tiled64
        && (ty.k_quant_format().is_none()
            || shape.len() != 2
            || !rows.is_multiple_of(64)
            || !k.is_multiple_of(256))
    {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' of type {} shape {shape:?} cannot be Tiled64",
            t.name,
            ty.name()
        )));
    }
    Ok(ValidatedDst {
        shape,
        cols,
        meta: GpuDstMeta { rows, k, layout },
    })
}

/// The loader's destination geometry for `t` with row length `k`: the
/// K-quant contract (`load_kquant_repack`), or `load_quantized_tensor`'s for
/// Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / MXFP4. `None` for other types.
fn dst_cols(t: GgufTensorType, k: usize) -> Option<DstCols> {
    if let Some(format) = t.k_quant_format() {
        return Some(DstCols {
            weight: format.weight_cols(k),
            scales: format.scales_cols(k),
            scales_dtype: if format.scales_are_signed() {
                DType::Int8
            } else {
                DType::Uint8
            },
            biases: Some(format.biases_cols(k)),
        });
    }
    let (words_per_block, scales_per_block) = match t {
        GgufTensorType::Q4_0 | GgufTensorType::Q4_1 | GgufTensorType::MXFP4 => (4, 1),
        GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (5, 1),
        GgufTensorType::Q8_0 => (8, 1),
        GgufTensorType::NVFP4 => (8, 4),
        _ => return None,
    };
    let blocks = k / t.block_size();
    let u8_scales = matches!(t, GgufTensorType::MXFP4 | GgufTensorType::NVFP4);
    Some(DstCols {
        weight: blocks * words_per_block,
        scales: blocks * scales_per_block,
        scales_dtype: if u8_scales {
            DType::Uint8
        } else {
            DType::Float16
        },
        biases: (symmetric_zero_point(t).is_none() && !u8_scales).then_some(blocks),
    })
}

fn shape_bytes(shape: &[i64], dtype: DType) -> Option<u64> {
    let mut numel = 1u64;
    for &d in shape {
        let d = u64::try_from(d).ok()?;
        numel = numel.checked_mul(d)?;
    }
    numel.checked_mul(dtype.byte_size() as u64)
}

impl RepackDst {
    /// Uninitialized arrays with the loader's shapes and dtypes for `t`: the
    /// GGUF shape with the last dimension replaced by the weight / scales /
    /// biases columns (`load_kquant_repack`, `load_quantized_tensor`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn alloc(t: &GgufTensorInfo, layout: OutLayout) -> Result<(RepackDst, DstPtrs)> {
        Self::alloc_inner(t, layout, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn alloc(t: &GgufTensorInfo, layout: OutLayout) -> Result<(RepackDst, DstPtrs)> {
        Self::alloc_inner(t, layout, false)
    }

    /// Destination for an explicit GPU route. Only `Q8_0Bias` differs from
    /// the ordinary loader: it adds qwen4_exp's derived bias bank.
    pub(crate) fn alloc_for_kind(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
    ) -> Result<(RepackDst, DstPtrs)> {
        validate_kind(t, kind)?;
        Self::alloc_inner(t, layout, kind == GpuRepackKind::Q8_0Bias)
    }

    /// Device-resident destination for an explicit GPU repack route using a
    /// fresh `CudaDeviceBudget` for the current host.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn alloc_gpu_for_kind(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
    ) -> Result<(RepackDst, GpuDstMeta)> {
        let budget = CudaDeviceBudget::for_current_device();
        Self::alloc_gpu_for_kind_with_budget(t, kind, layout, &budget)
    }

    /// Device-resident destination for an explicit GPU repack route, bounded by
    /// `budget`. On CUDA, reserves `weight + scales + biases` bytes atomically
    /// and allocates all arrays directly in GPU device memory (`device == 0`);
    /// when `budget` denies the reservation, an allocation unexpectedly fails
    /// with OOM, or on non-CUDA hosts, falls back cleanly to host-backed
    /// `MxArray::alloc_uninit` for all arrays together.
    pub(crate) fn alloc_gpu_for_kind_with_budget(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
        budget: &CudaDeviceBudget,
    ) -> Result<(RepackDst, GpuDstMeta)> {
        validate_kind(t, kind)?;
        let spec = validate_dst(t, layout, kind == GpuRepackKind::Q8_0Bias)?;
        let w_shape = spec.row_shape(spec.cols.weight);
        let s_shape = spec.row_shape(spec.cols.scales);
        let b_shape = spec.cols.biases.map(|c| spec.row_shape(c));

        if crate::accelerator::cuda_ops_available() {
            let total_bytes = shape_bytes(&w_shape, DType::Uint32)
                .and_then(|w| w.checked_add(shape_bytes(&s_shape, spec.cols.scales_dtype)?))
                .and_then(|ws| match b_shape.as_deref() {
                    Some(bs) => ws.checked_add(shape_bytes(bs, DType::Float16)?),
                    None => Some(ws),
                });
            if let Some(total_bytes) = total_bytes
                && budget.try_reserve(total_bytes)
            {
                let mut specs: Vec<(&[i64], DType)> = Vec::with_capacity(3);
                specs.push((&w_shape, DType::Uint32));
                specs.push((&s_shape, spec.cols.scales_dtype));
                if let Some(bs) = b_shape.as_deref() {
                    specs.push((bs, DType::Float16));
                }
                match MxArray::alloc_gpu_uninit_batch(&specs) {
                    Ok(Some(arrays)) => {
                        let has_biases = b_shape.is_some();
                        let mut iter = arrays.into_iter();
                        let weight = iter.next();
                        let scales = iter.next();
                        let biases = if has_biases { iter.next() } else { None };
                        if let (Some(weight), Some(scales)) = (weight, scales)
                            && (!has_biases || biases.is_some())
                        {
                            return Ok((
                                RepackDst {
                                    weight,
                                    scales: Some(scales),
                                    biases,
                                },
                                spec.meta,
                            ));
                        }
                        budget.release(total_bytes);
                    }
                    Ok(None) => {
                        budget.mark_exhausted();
                    }
                    Err(err) => {
                        budget.release(total_bytes);
                        return Err(err);
                    }
                }
            }
        }

        let (dst, _) = Self::alloc_host_from_spec(&spec)?;
        Ok((dst, spec.meta))
    }

    /// Batched device-resident destination allocation for multiple GPU-repacked
    /// tensors in one GGUF window. Reserves budget for every fitting tensor and
    /// issues **ONE** `MxArray::alloc_gpu_uninit_batch` call (one stream sync)
    /// across the whole window instead of one per tensor; falls back cleanly to
    /// per-tensor allocation on combined OOM or host allocation when budget is
    /// exhausted or on non-CUDA hosts.
    pub(crate) fn alloc_gpu_batch_with_budget(
        items: &[(&GgufTensorInfo, GpuRepackKind, OutLayout)],
        budget: &CudaDeviceBudget,
    ) -> Result<Vec<(RepackDst, GpuDstMeta)>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            let (t, kind, layout) = items[0];
            return Ok(vec![Self::alloc_gpu_for_kind_with_budget(
                t, kind, layout, budget,
            )?]);
        }

        struct PreparedItem {
            spec: ValidatedDst,
            w_shape: Vec<i64>,
            s_shape: Vec<i64>,
            b_shape: Option<Vec<i64>>,
            total_bytes: Option<u64>,
        }

        let mut prepared = Vec::with_capacity(items.len());
        for &(t, kind, layout) in items {
            validate_kind(t, kind)?;
            let spec = validate_dst(t, layout, kind == GpuRepackKind::Q8_0Bias)?;
            let w_shape = spec.row_shape(spec.cols.weight);
            let s_shape = spec.row_shape(spec.cols.scales);
            let b_shape = spec.cols.biases.map(|c| spec.row_shape(c));
            let total_bytes = shape_bytes(&w_shape, DType::Uint32)
                .and_then(|w| w.checked_add(shape_bytes(&s_shape, spec.cols.scales_dtype)?))
                .and_then(|ws| match b_shape.as_deref() {
                    Some(bs) => ws.checked_add(shape_bytes(bs, DType::Float16)?),
                    None => Some(ws),
                });
            prepared.push(PreparedItem {
                spec,
                w_shape,
                s_shape,
                b_shape,
                total_bytes,
            });
        }

        let mut results: Vec<Option<(RepackDst, GpuDstMeta)>> =
            (0..prepared.len()).map(|_| None).collect();

        if crate::accelerator::cuda_ops_available() && !budget.is_exhausted() {
            let mut gpu_reserved: Vec<(usize, u64, bool)> = Vec::with_capacity(prepared.len());
            let mut specs: Vec<(&[i64], DType)> = Vec::with_capacity(prepared.len() * 3);
            for (idx, item) in prepared.iter().enumerate() {
                if let Some(total_bytes) = item.total_bytes
                    && budget.try_reserve(total_bytes)
                {
                    specs.push((&item.w_shape, DType::Uint32));
                    specs.push((&item.s_shape, item.spec.cols.scales_dtype));
                    let has_biases = if let Some(bs) = item.b_shape.as_deref() {
                        specs.push((bs, DType::Float16));
                        true
                    } else {
                        false
                    };
                    gpu_reserved.push((idx, total_bytes, has_biases));
                }
            }

            if !specs.is_empty() {
                match MxArray::alloc_gpu_uninit_batch(&specs) {
                    Ok(Some(arrays)) => {
                        let mut iter = arrays.into_iter();
                        for &(idx, total_bytes, has_biases) in &gpu_reserved {
                            let weight = iter.next();
                            let scales = iter.next();
                            let biases = if has_biases { iter.next() } else { None };
                            if let (Some(weight), Some(scales)) = (weight, scales)
                                && (!has_biases || biases.is_some())
                            {
                                results[idx] = Some((
                                    RepackDst {
                                        weight,
                                        scales: Some(scales),
                                        biases,
                                    },
                                    prepared[idx].spec.meta,
                                ));
                            } else {
                                budget.release(total_bytes);
                            }
                        }
                    }
                    Ok(None) => {
                        // Combined batch unexpectedly OOM'd: release all batch
                        // reservations and fall back per-item so tensors that
                        // do fit still land on GPU cleanly.
                        for &(_, total_bytes, _) in &gpu_reserved {
                            budget.release(total_bytes);
                        }
                        let mut fallback = Vec::with_capacity(items.len());
                        for &(t, kind, layout) in items {
                            fallback.push(Self::alloc_gpu_for_kind_with_budget(
                                t, kind, layout, budget,
                            )?);
                        }
                        return Ok(fallback);
                    }
                    Err(err) => {
                        for &(_, total_bytes, _) in &gpu_reserved {
                            budget.release(total_bytes);
                        }
                        return Err(err);
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(prepared.len());
        for (slot, item) in results.into_iter().zip(prepared.iter()) {
            match slot {
                Some(pair) => out.push(pair),
                None => {
                    let (dst, _) = Self::alloc_host_from_spec(&item.spec)?;
                    out.push((dst, item.spec.meta));
                }
            }
        }
        Ok(out)
    }

    fn alloc_inner(
        t: &GgufTensorInfo,
        layout: OutLayout,
        q8_bias_bank: bool,
    ) -> Result<(RepackDst, DstPtrs)> {
        let spec = validate_dst(t, layout, q8_bias_bank)?;
        Self::alloc_host_from_spec(&spec)
    }

    fn alloc_host_from_spec(spec: &ValidatedDst) -> Result<(RepackDst, DstPtrs)> {
        let (weight, wp, _) =
            MxArray::alloc_uninit(&spec.row_shape(spec.cols.weight), DType::Uint32)?;
        let (scales, sp, _) =
            MxArray::alloc_uninit(&spec.row_shape(spec.cols.scales), spec.cols.scales_dtype)?;
        let (biases, bp) = match spec.cols.biases {
            Some(c) => {
                let (b, bp, _) = MxArray::alloc_uninit(&spec.row_shape(c), DType::Float16)?;
                (Some(b), Some(bp))
            }
            None => (None, None),
        };
        Ok((
            RepackDst {
                weight,
                scales: Some(scales),
                biases,
            },
            DstPtrs {
                weight: wp,
                scales: Some(sp),
                biases: bp,
                rows: spec.meta.rows,
                k: spec.meta.k,
                layout: spec.meta.layout,
            },
        ))
    }
}

/// Repack rows `[row0, row0 + rows)` of a tensor of row length `k` whose GGUF
/// blocks sit in `staging` (uint8) from byte `src_offset`. Returns the lazy
/// arrays that share `dst`'s buffers; pass them as `dst` of the next band of
/// the same tensor. Encoded on the GPU stream; nothing runs until an eval.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_repack_band(
    staging: &MxArray,
    src_offset: u64,
    kind: GpuRepackKind,
    layout: OutLayout,
    k: u32,
    row0: u32,
    rows: u32,
    dst: RepackDst,
) -> Result<RepackDst> {
    let kernel = kernel_id(kind, layout)?;
    let scales = dst
        .scales
        .as_ref()
        .ok_or_else(|| Error::from_reason(format!("{kind:?} repack needs a scales array")))?;
    let biases = match (kind.has_biases(), dst.biases.as_ref()) {
        (true, Some(b)) => b.as_raw_ptr(),
        (false, None) => std::ptr::null_mut(),
        (true, None) => {
            return Err(Error::from_reason(format!(
                "{kind:?} repack needs a biases array"
            )));
        }
        (false, Some(_)) => {
            return Err(Error::from_reason(format!(
                "{kind:?} repack has no biases array"
            )));
        }
    };
    let mut err = [0 as c_char; 1024];
    let mut out_w = std::ptr::null_mut();
    let mut out_s = std::ptr::null_mut();
    let mut out_b = std::ptr::null_mut();
    // SAFETY: every handle is a live array (`biases` may be null for the
    // kinds without one); the out-pointers and `err` are writable for the
    // call.
    let rc = unsafe {
        mlx_sys::mlx_gguf_repack_band(
            staging.as_raw_ptr(),
            src_offset,
            kernel,
            k,
            row0,
            rows,
            dst.weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases,
            &mut out_w,
            &mut out_s,
            &mut out_b,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if rc != 0 {
        // SAFETY: the callee always leaves a NUL-terminated message in `err`.
        let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(Error::from_reason(msg));
    }
    Ok(RepackDst {
        weight: MxArray::from_handle(out_w, "gguf_repack_band weight")?,
        scales: Some(MxArray::from_handle(out_s, "gguf_repack_band scales")?),
        biases: if kind.has_biases() {
            Some(MxArray::from_handle(out_b, "gguf_repack_band biases")?)
        } else {
            None
        },
    })
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use super::*;

    pub struct TestRepackDst {
        pub weight: MxArray,
        pub scales: Option<MxArray>,
        pub biases: Option<MxArray>,
    }

    impl From<RepackDst> for TestRepackDst {
        fn from(dst: RepackDst) -> Self {
            Self {
                weight: dst.weight,
                scales: dst.scales,
                biases: dst.biases,
            }
        }
    }

    impl From<TestRepackDst> for RepackDst {
        fn from(dst: TestRepackDst) -> Self {
            Self {
                weight: dst.weight,
                scales: dst.scales,
                biases: dst.biases,
            }
        }
    }

    pub fn gpu_repack_supports_kind(kind: GpuRepackKind) -> bool {
        super::gpu_repack_supports_kind(kind)
    }

    pub fn gguf_type(kind: GpuRepackKind) -> GgufTensorType {
        kind.gguf_type()
    }

    pub fn k_quant_format(kind: GpuRepackKind) -> Option<crate::utils::gguf_kquant::KQuantFormat> {
        kind.gguf_type().k_quant_format()
    }

    pub fn gpu_kind_for(t: GgufTensorType) -> Option<GpuRepackKind> {
        super::gpu_kind_for(t)
    }

    pub fn band_offset_rule(kind: GpuRepackKind) -> usize {
        super::band_offset_rule(kind)
    }

    pub fn alloc_for_kind(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
    ) -> Result<TestRepackDst> {
        RepackDst::alloc_for_kind(t, kind, layout).map(|(dst, _)| dst.into())
    }

    pub fn gpu_repack_band(
        staging: &MxArray,
        staging_byte_offset: u64,
        kind: GpuRepackKind,
        layout: OutLayout,
        k: u32,
        row0: u32,
        band_rows: u32,
        dst: TestRepackDst,
    ) -> Result<TestRepackDst> {
        super::gpu_repack_band(
            staging,
            staging_byte_offset,
            kind,
            layout,
            k,
            row0,
            band_rows,
            dst.into(),
        )
        .map(Into::into)
    }

    pub use super::{CudaDeviceBudget, GpuDstMeta, RepackDst};

    pub const CUDA_ALLOC_ALIGN_BYTES: u64 = super::CUDA_ALLOC_ALIGN_BYTES;
    pub const ALL_KINDS: [GpuRepackKind; 13] = super::ALL_KINDS;

    pub fn row_bytes(kind: GpuRepackKind, k: usize) -> usize {
        super::row_bytes(kind, k)
    }

    pub fn is_kquant(kind: GpuRepackKind) -> bool {
        kind.is_kquant()
    }

    pub fn kernel_id(kind: GpuRepackKind, layout: OutLayout) -> Result<i32> {
        super::kernel_id(kind, layout)
    }

    pub fn dst_weight_cols(t: GgufTensorType, k: usize) -> Option<usize> {
        super::dst_cols(t, k).map(|c| c.weight)
    }

    pub fn alloc_for_kind_raw(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
    ) -> Result<(RepackDst, DstPtrs)> {
        RepackDst::alloc_for_kind(t, kind, layout)
    }

    pub fn alloc_gpu_for_kind(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
    ) -> Result<(RepackDst, GpuDstMeta)> {
        RepackDst::alloc_gpu_for_kind(t, kind, layout)
    }

    pub fn alloc_gpu_for_kind_with_budget(
        t: &GgufTensorInfo,
        kind: GpuRepackKind,
        layout: OutLayout,
        budget: &CudaDeviceBudget,
    ) -> Result<(RepackDst, GpuDstMeta)> {
        RepackDst::alloc_gpu_for_kind_with_budget(t, kind, layout, budget)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_repack_band_raw(
        staging: &MxArray,
        src_offset: u64,
        kind: GpuRepackKind,
        layout: OutLayout,
        k: u32,
        row0: u32,
        rows: u32,
        dst: RepackDst,
    ) -> Result<RepackDst> {
        super::gpu_repack_band(staging, src_offset, kind, layout, k, row0, rows, dst)
    }

    pub fn load_quantized_tensor(
        reader: &mut (impl std::io::Read + std::io::Seek),
        gguf: &crate::utils::gguf::GgufFile,
        tensor: &GgufTensorInfo,
    ) -> Result<Vec<(String, MxArray)>> {
        crate::utils::gguf::load_quantized_tensor(reader, gguf, tensor)
    }
}

/// Every GPU kind.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
const ALL_KINDS: [GpuRepackKind; 13] = [
    GpuRepackKind::Q4K,
    GpuRepackKind::Q5K,
    GpuRepackKind::Q6K,
    GpuRepackKind::Iq4Xs,
    GpuRepackKind::Q3K,
    GpuRepackKind::Iq4Nl,
    GpuRepackKind::Iq3S,
    GpuRepackKind::Q8_0,
    GpuRepackKind::Mxfp4,
    GpuRepackKind::Nvfp4,
    GpuRepackKind::Q4_0,
    GpuRepackKind::Q5_1,
    GpuRepackKind::Q8_0Bias,
];

/// GGUF bytes of one row of `k` values.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
fn row_bytes(kind: GpuRepackKind, k: usize) -> usize {
    let t = kind.gguf_type();
    k / t.block_size() * t.type_size()
}
