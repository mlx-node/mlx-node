//! Bounded, positional SSD reads. Descriptors never create MLX arrays. Only
//! selected expert matrices and embedding rows are read on cache misses.
//! Admitted hot banks can be prepared once; PLE stays row-addressable. Routed
//! GGUF experts fill anonymous banks directly from the source checkpoint.
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(any(unix, windows))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use napi::{Error, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::live::{Fallback, Live};
use super::row_fetch::Fetcher;
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::QuantizedLinear;
use crate::utils::gguf::{
    GgufFile, GgufLoadOptions, GgufMetaValue, GgufTensorInfo, GgufTensorType, load_gguf_tensor,
    parse_gguf, source_file_identity_digest, symmetric_zero_point,
};
use crate::utils::gguf_read::ReadAt;

mod cpu;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn decode_kquant_cpu_for_test(
    ty: GgufTensorType,
    bytes: &[u8],
    rows: usize,
    width: usize,
) -> Result<Option<Weight>> {
    cpu::decode(ty, bytes, rows, width)
}
pub mod expert_slots;
pub mod linear;
pub mod lookup;
#[cfg(any(unix, windows))]
pub mod ple_pool;
pub mod residency;

pub(crate) use expert_slots::Nvfp4ExpertBank;
pub(super) use lookup::AsyncPleLookup;
use lookup::{RawRowEntry, WindowBank};

pub const CACHE_BYTES: u64 = 8 << 30;
pub const MAX_READ_BYTES: u64 = 64 << 20;
const MAX_HEADER_BYTES: u64 = 64 << 20;

/// Expected 40-layer Qwen4-35B-A3B QSA layer indices targeted by
/// `qwen4-index.safetensors` (`scope="qsa"`, `shared="residual"`, `lead="3"`).
pub const QWEN4_INDEX_OVERLAY_QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const QWEN4_INDEX_OVERLAY_NUM_LAYERS: usize = 40;
const QWEN4_INDEX_OVERLAY_HIDDEN_SIZE: usize = 2048;
const QWEN4_INDEX_OVERLAY_HC_COUNT: usize = 4;
const QWEN4_INDEX_OVERLAY_HC_LOWRANK: usize = 256;
const QWEN4_INDEX_OVERLAY_INDEXER_N_HEADS: usize = 4;
const QWEN4_INDEX_OVERLAY_INDEXER_KV_HEADS: usize = 1;
const QWEN4_INDEX_OVERLAY_INDEXER_HEAD_DIM: usize = 128;
const QWEN4_INDEX_OVERLAY_LEAD: usize = 3;
const QWEN4_INDEX_OVERLAY_QK_Q_ROWS: usize =
    QWEN4_INDEX_OVERLAY_INDEXER_N_HEADS * QWEN4_INDEX_OVERLAY_INDEXER_HEAD_DIM;
const QWEN4_INDEX_OVERLAY_QK_K_ROWS: usize =
    QWEN4_INDEX_OVERLAY_INDEXER_KV_HEADS * QWEN4_INDEX_OVERLAY_INDEXER_HEAD_DIM;
const QWEN4_INDEX_OVERLAY_QK_ROWS: usize =
    QWEN4_INDEX_OVERLAY_QK_Q_ROWS + QWEN4_INDEX_OVERLAY_QK_K_ROWS;
const QWEN4_INDEX_OVERLAY_QK_COLS: usize = QWEN4_INDEX_OVERLAY_HIDDEN_SIZE;
const QWEN4_INDEX_OVERLAY_QK_BYTES: u64 =
    (QWEN4_INDEX_OVERLAY_QK_ROWS * QWEN4_INDEX_OVERLAY_QK_COLS * 2) as u64;
const QWEN4_INDEX_OVERLAY_QK_Q_BYTES: u64 =
    (QWEN4_INDEX_OVERLAY_QK_Q_ROWS * QWEN4_INDEX_OVERLAY_QK_COLS * 2) as u64;
const QWEN4_INDEX_OVERLAY_UP_ROWS: usize =
    QWEN4_INDEX_OVERLAY_HC_COUNT * QWEN4_INDEX_OVERLAY_HIDDEN_SIZE;
const QWEN4_INDEX_OVERLAY_UP_COLS: usize = QWEN4_INDEX_OVERLAY_HC_LOWRANK;
const QWEN4_INDEX_OVERLAY_UP_BYTES: u64 =
    (QWEN4_INDEX_OVERLAY_UP_ROWS * QWEN4_INDEX_OVERLAY_UP_COLS * 2) as u64;
const QWEN4_INDEX_OVERLAY_EXPECTED_PAYLOAD_BYTES: u64 = (QWEN4_INDEX_OVERLAY_QSA_LAYERS.len()
    as u64)
    * (QWEN4_INDEX_OVERLAY_QK_BYTES + QWEN4_INDEX_OVERLAY_UP_BYTES);
const QWEN4_INDEX_OVERLAY_MAX_PADDING_BYTES: u64 = 1 << 20;

/// Process-wide host-pinned GGUF PLE bytes that share the device's unified
/// memory pool (`0` on non-Unix/Windows or discrete GPUs).
#[inline]
pub fn total_pinned_ple_unified_bytes() -> u64 {
    #[cfg(any(unix, windows))]
    {
        ple_pool::total_pinned_ple_unified_bytes()
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// True when `MLX_QWEN4_PLE_PIN` explicitly forces host-RAM PLE pinning (`Some(true)`).
#[inline]
pub fn ple_pin_forced() -> bool {
    #[cfg(any(unix, windows))]
    {
        ple_pool::ple_pin_env_override() == Some(true)
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

/// Throttled critical host-memory-pressure check that auto-releases any
/// releasable host-pinned GGUF PLE tables (`0` on non-Unix/Windows or when unpinned).
#[inline]
pub fn maybe_release_pinned_ple_on_critical_pressure() -> u64 {
    #[cfg(any(unix, windows))]
    {
        ple_pool::maybe_release_pinned_ple_on_critical_pressure()
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Monotonic residency transition epoch for host-pinned GGUF PLE reservations
/// (`0` on non-Unix/Windows).
#[inline]
pub fn pinned_ple_residency_epoch() -> u64 {
    #[cfg(any(unix, windows))]
    {
        ple_pool::pinned_ple_residency_epoch()
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Monotonic accounting release epoch bumped only after a host-pinned GGUF PLE
/// reservation finishes unregistering from `CacheLimitCoordinator` and
/// decrementing `total_pinned_ple_bytes()` (`0` on non-Unix/Windows).
#[inline]
pub fn pinned_ple_reclamation_epoch() -> u64 {
    #[cfg(any(unix, windows))]
    {
        ple_pool::pinned_ple_reclamation_epoch()
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Number of cleared host-pinned GGUF PLE slots across the process whose final
/// `Arc<PinnedPleTable>` has not yet finished dropping and unregistering its
/// reservation (`0` on non-Unix/Windows).
#[inline]
pub fn pending_ple_reclamations() -> usize {
    #[cfg(any(unix, windows))]
    {
        ple_pool::pending_ple_reclamations()
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Wait up to `timeout` for [`pinned_ple_reclamation_epoch()`] to advance past
/// `since_epoch` while at least one host-pinned GGUF PLE reclamation is
/// pending across the process.
///
/// Returns `since_epoch` immediately on non-Unix/Windows, or the latest
/// reclamation epoch as soon as any pending reclamation completes, no
/// reclamations remain pending, or `timeout` elapses.
#[inline]
pub fn wait_for_ple_reclamation_advance(since_epoch: u64, timeout: std::time::Duration) -> u64 {
    #[cfg(any(unix, windows))]
    {
        ple_pool::wait_for_ple_reclamation_advance(since_epoch, timeout)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = timeout;
        since_epoch
    }
}

/// Pre-admitted, pre-reserved host-RAM GGUF PLE pin handle returned by
/// [`Store::prepare_gguf_ple_pin`] and consumed by
/// [`Store::finish_gguf_ple_pin`].
///
/// Holding this handle keeps the in-flight PLE byte reservation published in
/// `PINNED_PLE_TOTAL_BYTES` and (on unified memory)
/// [`crate::cache_limit::CacheLimitCoordinator`] so the caller can drop
/// `pool_growth_lock()` before allocating and reading the multi-GiB PLE table.
/// Dropping it without finishing (or on load failure) releases the reservation.
pub struct PreparedGgufPlePin {
    #[cfg(any(unix, windows))]
    path: PathBuf,
    #[cfg(any(unix, windows))]
    table_offset: u64,
    #[cfg(any(unix, windows))]
    format: ple_pool::InlinePleFormat,
    #[cfg(any(unix, windows))]
    width: usize,
    #[cfg(any(unix, windows))]
    row_bytes: usize,
    #[cfg(any(unix, windows))]
    total_rows: usize,
    #[cfg(any(unix, windows))]
    file: Arc<File>,
    #[cfg(any(unix, windows))]
    reservation: ple_pool::PinnedPleReservation,
    #[cfg(any(unix, windows))]
    releasable: bool,
    #[cfg(any(unix, windows))]
    started: std::time::Instant,
    #[cfg(not(any(unix, windows)))]
    _private: (),
}

impl PreparedGgufPlePin {
    /// Number of host-RAM bytes reserved by this in-flight PLE pin handle.
    #[inline]
    pub fn reserved_bytes(&self) -> u64 {
        #[cfg(any(unix, windows))]
        {
            self.reservation.bytes()
        }
        #[cfg(not(any(unix, windows)))]
        {
            0
        }
    }
}

/// Decoded-row LRU and reader-thread counters, shared with `residencyInfo()`.
#[derive(Default)]
pub struct LookupStats {
    /// Distinct rows asked of the decoded-row LRU per lookup window.
    pub lookups: AtomicU64,
    /// Lookups the LRU had to import.
    pub misses: AtomicU64,
    /// Imports whose bytes a reader thread had ready.
    pub prefetched: AtomicU64,
    /// Imports the model thread read itself or waited for after requesting.
    pub late: AtomicU64,
    /// Decoded rows the LRU bound evicted, and the bytes those evictions
    /// released: a window's shared buffer goes with its last row.
    pub evicted_rows: AtomicU64,
    pub evicted_row_bytes: AtomicU64,
}

impl LookupStats {
    fn count(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }
    pub fn evicted_rows(&self) -> u64 {
        self.evicted_rows.load(Ordering::Relaxed)
    }
    pub fn evicted_row_bytes(&self) -> u64 {
        self.evicted_row_bytes.load(Ordering::Relaxed)
    }
    pub fn lookups(&self) -> u64 {
        self.lookups.load(Ordering::Relaxed)
    }
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }
    pub fn prefetched(&self) -> u64 {
        self.prefetched.load(Ordering::Relaxed)
    }
    pub fn late(&self) -> u64 {
        self.late.load(Ordering::Relaxed)
    }
}

pub fn err(e: impl std::fmt::Display) -> Error {
    Error::from_reason(e.to_string())
}

/// Decode one OCP FP8 E4M3fn byte to IEEE-754 `f32`.
///
/// Format: `[s:1][e:4][m:3]`, bias = 7, no infinities, `0x7F`/`0xFF` are NaN
/// (mapped to `0.0` so weight LUTs never poison activations). Max finite value
/// is `±448.0` (`0x7E`/`0xFE`), matching `crate::quant::fp8_weight::FP8_E4M3_MAX`.
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    let mag = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let e = (exp as i32) - 7;
        (1.0f32 + (mant as f32) * 0.125f32) * f32::from_bits(((127 + e) as u32) << 23)
    };
    sign * mag
}

/// Build a 256-entry `F8_E4M3 -> BF16` lookup table pre-multiplied by `scale`.
pub fn build_fp8_bf16_lut(scale: f32) -> Arc<[u16; 256]> {
    let mut lut = [0u16; 256];
    for b in 0..=255u8 {
        lut[b as usize] = half::bf16::from_f32(fp8_e4m3_to_f32(b) * scale).to_bits();
    }
    Arc::new(lut)
}

/// Shared unit-scale (`scale = 1.0`) `F8_E4M3 -> BF16` lookup table.
pub(crate) fn default_fp8_bf16_lut() -> &'static Arc<[u16; 256]> {
    static LUT: std::sync::OnceLock<Arc<[u16; 256]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| build_fp8_bf16_lut(1.0))
}

/// File-backed byte span for one ModelOpt NVFP4 expert tensor component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Nvfp4Span {
    pub(crate) file_idx: u16,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}

/// File-backed spans for all `E` experts of one projection (`gate_proj`,
/// `up_proj`, or `down_proj`) in a ModelOpt NVFP4 layer.
#[derive(Clone, Debug)]
pub(crate) struct Nvfp4ExpertProjPlan {
    /// Output rows per expert (`I` for gate/up, `H` for down).
    pub(crate) out_dim: usize,
    /// Input width per expert (`H` for gate/up, `I` for down).
    pub(crate) in_dim: usize,
    /// Per-expert packed U8 weight spans (`[out_dim, in_dim / 2]`).
    pub(crate) weights: Vec<Nvfp4Span>,
    /// Per-expert F8_E4M3 block scale spans (`[out_dim, in_dim / 16]`).
    pub(crate) scales: Vec<Nvfp4Span>,
    /// Per-expert F32 scalar outer scale (`weight_scale_2`) spans (4 bytes each).
    pub(crate) outer_scales: Vec<Nvfp4Span>,
}

impl Nvfp4ExpertProjPlan {
    pub(crate) fn expert_weight_bytes(&self) -> usize {
        self.out_dim * (self.in_dim / 2)
    }

    pub(crate) fn expert_scale_bytes(&self) -> usize {
        self.out_dim * (self.in_dim / 16)
    }

    pub(crate) fn gpu_bytes(&self) -> u64 {
        let e = self.weights.len() as u64;
        e.saturating_mul(
            (self.expert_weight_bytes() as u64)
                .saturating_add(self.expert_scale_bytes() as u64)
                .saturating_add(4),
        )
    }
}

/// Indexed ModelOpt NVFP4 routed-expert descriptors for one transformer layer.
#[derive(Clone, Debug)]
pub(crate) struct Nvfp4ExpertLayerPlan {
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) gate: Nvfp4ExpertProjPlan,
    pub(crate) up: Nvfp4ExpertProjPlan,
    pub(crate) down: Nvfp4ExpertProjPlan,
}

impl Nvfp4ExpertLayerPlan {
    pub(crate) fn gpu_bytes(&self) -> u64 {
        self.gate
            .gpu_bytes()
            .saturating_add(self.up.gpu_bytes())
            .saturating_add(self.down.gpu_bytes())
    }
}

/// File-backed byte span for a safetensors MXFP8 `U8 [N, K/32]` scales tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeMxfp8Scales {
    pub path: PathBuf,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone)]
pub enum Encoding {
    Safe(String),
    SafeFp8E4M3(Arc<[u16; 256]>),
    SafeMxfp8(SafeMxfp8Scales),
    Gguf(GgufTensorType),
}
#[derive(Clone)]
pub struct Tensor {
    pub path: PathBuf,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub bytes: u64,
    pub encoding: Encoding,
}
#[cfg(any(test, feature = "test-hooks"))]
impl Tensor {
    /// A safetensors descriptor of `shape` in `dtype` with no payload.
    pub fn safe_descriptor(shape: Vec<usize>, dtype: &str, bytes: u64) -> Self {
        Self {
            path: PathBuf::new(),
            shape,
            offset: 0,
            bytes,
            encoding: Encoding::Safe(dtype.into()),
        }
    }

    /// A GGUF descriptor of `shape` in `ty` with no payload.
    pub fn gguf_descriptor(shape: Vec<usize>, ty: GgufTensorType) -> Self {
        Self {
            path: PathBuf::new(),
            shape,
            offset: 0,
            bytes: 0,
            encoding: Encoding::Gguf(ty),
        }
    }

    /// A GGUF descriptor of `shape` in `ty` backed by `path` and `bytes`.
    pub fn gguf_descriptor_with_path(
        path: PathBuf,
        shape: Vec<usize>,
        ty: GgufTensorType,
        bytes: u64,
    ) -> Self {
        Self {
            path,
            shape,
            offset: 0,
            bytes,
            encoding: Encoding::Gguf(ty),
        }
    }
}
impl Tensor {
    pub(super) fn is_gguf(&self) -> bool {
        matches!(self.encoding, Encoding::Gguf(_))
    }
    pub(in crate::models::qwen4_exp) fn gguf_type(&self) -> Option<GgufTensorType> {
        match self.encoding {
            Encoding::Gguf(ty) => Some(ty),
            Encoding::Safe(_) | Encoding::SafeFp8E4M3(_) | Encoding::SafeMxfp8(_) => None,
        }
    }
    pub(super) fn is_gguf_quantized(&self) -> bool {
        matches!(
            self.encoding,
            Encoding::Gguf(ty)
                if !matches!(
                    ty,
                    GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16
                )
        )
    }
    pub fn width(&self) -> Result<usize> {
        self.shape
            .last()
            .copied()
            .filter(|&width| width > 0)
            .ok_or_else(|| err("SSD tensor requires a positive row width"))
    }
    pub fn rows(&self) -> Result<usize> {
        let width = self.width()?;
        let elements = self
            .shape
            .iter()
            .try_fold(1usize, |n, &d| if d == 0 { None } else { n.checked_mul(d) })
            .ok_or_else(|| err("Invalid or overflowing SSD tensor dimensions"))?;
        Ok(elements / width)
    }
    pub fn row_bytes(&self) -> Result<u64> {
        Ok(self.bytes / self.rows()? as u64)
    }
    pub fn range(&self, start: usize, rows: usize) -> Result<(u64, u64)> {
        let total_rows = self.rows()?;
        if rows == 0 || start.checked_add(rows).is_none_or(|end| end > total_rows) {
            return Err(err("SSD tensor row range is outside the descriptor"));
        }
        let bytes = self
            .row_bytes()?
            .checked_mul(rows as u64)
            .ok_or_else(|| err("SSD read size overflow"))?;
        if bytes > MAX_READ_BYTES
            || (rows as u64)
                .saturating_mul(self.width()? as u64)
                .saturating_mul(4)
                > MAX_READ_BYTES
        {
            return Err(err(
                "SSD tensor read exceeds the 64 MiB staging budget; use row chunks",
            ));
        }
        Ok((self.offset + self.row_bytes()? * start as u64, bytes))
    }

    pub(super) fn mxfp8_scales_range(
        &self,
        sc: &SafeMxfp8Scales,
        start: usize,
        rows: usize,
    ) -> Result<(u64, u64)> {
        let total_rows = self.rows()?;
        let width = self.width()?;
        if rows == 0
            || start.checked_add(rows).is_none_or(|end| end > total_rows)
            || !width.is_multiple_of(32)
        {
            return Err(err("SSD MXFP8 scales row range is outside the descriptor"));
        }
        let scale_row_bytes = (width / 32) as u64;
        let bytes = scale_row_bytes
            .checked_mul(rows as u64)
            .ok_or_else(|| err("SSD MXFP8 scales read size overflow"))?;
        let rel_offset = scale_row_bytes
            .checked_mul(start as u64)
            .ok_or_else(|| err("SSD MXFP8 scales offset overflow"))?;
        if rel_offset
            .checked_add(bytes)
            .is_none_or(|end| end > sc.bytes)
        {
            return Err(err("SSD MXFP8 scales read exceeds scales descriptor"));
        }
        let offset = sc
            .offset
            .checked_add(rel_offset)
            .ok_or_else(|| err("SSD MXFP8 scales file offset overflow"))?;
        Ok((offset, bytes))
    }
}

/// One main-checkpoint shard in declared split order. `base` is aligned so
/// the direct window planner can address the whole set without losing the
/// per-file alignment required by uncached reads. Auxiliary checkpoints are
/// deliberately not part of this set.
#[derive(Clone)]
pub struct DirectGgufShard {
    path: PathBuf,
    identity: String,
    pub len: u64,
    pub base: u64,
}

/// The main GGUF shard set whose identities guard direct expert fills.
#[derive(Clone)]
pub struct DirectGgufSource {
    pub shards: Vec<DirectGgufShard>,
    identity: String,
    pub len: u64,
}

impl DirectGgufSource {
    fn set_identity(shards: &[DirectGgufShard]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"qwen4-direct-gguf-v1");
        for (ordinal, shard) in shards.iter().enumerate() {
            hasher.update((ordinal as u64).to_le_bytes());
            hasher.update(shard.base.to_le_bytes());
            let path = shard.path.as_os_str().as_encoded_bytes();
            hasher.update((path.len() as u64).to_le_bytes());
            hasher.update(path);
            hasher.update((shard.identity.len() as u64).to_le_bytes());
            hasher.update(shard.identity.as_bytes());
        }
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub fn new(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(err("Qwen4 direct GGUF source has no shards"));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut seen = HashSet::new();
        let mut next_base = 0u64;
        for path in paths {
            let path = path.canonicalize().map_err(err)?;
            if !seen.insert(path.clone()) {
                return Err(err(format!(
                    "GGUF split set contains duplicate shard '{}'",
                    path.display()
                )));
            }
            let meta = fs::metadata(&path).map_err(err)?;
            let base = next_base;
            let len = meta.len();
            next_base = base
                .checked_add(len)
                .and_then(|end| end.checked_next_multiple_of(crate::utils::gguf_read::ALIGN))
                .ok_or_else(|| err("Qwen4 direct GGUF logical size overflow"))?;
            shards.push(DirectGgufShard {
                identity: source_file_identity_digest(&path, &meta),
                path,
                len,
                base,
            });
        }
        let last = shards
            .last()
            .ok_or_else(|| err("Qwen4 direct GGUF source has no shards"))?;
        let len = last
            .base
            .checked_add(last.len)
            .ok_or_else(|| err("Qwen4 direct GGUF logical size overflow"))?;
        let identity = Self::set_identity(&shards);
        Ok(Self {
            shards,
            identity,
            len,
        })
    }

    fn has_path(&self, path: &Path) -> bool {
        self.shards.iter().any(|shard| shard.path == path)
    }

    pub fn open_files(&self) -> Result<Vec<File>> {
        self.shards
            .iter()
            .map(|shard| {
                File::open(&shard.path).map_err(|error| {
                    err(format!(
                        "Failed to open GGUF '{}': {error}",
                        shard.path.display()
                    ))
                })
            })
            .collect()
    }

    fn verify_path(&self) -> Result<()> {
        let mut live_shards = Vec::with_capacity(self.shards.len());
        for expected in &self.shards {
            let live = fs::metadata(&expected.path).map_err(|e| {
                err(format!(
                    "Failed to stat GGUF '{}': {e}",
                    expected.path.display()
                ))
            })?;
            if live.len() < expected.len {
                return Err(err(format!(
                    "GGUF '{}' is truncated: expected {} bytes, found {}",
                    expected.path.display(),
                    expected.len,
                    live.len()
                )));
            }
            let identity = source_file_identity_digest(&expected.path, &live);
            if live.len() != expected.len || identity != expected.identity {
                return Err(err(format!(
                    "GGUF '{}' changed since open; retry the request",
                    expected.path.display()
                )));
            }
            live_shards.push(DirectGgufShard {
                identity,
                path: expected.path.clone(),
                len: live.len(),
                base: expected.base,
            });
        }
        if Self::set_identity(&live_shards) != self.identity {
            return Err(err("GGUF split set changed since open; retry the request"));
        }
        Ok(())
    }

    fn verify(&self, files: &[&File]) -> Result<()> {
        if files.len() != self.shards.len() {
            return Err(err("Qwen4 direct GGUF shard set is incomplete"));
        }
        for (expected, file) in self.shards.iter().zip(files) {
            let live = fs::metadata(&expected.path).map_err(|e| {
                err(format!(
                    "Failed to stat GGUF '{}': {e}",
                    expected.path.display()
                ))
            })?;
            let held = file.metadata().map_err(|e| {
                err(format!(
                    "Failed to stat open GGUF '{}': {e}",
                    expected.path.display()
                ))
            })?;
            #[cfg(unix)]
            if live.len() < expected.len && live.dev() == held.dev() && live.ino() == held.ino() {
                return Err(err(format!(
                    "GGUF '{}' is truncated: expected {} bytes, found {}",
                    expected.path.display(),
                    expected.len,
                    live.len()
                )));
            }
            if live.len() != expected.len
                || held.len() != expected.len
                || source_file_identity_digest(&expected.path, &live) != expected.identity
                || source_file_identity_digest(&expected.path, &held) != expected.identity
            {
                return Err(err(format!(
                    "GGUF '{}' changed since open; retry the request",
                    expected.path.display()
                )));
            }
        }
        Ok(())
    }
}

/// Positional reads over the aligned logical shard address space. A window
/// may cross a shard boundary; only the virtual alignment gap is synthesized.
pub struct DirectGgufReader<'a> {
    source: &'a DirectGgufSource,
    files: &'a [&'a File],
}

impl<'a> DirectGgufReader<'a> {
    pub fn new(source: &'a DirectGgufSource, files: &'a [&'a File]) -> Result<Self> {
        if files.len() != source.shards.len() {
            return Err(err("Qwen4 direct GGUF shard set is incomplete"));
        }
        Ok(Self { source, files })
    }
}

/// A [`DirectGgufReader`] that owns its source and descriptors, for readers
/// that outlive one call.
pub(super) struct OwnedDirectGgufReader {
    source: DirectGgufSource,
    files: Vec<Arc<File>>,
}

impl OwnedDirectGgufReader {
    pub(super) fn new(source: DirectGgufSource, files: Vec<Arc<File>>) -> Result<Self> {
        if files.len() != source.shards.len() {
            return Err(err("Qwen4 direct GGUF shard set is incomplete"));
        }
        Ok(Self { source, files })
    }
}

impl crate::utils::gguf_read::ReadAt for OwnedDirectGgufReader {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        let files: Vec<&File> = self.files.iter().map(AsRef::as_ref).collect();
        DirectGgufReader {
            source: &self.source,
            files: &files,
        }
        .read_exact_at(buf, off)
    }
}

impl crate::utils::gguf_read::ReadAt for DirectGgufReader<'_> {
    fn read_exact_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let last_path = &self.source.shards[self.source.shards.len() - 1].path;
        let end = off.checked_add(buf.len() as u64).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "GGUF shard '{}': logical read offset overflows",
                    last_path.display()
                ),
            )
        })?;
        if end > self.source.len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "GGUF shard '{}': logical read ends at {end}, beyond {} bytes",
                    last_path.display(),
                    self.source.len
                ),
            ));
        }
        let mut index = match self
            .source
            .shards
            .binary_search_by(|shard| shard.base.cmp(&off))
        {
            Ok(index) => index,
            Err(index) => index.saturating_sub(1),
        };
        let mut offset = off;
        let mut remaining = buf;
        while !remaining.is_empty() {
            let shard = self.source.shards.get(index).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "GGUF shard '{}': split set ended early",
                        last_path.display()
                    ),
                )
            })?;
            if offset < shard.base {
                let n = (shard.base - offset).min(remaining.len() as u64) as usize;
                remaining[..n].fill(0);
                offset += n as u64;
                remaining = &mut remaining[n..];
                continue;
            }
            let shard_end = shard.base + shard.len;
            if offset >= shard_end {
                index += 1;
                continue;
            }
            let in_shard = offset - shard.base;
            let n = (shard.len - in_shard).min(remaining.len() as u64) as usize;
            self.files[index]
                .read_exact_at(&mut remaining[..n], in_shard)
                .map_err(|error| {
                    if self.source.shards.len() == 1 {
                        error
                    } else {
                        std::io::Error::new(
                            error.kind(),
                            format!("GGUF shard '{}': {error}", shard.path.display()),
                        )
                    }
                })?;
            offset += n as u64;
            remaining = &mut remaining[n..];
        }
        Ok(())
    }
}

/// Weight mode tag for in-place Splash Tiled64 Q8_0 resident dense banks.
///
/// Layout stored in `Weight` without adding struct fields (preserving all
/// existing test/module struct literals):
/// - `values`: zero-copy `[N, K]` `Uint8` view over `plane0` (`shape_at(0) == N`)
/// - `dense_bf16`: `Some(plane0)` (`[N/64, K/32, 64, 32]` `Uint8`)
/// - `scales`: `Some(meta)` (`[N/64, K/32, 64]` `Float16`)
/// - `biases`: `None` (dropped — saves ~6% VRAM)
pub(in super::super) const TILED64_Q8_MODE: &str = "tiled64_q8";

/// Borrowed view of a Splash Tiled64 Q8_0 resident dense projection bank.
#[derive(Clone, Copy)]
pub struct Tiled64Q8View<'a> {
    pub plane0: &'a MxArray,
    pub meta: &'a MxArray,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone)]
pub struct Weight {
    pub values: MxArray,
    // Evaluated once for admitted dense projection banks. Keep the source for
    // other activation dtypes and include both allocations in residency bytes.
    // For `mode == TILED64_Q8_MODE`, stores the 4-D `[N/64, K/32, 64, 32]` u8
    // `plane0` tensor whose zero-copy `[N, K]` alias lives in `values`.
    pub dense_bf16: Option<MxArray>,
    pub scales: Option<MxArray>,
    pub biases: Option<MxArray>,
    pub group: i32,
    pub bits: i32,
    pub mode: String,
    /// True when this affine Q8_0 bank was imported from GGUF `Q8_0` where
    /// every block's bias is strictly `-128 * scale` (enables symmetric INT8
    /// `q8_prefill_cuda` and fused BF16 `hc_up_mix_prefill_cuda`).
    pub q8_symmetric_128: bool,
    // Persistent CUDA `QuantizedLinear` wrapper so repeated `Weight::linear`
    // calls share `cuda_dense_prefill` across prefill chunks instead of
    // re-allocating a throwaway wrapper on every projection. `None` on Metal/CPU
    // and on non-quantized or 3-D expert banks.
    pub qlinear: Option<Arc<QuantizedLinear>>,
}
impl Weight {
    #[inline]
    pub fn is_tiled64_q8(&self) -> bool {
        self.mode == TILED64_Q8_MODE
    }

    pub fn tiled64_q8(&self) -> Result<Option<Tiled64Q8View<'_>>> {
        if self.mode != TILED64_Q8_MODE {
            return Ok(None);
        }
        let (Some(plane0), Some(meta)) = (&self.dense_bf16, &self.scales) else {
            return Err(err("Tiled64 Q8_0 bank is missing plane0 or meta"));
        };
        if plane0.ndim()? != 4 || meta.ndim()? != 3 {
            return Err(err("Invalid Tiled64 Q8_0 tensor rank"));
        }
        let n = usize::try_from(plane0.shape_at(0)?)
            .ok()
            .and_then(|t| t.checked_mul(64))
            .ok_or_else(|| err("Invalid Tiled64 Q8_0 row count"))?;
        let k = usize::try_from(plane0.shape_at(1)?)
            .ok()
            .and_then(|g| g.checked_mul(32))
            .ok_or_else(|| err("Invalid Tiled64 Q8_0 column width"))?;
        Ok(Some(Tiled64Q8View { plane0, meta, n, k }))
    }

    pub(in crate::models::qwen4_exp) fn from_tiled64(
        plane0: MxArray,
        meta: MxArray,
    ) -> Result<Self> {
        if plane0.ndim()? != 4 || meta.ndim()? != 3 {
            return Err(err("Invalid Tiled64 Q8_0 tensor rank"));
        }
        let n = plane0.shape_at(0)? * 64;
        let k = plane0.shape_at(1)? * 32;
        let values = plane0.reshape(&[n, k])?;
        Ok(Self {
            values,
            dense_bf16: Some(plane0),
            scales: Some(meta),
            biases: None,
            group: 32,
            bits: 8,
            mode: TILED64_Q8_MODE.into(),
            q8_symmetric_128: true,
            qlinear: None,
        })
    }

    /// Repack an eligible row-major `q8_symmetric_128` 2-D matrix into in-place
    /// Splash Tiled64 Q8_0, dropping row-major `values`, `scales`, and `biases`.
    /// Returns `self` unchanged if ineligible or if Metal repack declines.
    pub fn try_into_tiled64(self) -> Result<Self> {
        if !self.q8_symmetric_128
            || self.mode != "affine"
            || self.bits != 8
            || self.group != 32
            || self.values.ndim()? != 2
            || self.values.dtype()? != DType::Uint32
        {
            return Ok(self);
        }
        let Some(scales) = &self.scales else {
            return Ok(self);
        };
        if scales.dtype()? != DType::Float16 {
            return Ok(self);
        }
        let n = self.values.shape_at(0)?;
        let k = self.values.shape_at(1)? * 4;
        if n < 64 || n % 64 != 0 || k < 64 || k % 64 != 0 {
            return Ok(self);
        }
        let Some((plane0, meta)) =
            crate::kernels::qwen4::metal::repack_q8_to_tiled64(&self.values, scales)?
        else {
            return Ok(self);
        };
        Self::from_tiled64(plane0, meta)
    }

    pub(super) fn stack(weights: &[Arc<Self>]) -> Result<Option<Self>> {
        let Some(first) = weights.first() else {
            return Ok(None);
        };
        if first.scales.is_none() || first.is_tiled64_q8() {
            return Ok(None);
        }
        for w in weights {
            if w.bits != first.bits
                || w.group != first.group
                || w.mode != first.mode
                || w.biases.is_some() != first.biases.is_some()
                || w.scales.is_none()
            {
                return Ok(None);
            }
            for (a, b) in [
                (Some(&w.values), Some(&first.values)),
                (w.scales.as_ref(), first.scales.as_ref()),
                (w.biases.as_ref(), first.biases.as_ref()),
            ] {
                if let (Some(a), Some(b)) = (a, b)
                    && (a.dtype()? != b.dtype()? || *a.shape()? != *b.shape()?)
                {
                    return Ok(None);
                }
            }
        }
        let Some(scales) = weights
            .iter()
            .map(|w| w.scales.as_ref())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let biases = if first.biases.is_some() {
            let Some(biases) = weights
                .iter()
                .map(|w| w.biases.as_ref())
                .collect::<Option<Vec<_>>>()
            else {
                return Ok(None);
            };
            Some(MxArray::stack(biases, Some(0))?)
        } else {
            None
        };
        Ok(Some(Self {
            values: MxArray::stack(weights.iter().map(|w| &w.values).collect(), Some(0))?,
            dense_bf16: None,
            scales: Some(MxArray::stack(scales, Some(0))?),
            biases,
            bits: first.bits,
            group: first.group,
            mode: first.mode.clone(),
            q8_symmetric_128: weights.iter().all(|w| w.q8_symmetric_128),
            qlinear: None,
        }))
    }

    pub fn dense(&self) -> Result<MxArray> {
        if self.scales.is_none() {
            return Ok(self.values.clone());
        }
        let a = self.dense_pending()?;
        MxArray::eval_arrays_with_context(&[&a], "qwen4::weights::dense")?;
        Ok(a)
    }
    pub(super) fn dense_pending(&self) -> Result<MxArray> {
        if let Some(t64) = self.tiled64_q8()? {
            let n_tiles = t64.plane0.shape_at(0)?;
            let groups = t64.plane0.shape_at(1)?;
            let n = t64.n as i64;
            let k = t64.k as i64;
            // Inverse of `qwen4_repack_q8_to_tiled64`:
            // `[n_tiles, groups, 64, 4(chunk), 2(lo/hi16), 4(lane)]` -> `[n, groups, 32]`.
            let codes = t64
                .plane0
                .reshape(&[n_tiles, groups, 64, 4, 2, 4])?
                .transpose(Some(&[0, 2, 1, 4, 3, 5]))?
                .reshape(&[n, groups, 32])?
                .view(DType::Int8)?
                .astype(DType::Float32)?;
            let scales = t64
                .meta
                .transpose(Some(&[0, 2, 1]))?
                .reshape(&[n, groups, 1])?
                .astype(DType::Float32)?;
            return codes
                .mul(&scales)?
                .reshape(&[n, k])?
                .astype(DType::BFloat16);
        }
        let Some(scales) = &self.scales else {
            return Ok(self.values.clone());
        };
        if super::cuda_qwen4_fast_enabled()
            && self.mode == "affine"
            && self.bits == 8
            && self.group == 32
            && let Some(biases) = &self.biases
            && let Some(fast) =
                crate::kernels::linear::dequant_q8_bf16_cuda(&self.values, scales, Some(biases))?
        {
            return Ok(fast);
        }
        let mode = std::ffi::CString::new(self.mode.as_str()).map_err(err)?;
        let a = unsafe {
            mlx_sys::mlx_dequantize(
                self.values.as_raw_ptr(),
                scales.as_raw_ptr(),
                self.biases
                    .as_ref()
                    .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                self.group,
                self.bits,
                DType::BFloat16 as i32,
                mode.as_ptr(),
            )
        };
        MxArray::from_handle(a, "SSD row dequantize")
    }
    pub fn qlinear(&self) -> Option<&QuantizedLinear> {
        self.qlinear.as_deref()
    }
    pub fn bytes(&self) -> Result<u64> {
        if let Some(t64) = self.tiled64_q8()? {
            // `values` is a zero-copy `[N, K]` alias of `plane0` (`dense_bf16`);
            // count the underlying `plane0` allocation once plus `meta` (`scales`).
            return Ok(array_bytes(t64.plane0)? + array_bytes(t64.meta)?);
        }
        let mut bytes = 0;
        for a in [
            Some(&self.values),
            self.dense_bf16.as_ref(),
            self.scales.as_ref(),
            self.biases.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            bytes += array_bytes(a)?;
        }
        Ok(bytes)
    }
}

fn array_bytes(a: &MxArray) -> Result<u64> {
    Ok(a.size()?
        * match a.dtype()? {
            DType::Uint8 | DType::Int8 => 1,
            DType::Float16 | DType::BFloat16 => 2,
            _ => 4,
        })
}

/// Read-only memory-mapped checkpoint shard (`PROT_READ | MAP_PRIVATE`).
///
/// Unmapped automatically on drop. Safe to share across threads (`Send + Sync`)
/// because the mapping is strictly read-only and stays live for the lifetime of
/// its owning `Arc<MappedFile>`.
#[cfg(unix)]
pub struct MappedFile {
    ptr: *const u8,
    len: usize,
}

// SAFETY: `MappedFile` owns a read-only (`PROT_READ`, `MAP_PRIVATE`) OS
// mapping that is never written through `ptr` and is unmapped only in `Drop`.
#[cfg(unix)]
unsafe impl Send for MappedFile {}
#[cfg(unix)]
unsafe impl Sync for MappedFile {}

#[cfg(unix)]
fn os_page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query.
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps > 0 {
            (ps as usize).max(4096)
        } else {
            16_384
        }
    })
}

#[cfg(unix)]
impl MappedFile {
    pub fn open(path: &Path) -> std::io::Result<Option<Self>> {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path)?;
        let len_u64 = file.metadata()?.len();
        if len_u64 == 0 {
            return Ok(None);
        }
        let Ok(len) = usize::try_from(len_u64) else {
            return Ok(None);
        };
        // SAFETY: `fd` is a valid open read-only file descriptor, `len > 0`,
        // `addr` is null, and `PROT_READ | MAP_PRIVATE` creates a read-only
        // private mapping backed by the file.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Some(Self {
            ptr: ptr.cast::<u8>().cast_const(),
            len,
        }))
    }

    #[inline]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Borrow `[offset .. offset + len)` if fully within the mapped file.
    #[inline]
    pub fn slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // SAFETY: `start + len <= self.len`, and `self.ptr` points to a live
        // read-only mapping of `self.len` bytes for the lifetime of `&self`.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), len) })
    }

    /// Advise the OS kernel that `[offset .. offset + len)` is accessed randomly
    /// (suppressing wasteful sequential readahead on multi-GB PLE hash tables).
    pub fn advise_random(&self, offset: u64, len: usize) {
        if len == 0 {
            return;
        }
        let Ok(start) = usize::try_from(offset) else {
            return;
        };
        if start >= self.len {
            return;
        }
        let end = start.saturating_add(len).min(self.len);
        let page = os_page_size();
        let aligned_start = (start / page) * page;
        let aligned_len = end - aligned_start;
        if aligned_len == 0 {
            return;
        }
        // SAFETY: `[self.ptr + aligned_start, self.ptr + end)` lies inside the
        // live read-only mapping and `self.ptr + aligned_start` is page-aligned.
        unsafe {
            let _ = libc::madvise(
                (self.ptr as usize + aligned_start) as *mut libc::c_void,
                aligned_len,
                libc::MADV_RANDOM,
            );
        }
    }

    /// Issue non-blocking page-aligned `MADV_WILLNEED` hints for byte ranges
    /// `[offset .. offset + len)` so SSD page-ins overlap with GPU compute.
    #[cfg_attr(all(target_os = "macos", not(test)), allow(dead_code))]
    pub fn advise_willneed(&self, ranges: &[(u64, usize)]) {
        let page = os_page_size();
        let base = self.ptr as usize;
        let mut last_page: Option<(usize, usize)> = None;
        for &(offset, len) in ranges {
            if len == 0 {
                continue;
            }
            let Ok(start) = usize::try_from(offset) else {
                continue;
            };
            if start >= self.len {
                continue;
            }
            let end = start.saturating_add(len).min(self.len);
            let aligned_start = (start / page) * page;
            let aligned_len = end - aligned_start;
            if aligned_len == 0 {
                continue;
            }
            let end_page = end.div_ceil(page) * page;
            if last_page == Some((aligned_start, end_page)) {
                continue;
            }
            last_page = Some((aligned_start, end_page));
            // SAFETY: `[base + aligned_start, base + end)` lies inside the live
            // read-only mapping and `base + aligned_start` is page-aligned.
            unsafe {
                let _ = libc::madvise(
                    (base + aligned_start) as *mut libc::c_void,
                    aligned_len,
                    libc::MADV_WILLNEED,
                );
            }
        }
    }
}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came directly from `libc::mmap`
            // and have not been unmapped yet.
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Read-only memory-mapped checkpoint shard (`PAGE_READONLY` / `FILE_MAP_READ`).
///
/// Unmapped automatically on drop. Safe to share across threads (`Send + Sync`)
/// because the mapping is strictly read-only and stays live for the lifetime of
/// its owning `Arc<MappedFile>`.
#[cfg(windows)]
mod win_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::ptr::null;
    use std::sync::OnceLock;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const THREAD_MODE_BACKGROUND_BEGIN: i32 = 0x0001_0000;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    type PrefetchVirtualMemoryFn =
        unsafe extern "system" fn(*mut c_void, usize, *mut Win32MemoryRangeEntry, u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            hFile: *mut c_void,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(hThread: *mut c_void, nPriority: i32) -> i32;
        fn GetModuleHandleA(lpModuleName: *const u8) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *const c_void;
    }

    /// Lower the current thread's CPU, I/O, and memory priority to Win32
    /// background mode (`THREAD_MODE_BACKGROUND_BEGIN`) so speculative
    /// background pre-warm yields to foreground demand page faults.
    pub(super) fn enter_background_io_priority() {
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle and
        // `SetThreadPriority` with `THREAD_MODE_BACKGROUND_BEGIN` is safe on
        // the calling thread; failure is non-fatal and ignored.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        }
    }

    fn prefetch_virtual_memory_fn() -> Option<PrefetchVirtualMemoryFn> {
        static FN: OnceLock<Option<PrefetchVirtualMemoryFn>> = OnceLock::new();
        *FN.get_or_init(|| {
            // SAFETY: `kernel32.dll` is always loaded in Win32 processes and
            // both string literals are NUL-terminated ASCII.
            unsafe {
                let hmod = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
                if hmod.is_null() {
                    return None;
                }
                let proc = GetProcAddress(hmod, c"PrefetchVirtualMemory".as_ptr().cast());
                if proc.is_null() {
                    return None;
                }
                Some(std::mem::transmute::<*const c_void, PrefetchVirtualMemoryFn>(proc))
            }
        })
    }

    pub struct MappedFile {
        ptr: *const u8,
        len: usize,
        mapping: *mut c_void,
    }

    // SAFETY: `MappedFile` owns a read-only (`PAGE_READONLY`, `FILE_MAP_READ`)
    // OS mapping that is never written through `ptr` and is unmapped only in `Drop`.
    unsafe impl Send for MappedFile {}
    unsafe impl Sync for MappedFile {}

    impl MappedFile {
        pub fn open(path: &Path) -> std::io::Result<Option<Self>> {
            let file = File::open(path)?;
            let len_u64 = file.metadata()?.len();
            if len_u64 == 0 {
                return Ok(None);
            }
            let Ok(len) = usize::try_from(len_u64) else {
                return Ok(None);
            };
            let handle = file.as_raw_handle();
            // SAFETY: `handle` is a valid open read-only file handle; `CreateFileMappingW`
            // and `MapViewOfFile` map the full file read-only (`PAGE_READONLY` / `FILE_MAP_READ`).
            let mapping =
                unsafe { CreateFileMappingW(handle, null(), PAGE_READONLY, 0, 0, null()) };
            if mapping.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
            if ptr.is_null() {
                let err = std::io::Error::last_os_error();
                unsafe {
                    let _ = CloseHandle(mapping);
                }
                return Err(err);
            }
            Ok(Some(Self {
                ptr: ptr.cast::<u8>().cast_const(),
                len,
                mapping,
            }))
        }

        #[inline]
        #[allow(clippy::len_without_is_empty)]
        pub fn len(&self) -> usize {
            self.len
        }

        /// Borrow `[offset .. offset + len)` if fully within the mapped file.
        #[inline]
        pub fn slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
            let start = usize::try_from(offset).ok()?;
            let end = start.checked_add(len)?;
            if end > self.len {
                return None;
            }
            // SAFETY: `start + len <= self.len`, and `self.ptr` points to a live
            // read-only mapping of `self.len` bytes for the lifetime of `&self`.
            Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), len) })
        }

        /// No-op on Windows (file-mapping views do not expose `MADV_RANDOM`).
        #[inline]
        pub fn advise_random(&self, _offset: u64, _len: usize) {}

        /// Issue non-blocking OS page-in hints via `PrefetchVirtualMemory` for
        /// byte ranges `[offset .. offset + len)`.
        pub fn advise_willneed(&self, ranges: &[(u64, usize)]) {
            if ranges.is_empty() {
                return;
            }
            let Some(prefetch_fn) = prefetch_virtual_memory_fn() else {
                return;
            };
            let base = self.ptr as usize;
            let mut entries: Vec<Win32MemoryRangeEntry> = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                if len == 0 {
                    continue;
                }
                let Ok(start) = usize::try_from(offset) else {
                    continue;
                };
                if start >= self.len {
                    continue;
                }
                let clamped = len.min(self.len - start);
                if clamped == 0 {
                    continue;
                }
                entries.push(Win32MemoryRangeEntry {
                    virtual_address: (base + start) as *mut c_void,
                    number_of_bytes: clamped,
                });
            }
            if entries.is_empty() {
                return;
            }
            // SAFETY: Every entry points inside `[self.ptr, self.ptr + self.len)` and
            // `PrefetchVirtualMemory` is a non-mutating OS page-in hint.
            unsafe {
                let _ = prefetch_fn(GetCurrentProcess(), entries.len(), entries.as_mut_ptr(), 0);
            }
        }
    }

    impl Drop for MappedFile {
        fn drop(&mut self) {
            // SAFETY: `ptr` came from `MapViewOfFile` and `mapping` from `CreateFileMappingW`.
            unsafe {
                if !self.ptr.is_null() {
                    let _ = UnmapViewOfFile(self.ptr.cast::<c_void>());
                }
                if !self.mapping.is_null() {
                    let _ = CloseHandle(self.mapping);
                }
            }
        }
    }
}

#[cfg(windows)]
pub use win_mmap::MappedFile;

/// Minimum total `mmap`-backed safetensors PLE byte size (`64 MiB`) before
/// spawning a background sequential pre-warm thread (skips tiny unit-test
/// fixtures unless explicitly tested via helper functions).
pub const SAFE_PLE_WARM_MIN_BYTES: u64 = 64 << 20;

/// Sequential chunk size issued per `advise_willneed` call by the background
/// safetensors PLE pre-warmer: `64 MiB` on Windows (`PrefetchVirtualMemory`
/// prefetches the full range) and `128 KiB` on Unix/Linux (stays within
/// Linux's default `read_ahead_kb` / `bdi->io_pages` cap so pages inside each
/// stride are not silently skipped by `MADV_WILLNEED`).
#[cfg(windows)]
pub const SAFE_PLE_WARM_CHUNK_BYTES: usize = 64 << 20;
#[cfg(not(windows))]
pub const SAFE_PLE_WARM_CHUNK_BYTES: usize = 128 << 10;

/// Minimum host physical RAM (`96 GiB`) required for automatic background
/// sequential pre-warm of `mmap`-backed safetensors PLE shards.
pub const SAFE_PLE_WARM_MIN_PHYSICAL_BYTES: u64 = 96u64 << 30;

/// Minimum available RAM headroom (`24 GiB`) that must remain *above* the
/// safetensors PLE bytes before automatic background pre-warm activates.
pub const SAFE_PLE_WARM_SAFETY_MARGIN_BYTES: u64 = 24u64 << 30;

/// Parse an optional `MLX_QWEN4_PLE_WARM` value:
/// - `"1" | "true" | "yes" | "on"` (ASCII case-insensitive) -> `Some(true)`
/// - `"0" | "false" | "no" | "off"` (ASCII case-insensitive) -> `Some(false)`
/// - `None` / empty / `"auto"` / unrecognized -> `None` (automatic policy)
#[inline]
pub fn parse_ple_warm_env(value: Option<&str>) -> Option<bool> {
    let raw = value?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return None;
    }
    if raw == "1"
        || raw.eq_ignore_ascii_case("true")
        || raw.eq_ignore_ascii_case("yes")
        || raw.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if raw == "0"
        || raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("no")
        || raw.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

/// Resolve explicit background safetensors PLE pre-warm override from
/// `MLX_QWEN4_PLE_WARM`.
pub fn safe_ple_warm_env_override() -> Option<bool> {
    let val = std::env::var("MLX_QWEN4_PLE_WARM").ok();
    parse_ple_warm_env(val.as_deref())
}

/// Decide whether to spawn background sequential pre-warm for `mmap`-backed
/// safetensors PLE shards totaling `ple_total_bytes`:
/// - `ple_total_bytes < 64 MiB`: always `false` (tiny fixtures never spawn).
/// - `Some(false)`: disabled by user (`MLX_QWEN4_PLE_WARM=0`).
/// - `Some(true)`: forced by user (`MLX_QWEN4_PLE_WARM=1`).
/// - `None` (auto): enabled only on `>= 96 GiB` hosts with `>= ple_total_bytes + 24 GiB`
///   available RAM.
#[inline]
pub const fn should_prewarm_safe_ple(
    env_override: Option<bool>,
    phys_bytes: u64,
    avail_bytes: u64,
    ple_total_bytes: u64,
) -> bool {
    if ple_total_bytes < SAFE_PLE_WARM_MIN_BYTES {
        return false;
    }
    match env_override {
        Some(false) => false,
        Some(true) => true,
        None => {
            phys_bytes >= SAFE_PLE_WARM_MIN_PHYSICAL_BYTES
                && avail_bytes >= ple_total_bytes.saturating_add(SAFE_PLE_WARM_SAFETY_MARGIN_BYTES)
        }
    }
}

/// Coalesce overlapping or byte-contiguous `[start, end)` spans in ascending order.
pub fn coalesce_byte_spans(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    spans.retain(|&(start, end)| start < end);
    if spans.is_empty() {
        return spans;
    }
    spans.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        if let Some((_, prev_end)) = merged.last_mut()
            && start <= *prev_end
        {
            *prev_end = (*prev_end).max(end);
            continue;
        }
        merged.push((start, end));
    }
    merged
}

/// Step through coalesced `(mapped, start, end)` spans in sequential
/// `chunk_bytes` chunks, invoking `advise` on each chunk, yielding briefly
/// while `active_prefills` is non-zero (preventing cold-start SSD/page-cache
/// I/O contention with live prefill turns), and aborting immediately once
/// `cancel` is set. Returns `(warmed_bytes, cancelled)`.
#[cfg(any(unix, windows))]
pub fn run_safe_ple_prewarm_pausable_with(
    spans: Vec<(Arc<MappedFile>, u64, u64)>,
    chunk_bytes: usize,
    cancel: &AtomicBool,
    active_prefills: Option<&AtomicUsize>,
    mut advise: impl FnMut(&MappedFile, u64, usize),
) -> (u64, bool) {
    let chunk_bytes = chunk_bytes.max(1) as u64;
    let mut warmed_bytes = 0u64;
    for (mapped, start, end) in spans {
        let mut off = start;
        while off < end {
            if cancel.load(Ordering::Acquire) {
                return (warmed_bytes, true);
            }
            if let Some(active) = active_prefills {
                while active.load(Ordering::Acquire) > 0 {
                    if cancel.load(Ordering::Acquire) {
                        return (warmed_bytes, true);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                if cancel.load(Ordering::Acquire) {
                    return (warmed_bytes, true);
                }
            }
            let len = (end - off).min(chunk_bytes) as usize;
            advise(&mapped, off, len);
            warmed_bytes = warmed_bytes.saturating_add(len as u64);
            off = off.saturating_add(len as u64);
        }
    }
    (warmed_bytes, false)
}

/// Step through coalesced `(mapped, start, end)` spans in sequential
/// `chunk_bytes` chunks, invoking `advise` on each chunk and aborting
/// immediately once `cancel` is set. Returns `(warmed_bytes, cancelled)`.
#[cfg(any(unix, windows))]
pub fn run_safe_ple_prewarm_with(
    spans: Vec<(Arc<MappedFile>, u64, u64)>,
    chunk_bytes: usize,
    cancel: &AtomicBool,
    advise: impl FnMut(&MappedFile, u64, usize),
) -> (u64, bool) {
    run_safe_ple_prewarm_pausable_with(spans, chunk_bytes, cancel, None, advise)
}

/// Step through coalesced `(mapped, start, end)` spans in sequential
/// `chunk_bytes` chunks calling `MappedFile::advise_willneed`, yielding while
/// `active_prefills` is non-zero and aborting immediately once `cancel` is set.
/// Never compiled on macOS where `MADV_WILLNEED` blocks synchronously.
#[cfg(any(windows, all(unix, not(target_os = "macos"))))]
pub fn run_safe_ple_prewarm_pausable(
    spans: Vec<(Arc<MappedFile>, u64, u64)>,
    chunk_bytes: usize,
    cancel: &AtomicBool,
    active_prefills: Option<&AtomicUsize>,
) -> (u64, bool) {
    run_safe_ple_prewarm_pausable_with(
        spans,
        chunk_bytes,
        cancel,
        active_prefills,
        |mapped, off, len| {
            mapped.advise_willneed(&[(off, len)]);
        },
    )
}

/// Step through coalesced `(mapped, start, end)` spans in sequential
/// `chunk_bytes` chunks calling `MappedFile::advise_willneed`, aborting
/// immediately once `cancel` is set. Never compiled on macOS where
/// `MADV_WILLNEED` blocks synchronously.
#[cfg(any(windows, all(unix, not(target_os = "macos"))))]
pub fn run_safe_ple_prewarm(
    spans: Vec<(Arc<MappedFile>, u64, u64)>,
    chunk_bytes: usize,
    cancel: &AtomicBool,
) -> (u64, bool) {
    run_safe_ple_prewarm_pausable(spans, chunk_bytes, cancel, None)
}

/// RAII guard decrementing [`Store::ple_warm_active_prefills`] on drop so the
/// background safetensors PLE pre-warmer resumes automatically once prefill
/// finishes or unwinds.
pub(super) struct PrefillWarmPauseGuard {
    active_prefills: Arc<AtomicUsize>,
}

impl Drop for PrefillWarmPauseGuard {
    fn drop(&mut self) {
        self.active_prefills.fetch_sub(1, Ordering::Release);
    }
}

/// RAII cancellation flag embedded in [`Store`] so dropping the store stops any
/// in-flight background safetensors PLE pre-warm thread before its next chunk
/// without blocking `Drop` or preventing partial field moves out of [`Store`].
#[cfg(any(windows, all(unix, not(target_os = "macos"))))]
struct PleWarmCancelGuard(Arc<AtomicBool>);

#[cfg(any(windows, all(unix, not(target_os = "macos"))))]
impl PleWarmCancelGuard {
    fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    fn token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }

    fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
}

#[cfg(any(windows, all(unix, not(target_os = "macos"))))]
impl Drop for PleWarmCancelGuard {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Bound safetensors shard descriptor retained from `index_safe` so NVFP4 bulk
/// reads stay pinned to the exact indexed file generation.
#[derive(Clone)]
pub(super) struct Nvfp4ShardHandle {
    pub(super) path: PathBuf,
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) file: Arc<File>,
    #[cfg_attr(unix, allow(dead_code))]
    pub(super) len: u64,
    #[cfg_attr(unix, allow(dead_code))]
    pub(super) modified: Option<std::time::SystemTime>,
}

pub struct Store {
    #[cfg(any(test, feature = "test-hooks"))]
    fixture: bool,
    pub tensors: HashMap<String, Tensor>,
    pub gguf: bool,
    /// Block index of an inline GGUF MTP layer (`blk.{L}.*` + `blk.{L}.nextn.*`),
    /// detected from `qwen4exp.nextn_predict_layers = 1`. Treated as auxiliary
    /// so trunk hot/direct/slot residency never counts it as a main layer.
    pub inline_mtp_block: Option<usize>,
    /// True when an external DFlash2 draft supersedes this checkpoint's inline
    /// or auxiliary MTP head. `inline_mtp_block` is intentionally preserved so
    /// trunk hot/routed/slot residency still excludes `blk.{L}.*`, while MTP
    /// expert banks and MTP cache allowances are disabled cleanly.
    mtp_disabled: bool,
    /// A decision head reads selected vocabulary rows, never the projection.
    pub(super) decision_only: bool,
    pub metadata: HashMap<String, GgufMetaValue>,
    pub cache: HashMap<(String, usize, usize), Arc<Weight>>,
    pub order: VecDeque<((String, usize, usize), u64)>,
    pub recency: HashMap<(String, usize, usize), u64>,
    clock: u64,
    pub protected: HashSet<(String, usize, usize)>,
    pub protected_bytes: u64,
    pub cache_bytes: u64,
    pub cache_limit: u64,
    pub plan: super::memory::Plan,
    pub banks: HashMap<String, Arc<Weight>>,
    pub bank_bytes: u64,
    pub mtp_banks_declined: bool,
    /// Draft-bank bytes the direct plan budgeted beside the dense banks; the
    /// bank admission honours them, the partial path leaves them at zero.
    pub draft_bank_budget: u64,
    pub paired_banks: HashMap<(String, String), Arc<Weight>>,
    /// Cached reshaped dense arrays for resident banks so `Store::dense()` skips
    /// per-call `slice_rows` + `Arc<Weight>` + `with_cached_qlinear()` + `reshape`.
    dense_cache: HashMap<String, MxArray>,
    /// Bounded host-RAM raw-row cache for CUDA batched `lookup_rows` (`token_embd`,
    /// `per_layer_token_embd`): replaces 16,384 per-row GPU dequant/concat kernels
    /// with ONE batched `import_bytes` + ONE `mlx_dequantize` launch, using O(1)
    /// CLOCK (second-chance) eviction sized to the planned row-cache share.
    pub cuda_raw_rows: HashMap<(String, usize), RawRowEntry>,
    pub cuda_raw_rows_order: VecDeque<(String, usize)>,
    pub cuda_raw_rows_bytes: u64,
    file_paths: HashMap<PathBuf, Arc<PathBuf>>,
    pub slots: HashMap<usize, expert_slots::ExpertSlots>,
    pub direct_fill: Option<expert_slots::DirectFill>,
    direct_fill_remaining: usize,
    direct_error: Option<String>,
    /// This turn admitted a layer-major prefill beside a direct fill.
    direct_fill_pass: bool,
    /// Experts a preload of the decode token in flight read, per layer: they
    /// counted as misses, so the routes that use them do not count hits.
    preloaded: HashMap<usize, Vec<u32>>,
    pub deferred_reduction_layer: Option<usize>,
    pub slot_capacity: Option<usize>,
    /// The bank ceiling of partial direct slots: the streamed store's cap
    /// less the slots' staging, or what a refusing host admits.
    pub slot_bank_budget: Option<u64>,
    /// The memory plan's store: whole experts or a cap, and the row cache.
    pub store_plan: Option<crate::engine::memory_plan::StorePlan>,
    /// The memory plan's ceiling; MLX's active bytes stay within it less the
    /// registered KV pools. Unset for a store no plan sized (fixtures).
    active_ceiling: Option<u64>,
    pub slot_bytes: u64,
    pub slot_upload_bytes: u64,
    pub slot_hits: u64,
    pub slot_misses: u64,
    pub growth_bytes: u64,
    pub bytes_read: u64,
    pub peak_cache_bytes: u64,
    pub gguf_source: Option<DirectGgufSource>,
    safe_identity: Option<String>,
    /// Lead-step count from an attached `qwen4-index.safetensors` overlay
    /// (`Some(3)` when attached, `None` otherwise).
    index_overlay_lead: Option<usize>,
    /// Full-file SHA-256 hex digest of an attached `qwen4-index.safetensors`
    /// overlay, if any.
    index_overlay_digest: Option<String>,
    /// Combined checkpoint identity folding the base checkpoint identity and
    /// attached `qwen4-index.safetensors` overlay digest without mutating
    /// `gguf_source.identity` (which guards direct GGUF shard reads).
    checkpoint_identity_with_overlay: Option<String>,
    /// Immutable validated in-memory snapshot `(canonical_path, raw_bytes)` of
    /// an attached `qwen4-index.safetensors` overlay so tensor loads never
    /// reopen or re-read the overlay file from disk after validation (no TOCTOU).
    index_overlay_snapshot: Option<(PathBuf, Arc<Vec<u8>>)>,
    slot_fill: Option<expert_slots::SlotFill>,
    /// A slot fill whose reads run while the GPU computes the experts that
    /// hold slots; the next slot fill finishes or abandons it.
    pending_fill: Option<expert_slots::PendingFill>,
    /// No slot fill reads ahead of its lease.
    #[cfg(any(test, feature = "test-hooks"))]
    pub no_fill_ahead: bool,
    /// Slot fills take the loop they had before one fill per lease: eight
    /// misses per fill, each through the whole-store fill's reads.
    #[cfg(any(test, feature = "test-hooks"))]
    pub old_slot_fill: bool,
    /// The slot fills' batch (and staging buffer) bytes, set before the
    /// first slot fill.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fill_batch_bytes: Option<usize>,
    /// A slot fill fails at this batch, as on a read error.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fail_fill_batch: Option<usize>,
    /// Slot fill reader threads started and staging buffers allocated.
    #[cfg(any(test, feature = "test-hooks"))]
    pub slot_fill_builds: [usize; 2],
    #[cfg(any(test, feature = "test-hooks"))]
    pub direct_gguf: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    pub direct_read_windows: Vec<(u64, usize)>,
    /// Per layer of a partial store: the experts its slot leases wanted and
    /// the misses they counted.
    #[cfg(any(test, feature = "test-hooks"))]
    pub layer_leases: HashMap<usize, (HashSet<u32>, u64)>,
    /// Per (layer, expert) of a partial store: the slot fills that read it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub expert_fills: HashMap<(usize, u32), u32>,
    /// One open descriptor per checkpoint file; row reads `pread` through it.
    files: HashMap<PathBuf, Arc<File>>,
    /// Cancellation guard for any background safetensors PLE sequential pre-warm
    /// thread; declared before `mapped_files` so drop cancels pre-warming first.
    #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
    ple_warm_cancel: PleWarmCancelGuard,
    /// Number of active prefill passes on this store; while `> 0`, the
    /// background safetensors PLE pre-warmer yields between 64 MiB chunks to
    /// avoid cold-start I/O contention.
    ple_warm_active_prefills: Arc<AtomicUsize>,
    /// Read-only `mmap` handles for shard file(s) containing demand-fetched PLE
    /// tables (`per_layer_token_embd.weight` on Unix, safetensors
    /// `.ple_embedding.ngram_embedding.*` on Unix/Windows) for zero-syscall row gathers.
    #[cfg(any(unix, windows))]
    pub mapped_files: HashMap<PathBuf, Arc<MappedFile>>,
    /// True once [`Self::map_ple_files`] has run (`Store::open` / `open_metadata`);
    /// false for descriptor-only opens (`Store::open_descriptors`).
    #[cfg(any(unix, windows))]
    ple_files_mapped: bool,
    /// Persistent parallel worker pool for `mmap`-backed safetensors PLE
    /// gather/decode (reused across prefills so zero OS threads are spawned per turn).
    #[cfg(any(unix, windows))]
    safe_ple_pool: Option<Arc<lookup::SafePlePool>>,
    /// Dedicated read-only file descriptors for positional-read PLE decode
    /// (opened with `F_RDAHEAD = 0` on macOS so random row reads never trigger
    /// speculative sequential readahead).
    #[cfg(any(unix, windows))]
    pub ple_files: HashMap<PathBuf, Arc<File>>,
    /// Captured file identity guards for [`Self::ple_files`] so in-place
    /// checkpoint overwrites fail fast instead of decoding corrupt PLE rows.
    #[cfg(any(unix, windows))]
    ple_file_guards: HashMap<PathBuf, Arc<crate::moe_stream::row_io::FileIdentityGuard>>,
    /// Persistent parallel positional-read + decode worker pool for async PLE
    /// decoding.
    #[cfg(any(unix, windows))]
    ple_pool: Option<Arc<ple_pool::PlePool>>,
    /// True when `self.ple_pool` was constructed with a `0 MiB` `PleRowCache`
    /// while a pinned PLE table was active; triggers lazy rebuild with
    /// `default_ple_cache_mb()` if `self.pinned_ple` is later auto-released
    /// under critical host memory pressure.
    #[cfg(any(unix, windows))]
    ple_pool_for_pinned: bool,
    /// Shared slot holding the host-pinned contiguous raw quantized GGUF PLE
    /// table (`per_layer_token_embd.weight`) when explicitly opted in via
    /// `MLX_QWEN4_PLE_PIN=1` (default `auto` mode streams through `PlePool` +
    /// bounded `PleRowCache`).
    #[cfg(any(unix, windows))]
    pub(super) pinned_ple: Arc<ple_pool::PinnedPleSlot>,
    /// Monotonic generation tag for replaceable background PLE prefetch jobs.
    #[cfg(any(unix, windows))]
    ple_prefetch_gen: u64,
    pub rows: Option<Fetcher>,
    /// Rows the reader threads or the model thread still have to read;
    /// direct expert fills yield while it is above zero.
    pub rows_pending: Arc<AtomicUsize>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub row_readers: bool,
    /// Rows a `linear_rows` window projected one at a time (no row-batched
    /// kernel admitted the weight); a prefill window must never add to it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub single_row_projections: u64,
    /// (vectors, row-kernel calls) of every vector-window projection.
    #[cfg(any(test, feature = "test-hooks"))]
    pub vector_windows: Vec<(i64, u64)>,
    pub lookup: Arc<LookupStats>,
    pub live: Arc<Live>,
    pub window_banks: HashMap<u64, WindowBank>,
    pub row_bank: HashMap<(String, usize, usize), u64>,
    next_window_bank: u64,
    /// Canonical paths, open file handles, and metadata of safetensors shards
    /// referenced by `nvfp4_experts`.
    pub(super) nvfp4_shards: Vec<Nvfp4ShardHandle>,
    /// Compact per-layer ModelOpt NVFP4 routed-expert plans (indexed by layer).
    pub(super) nvfp4_experts: Vec<Option<Nvfp4ExpertLayerPlan>>,
    /// Bulk-loaded stacked GPU NVFP4 expert banks (indexed by layer).
    pub(super) nvfp4_banks: Vec<Option<Nvfp4ExpertBank>>,
}

#[derive(Deserialize)]
struct SafeDescriptor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl Store {
    /// The digest of every main checkpoint shard's path, size, and metadata
    /// (GGUF split set or safetensors shards), folded with any attached
    /// `qwen4-index.safetensors` overlay digest; `None` if no checkpoint shards
    /// were indexed.
    pub fn checkpoint_identity(&self) -> Option<&str> {
        self.checkpoint_identity_with_overlay
            .as_deref()
            .or_else(|| {
                self.gguf_source
                    .as_ref()
                    .map(|source| source.identity.as_str())
            })
            .or(self.safe_identity.as_deref())
    }

    /// Lead-step count (`lead` metadata, e.g. `Some(3)`) when a
    /// `qwen4-index.safetensors` overlay is attached.
    #[inline]
    pub fn index_overlay_lead(&self) -> Option<usize> {
        self.index_overlay_lead
    }

    /// True when a `qwen4-index.safetensors` overlay has been attached.
    #[inline]
    pub fn has_index_overlay(&self) -> bool {
        self.index_overlay_lead.is_some()
    }

    /// Full-file SHA-256 hex digest of the attached `qwen4-index.safetensors`
    /// overlay, if any.
    #[inline]
    pub fn index_overlay_digest(&self) -> Option<&str> {
        self.index_overlay_digest.as_deref()
    }

    /// Domain separation tag for vision execution precision so Metal BF16
    /// patch-embed casting (`QwenVisionEncoder::forward`) invalidates prior
    /// F32 Metal persisted image prefixes without touching CUDA/CPU or
    /// pure-text `qwen4-prefix-v5` caches.
    pub(super) fn vision_execution_tag(metal_bf16: bool) -> &'static [u8] {
        if metal_bf16 {
            b"qwen4-vision-metal-bf16-v2"
        } else {
            b"qwen4-vision-v1"
        }
    }

    /// Deterministic identity digest `(hex_sha256, low_u64)` of the attached
    /// vision projector (`visual.*` tensors, source file identity + bounded
    /// content samples, and `vision_config`), or `None` when no vision tensors
    /// are attached. Does not alter `checkpoint_identity()`.
    pub(super) fn vision_identity_parts(
        &self,
        raw_vision_config: &serde_json::Value,
    ) -> Option<(String, u64)> {
        let metal_bf16 =
            crate::accelerator::metal_ops_available() && !crate::accelerator::cuda_ops_available();
        self.vision_identity_parts_with_tag_inner(
            raw_vision_config,
            Self::vision_execution_tag(metal_bf16),
        )
    }

    /// Test-only helper exposing the vision identity digest for a specific
    /// execution mode (`metal_bf16 = false` produces the prior `qwen4-vision-v1`
    /// identity; `metal_bf16 = true` produces `qwen4-vision-metal-bf16-v2`).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn vision_identity_parts_for_execution_mode(
        &self,
        raw_vision_config: &serde_json::Value,
        metal_bf16: bool,
    ) -> Option<(String, u64)> {
        self.vision_identity_parts_with_tag_inner(
            raw_vision_config,
            Self::vision_execution_tag(metal_bf16),
        )
    }

    fn vision_identity_parts_with_tag_inner(
        &self,
        raw_vision_config: &serde_json::Value,
        execution_tag: &[u8],
    ) -> Option<(String, u64)> {
        let mut visual: Vec<(&str, &Tensor)> = self
            .tensors
            .iter()
            .filter(|(name, _)| name.starts_with("visual."))
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect();
        if visual.is_empty() {
            return None;
        }
        visual.sort_unstable_by_key(|(name, _)| *name);

        let mut hasher = Sha256::new();
        hasher.update(execution_tag);
        if let Ok(cfg_bytes) = serde_json::to_vec(raw_vision_config) {
            hasher.update((cfg_bytes.len() as u64).to_le_bytes());
            hasher.update(&cfg_bytes);
        }

        let mut paths: Vec<&Path> = visual
            .iter()
            .flat_map(|(_, t)| {
                let extra = match &t.encoding {
                    Encoding::SafeMxfp8(sc) if !sc.path.as_os_str().is_empty() => {
                        Some(sc.path.as_path())
                    }
                    _ => None,
                };
                (!t.path.as_os_str().is_empty())
                    .then_some(t.path.as_path())
                    .into_iter()
                    .chain(extra)
            })
            .collect();
        paths.sort_unstable();
        paths.dedup();
        hasher.update((paths.len() as u64).to_le_bytes());
        const SAMPLE_BYTES: usize = 64 * 1024;
        const FULL_HASH_MAX_BYTES: u64 = 2 << 20;
        let mut sample_buf = vec![0u8; SAMPLE_BYTES];
        for path in paths {
            if let Ok(meta) = fs::metadata(path) {
                let id = source_file_identity_digest(path, &meta);
                hasher.update((id.len() as u64).to_le_bytes());
                hasher.update(id.as_bytes());
                let file_len = meta.len();
                if let Ok(mut file) = File::open(path) {
                    if file_len <= FULL_HASH_MAX_BYTES {
                        let mut all = Vec::with_capacity(file_len as usize);
                        if file.read_to_end(&mut all).is_ok() {
                            hasher.update(1u8.to_le_bytes());
                            hasher.update((all.len() as u64).to_le_bytes());
                            hasher.update(&all);
                        }
                    } else {
                        let mid = (file_len / 2).saturating_sub((SAMPLE_BYTES / 2) as u64);
                        let tail = file_len.saturating_sub(SAMPLE_BYTES as u64);
                        hasher.update(2u8.to_le_bytes());
                        for offset in [0u64, mid, tail] {
                            if file.seek(SeekFrom::Start(offset)).is_ok() {
                                let want =
                                    (file_len.saturating_sub(offset) as usize).min(SAMPLE_BYTES);
                                if file.read_exact(&mut sample_buf[..want]).is_ok() {
                                    hasher.update(offset.to_le_bytes());
                                    hasher.update((want as u64).to_le_bytes());
                                    hasher.update(&sample_buf[..want]);
                                }
                            }
                        }
                    }
                }
            } else {
                let encoded = path.as_os_str().as_encoded_bytes();
                hasher.update(0u8.to_le_bytes());
                hasher.update((encoded.len() as u64).to_le_bytes());
                hasher.update(encoded);
            }
        }

        hasher.update((visual.len() as u64).to_le_bytes());
        for (name, tensor) in visual {
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update((tensor.shape.len() as u64).to_le_bytes());
            for &dim in &tensor.shape {
                hasher.update((dim as u64).to_le_bytes());
            }
            hasher.update(tensor.offset.to_le_bytes());
            hasher.update(tensor.bytes.to_le_bytes());
            match &tensor.encoding {
                Encoding::Safe(dtype) => {
                    hasher.update([0u8]);
                    hasher.update((dtype.len() as u64).to_le_bytes());
                    hasher.update(dtype.as_bytes());
                }
                Encoding::SafeFp8E4M3(_) => {
                    hasher.update([0u8]);
                    hasher.update((7u64).to_le_bytes());
                    hasher.update(b"F8_E4M3");
                }
                Encoding::SafeMxfp8(sc) => {
                    hasher.update([2u8]);
                    hasher.update(sc.offset.to_le_bytes());
                    hasher.update(sc.bytes.to_le_bytes());
                }
                Encoding::Gguf(ty) => {
                    hasher.update([1u8]);
                    hasher.update((*ty as u32).to_le_bytes());
                }
            }
        }

        let digest = hasher.finalize();
        let fp = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        Some((hex, fp))
    }

    /// Count `bytes` read from the checkpoint files, here and in the live
    /// counters `residencyInfo` reads.
    pub(super) fn count_bytes_read(&mut self, bytes: u64) {
        self.bytes_read += bytes;
        self.live.bytes_read.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn check_forward_headroom(&self) -> Result<()> {
        self.check_forward_headroom_with(|| {
            super::memory::check_growth_headroom(self.plan.use_direct_turn_floor())
        })
    }

    pub fn check_forward_headroom_with(&self, check: impl FnOnce() -> Result<()>) -> Result<()> {
        // Only explicitly opened unit fixtures skip the production forward
        // reserve. Payload admission and the growth check in read() remain live.
        #[cfg(any(test, feature = "test-hooks"))]
        if self.fixture {
            return Ok(());
        }
        check()
    }

    /// The store from its descriptors; `set_store_plan` sizes it before any
    /// payload read.
    pub fn open(path: &Path) -> Result<Self> {
        let mut s = Self::open_metadata(path, None)?;
        s.plan.hot_bytes = s.hot_bytes()?;
        super::memory::host_snapshot(&mut s.plan)?;
        Ok(s)
    }

    /// Hold MLX's active bytes within the memory plan's `ceiling` less the
    /// registered pools (KV pools and, on unified memory, host-pinned PLE buffers).
    pub fn set_active_ceiling(&mut self, ceiling: u64) {
        self.active_ceiling = Some(ceiling);
        #[cfg(any(unix, windows))]
        {
            let pinned_bytes = self.pinned_ple_unified_bytes();
            if pinned_bytes > 0
                && self.pinned_ple.is_releasable()
                && ple_pool::ple_pin_env_override() != Some(true)
            {
                let pools = crate::cache_limit::coordinator().registered_pool_bytes();
                // On unified memory, `self_active_and_pool_bytes()` already
                // includes every live/in-flight pinned PLE reservation via
                // `CacheLimitCoordinator::register_host_pool`.
                let self_active = super::memory::self_active_and_pool_bytes();
                let own_resident = self.cache_bytes;
                let remaining_model_load = self.plan.hot_bytes.saturating_sub(own_resident);
                let needed = self_active
                    .max(own_resident.saturating_add(pools.max(pinned_bytes)))
                    .saturating_add(remaining_model_load);
                if needed > ceiling {
                    tracing::info!(
                        target: "mlx_core::qwen4_exp",
                        pinned_mib = pinned_bytes / (1 << 20),
                        pools_mib = pools / (1 << 20),
                        needed_mib = needed / (1 << 20),
                        ceiling_mib = ceiling / (1 << 20),
                        "Releasing auto-pinned GGUF PLE buffer to respect active memory ceiling"
                    );
                    let _ = self.clear_pinned_ple();
                }
            }
        }
    }

    /// The active-memory limit of an SSD read: the plan's ceiling less the
    /// `pool_bytes` registered now (which on unified memory already includes
    /// live/in-flight host-pinned PLE buffers via `register_host_pool`).
    pub fn active_limit(&self, pool_bytes: u64) -> Option<u64> {
        self.active_ceiling
            .map(|ceiling| ceiling.saturating_sub(pool_bytes))
    }

    /// Tiny synthetic fixtures exercise IO and kernels without reserving the
    /// multi-GiB working allowance required by a production checkpoint. Actual
    /// payload reads still pass the ordinary live admission checks.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn open_fixture(path: &Path, root: Option<&Path>) -> Result<Self> {
        let root = root.map_or_else(Self::fixture_pack_root, Path::to_path_buf);
        let mut store = Self::open_metadata(path, Some(&root))?;
        store.fixture = true;
        // Logical ceiling includes the importer staging allowance; the
        // synthetic tensors allocate only their actual payload sizes.
        store.cache_limit = 1 << 30;
        store.plan.budget = store.cache_limit;
        store.plan.hot_bytes = store.hot_bytes()?;
        Ok(store)
    }

    /// The fixture under the production forward reserve from here on.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn end_fixture_exemption(&mut self) {
        self.fixture = false;
    }

    /// Independent test clone of an identity-ready direct store: shares the
    /// read-only fixed and expert bank handles while resetting every mutable
    /// cache, counter, reader, and `Live` handle so tests cannot leak state.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::expect_used)]
    pub fn clone_direct_for_test(&self) -> Self {
        assert!(
            self.plan.direct
                && self.direct_fill.is_none()
                && self.direct_error.is_none()
                && self.cache.is_empty()
                && !self.slots.is_empty(),
            "clone_direct_for_test requires a finished, clean direct store"
        );
        let slots: HashMap<usize, expert_slots::ExpertSlots> = self
            .slots
            .iter()
            .map(|(&layer, slot)| {
                (
                    layer,
                    slot.clone_identity_for_test()
                        .expect("direct test template slots must be identity-ready"),
                )
            })
            .collect();
        self.clone_for_test(slots, None)
    }

    /// Independent test clone of a partial/streamed store whose fixed banks are
    /// loaded and whose expert slots are empty, optionally overriding the
    /// partial slot capacity.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn clone_partial_for_test(&self, slot_capacity: Option<usize>) -> Self {
        assert!(
            !self.plan.direct
                && self.direct_fill.is_none()
                && self.slots.is_empty()
                && self.cache.is_empty(),
            "clone_partial_for_test requires a clean partial store with empty slots"
        );
        self.clone_for_test(HashMap::new(), slot_capacity)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn clone_for_test(
        &self,
        slots: HashMap<usize, expert_slots::ExpertSlots>,
        slot_capacity: Option<usize>,
    ) -> Self {
        let direct = !slots.is_empty();
        let mut plan = self.plan.clone();
        plan.resident_bank_bytes = Arc::new(AtomicU64::new(
            self.plan.resident_bank_bytes.load(Ordering::Relaxed),
        ));
        if let Some(capacity) = slot_capacity {
            plan.partial_expert_slots = capacity;
        }
        let live = Arc::new(Live::default());
        live.store(&plan);
        if let Some(fallback) = self.live.fallback() {
            live.set_fallback(fallback);
        }
        let bytes_read = self
            .bytes_read
            .max(self.live.bytes_read.load(Ordering::Acquire));
        live.bytes_read.store(bytes_read, Ordering::Release);
        if direct {
            live.direct_filled_layers
                .store(plan.direct_layers as u64, Ordering::Release);
            live.direct_fill_in_progress.store(false, Ordering::Release);
        }
        Self {
            fixture: self.fixture,
            tensors: self.tensors.clone(),
            gguf: self.gguf,
            inline_mtp_block: self.inline_mtp_block,
            mtp_disabled: self.mtp_disabled,
            decision_only: self.decision_only,
            metadata: self.metadata.clone(),
            cache: HashMap::new(),
            order: VecDeque::new(),
            recency: HashMap::new(),
            clock: 0,
            protected: HashSet::new(),
            protected_bytes: 0,
            cache_bytes: self.cache_bytes,
            cache_limit: self.cache_limit,
            plan,
            banks: self.banks.clone(),
            bank_bytes: self.bank_bytes,
            mtp_banks_declined: self.mtp_banks_declined,
            draft_bank_budget: self.draft_bank_budget,
            paired_banks: HashMap::new(),
            dense_cache: HashMap::new(),
            cuda_raw_rows: HashMap::new(),
            cuda_raw_rows_order: VecDeque::new(),
            cuda_raw_rows_bytes: 0,
            file_paths: HashMap::new(),
            slots,
            direct_fill: None,
            direct_fill_remaining: 0,
            direct_error: None,
            direct_fill_pass: false,
            preloaded: HashMap::new(),
            deferred_reduction_layer: None,
            slot_capacity: slot_capacity.or(self.slot_capacity),
            slot_bank_budget: self.slot_bank_budget,
            store_plan: self.store_plan,
            active_ceiling: self.active_ceiling,
            slot_bytes: if direct { self.slot_bytes } else { 0 },
            slot_upload_bytes: if direct { self.slot_upload_bytes } else { 0 },
            slot_hits: 0,
            slot_misses: 0,
            growth_bytes: 0,
            bytes_read,
            peak_cache_bytes: self.peak_cache_bytes,
            gguf_source: self.gguf_source.clone(),
            safe_identity: self.safe_identity.clone(),
            index_overlay_lead: self.index_overlay_lead,
            index_overlay_digest: self.index_overlay_digest.clone(),
            checkpoint_identity_with_overlay: self.checkpoint_identity_with_overlay.clone(),
            index_overlay_snapshot: self.index_overlay_snapshot.clone(),
            slot_fill: None,
            pending_fill: None,
            no_fill_ahead: false,
            old_slot_fill: false,
            fill_batch_bytes: None,
            fail_fill_batch: None,
            slot_fill_builds: [0; 2],
            direct_gguf: self.direct_gguf,
            direct_read_windows: Vec::new(),
            layer_leases: HashMap::new(),
            expert_fills: HashMap::new(),
            files: HashMap::new(),
            #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
            ple_warm_cancel: PleWarmCancelGuard::new(),
            ple_warm_active_prefills: Arc::clone(&self.ple_warm_active_prefills),
            #[cfg(any(unix, windows))]
            mapped_files: self.mapped_files.clone(),
            #[cfg(any(unix, windows))]
            ple_files_mapped: self.ple_files_mapped,
            #[cfg(any(unix, windows))]
            safe_ple_pool: None,
            #[cfg(any(unix, windows))]
            ple_files: self.ple_files.clone(),
            #[cfg(any(unix, windows))]
            ple_file_guards: self.ple_file_guards.clone(),
            #[cfg(any(unix, windows))]
            ple_pool: None,
            #[cfg(any(unix, windows))]
            ple_pool_for_pinned: false,
            #[cfg(any(unix, windows))]
            pinned_ple: Arc::clone(&self.pinned_ple),
            #[cfg(any(unix, windows))]
            ple_prefetch_gen: 0,
            rows: None,
            rows_pending: Arc::default(),
            row_readers: self.row_readers,
            single_row_projections: 0,
            vector_windows: Vec::new(),
            lookup: Arc::default(),
            live,
            window_banks: HashMap::new(),
            row_bank: HashMap::new(),
            next_window_bank: 0,
            nvfp4_shards: self.nvfp4_shards.clone(),
            nvfp4_experts: self.nvfp4_experts.clone(),
            nvfp4_banks: self.nvfp4_banks.clone(),
        }
    }

    /// `open_metadata`'s `None` resolves the user's real pack cache, whose
    /// sweep deletes idle packs of other builds and processes; a unit test
    /// must never reach it. The root is never created.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn fixture_pack_root() -> PathBuf {
        std::env::temp_dir().join(format!("mlx-qwen4-fixture-packs-{}", uuid::Uuid::new_v4()))
    }

    /// Auxiliary source checkpoints contribute only descriptors, so their
    /// unrelated target tensors must not participate in residency admission.
    pub fn open_metadata(path: &Path, _root: Option<&Path>) -> Result<Self> {
        #[cfg_attr(not(any(unix, windows)), allow(unused_mut))]
        let mut s = Self::open_descriptors(path)?;
        #[cfg(any(unix, windows))]
        s.map_ple_files();
        #[cfg(unix)]
        if s.gguf {
            let root =
                _root.map_or_else(|| super::packed_cache::cache_root(path), Path::to_path_buf);
            super::packed_cache::sweep_old_packs(&root);
        }
        Ok(s)
    }

    #[cfg(any(unix, windows))]
    fn open_ple_file(path: &Path) -> std::io::Result<Arc<File>> {
        let file = File::open(path)?;
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::io::AsRawFd;
            // Suppress kernel speculative sequential readahead on random
            // 18B/34B-block PLE row reads (zero bytes read at open).
            unsafe {
                let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
            }
        }
        Ok(Arc::new(file))
    }

    #[cfg(any(unix, windows))]
    pub(super) fn ple_file_for(&mut self, path: &Path) -> Result<Arc<File>> {
        if let Some(file) = self.ple_files.get(path) {
            if let Some(guard) = self.ple_file_guards.get(path) {
                guard.verify_fd(file).map_err(err)?;
            }
            return Ok(Arc::clone(file));
        }
        let file = Self::open_ple_file(path).map_err(err)?;
        let guard =
            crate::moe_stream::row_io::FileIdentityGuard::capture(path.to_path_buf(), &file)
                .map_err(err)?;
        self.ple_files.insert(path.to_path_buf(), Arc::clone(&file));
        self.ple_file_guards
            .insert(path.to_path_buf(), Arc::new(guard));
        Ok(file)
    }

    #[cfg(any(unix, windows))]
    #[inline]
    pub(super) fn has_pinned_ple(&self) -> bool {
        self.pinned_ple.is_pinned()
    }

    /// Total host RAM bytes occupied by a pinned raw quantized GGUF PLE table
    /// (`0` when PLE is served via `PlePool` / `ReadAt` or on non-Unix/Windows).
    pub fn pinned_ple_bytes(&self) -> usize {
        #[cfg(any(unix, windows))]
        {
            self.pinned_ple.bytes()
        }
        #[cfg(not(any(unix, windows)))]
        {
            0
        }
    }

    /// Pinned PLE bytes that share the device's unified memory ceiling (`0` on
    /// discrete GPUs where a host `Box<[u8]>` does not consume device VRAM).
    #[inline]
    pub fn pinned_ple_unified_bytes(&self) -> u64 {
        if crate::accelerator::caps().is_unified_memory {
            self.pinned_ple_bytes() as u64
        } else {
            0
        }
    }

    #[cfg(any(unix, windows))]
    fn clear_pinned_ple(&mut self) -> Option<usize> {
        let bytes = self.pinned_ple.clear()?;
        // Reset `ple_pool` so any 0-MiB pool created while pinned is lazily
        // rebuilt with `default_ple_cache_mb()` on the next `pread` lookup.
        self.ple_pool = None;
        self.ple_pool_for_pinned = false;
        Some(bytes)
    }

    /// True when a unified-memory host-pinned GGUF PLE buffer is currently
    /// held and was not explicitly forced via `MLX_QWEN4_PLE_PIN=1`.
    #[inline]
    pub fn has_releasable_pinned_ple(&self) -> bool {
        #[cfg(any(unix, windows))]
        {
            self.pinned_ple_unified_bytes() > 0
                && self.pinned_ple.is_releasable()
                && ple_pool::ple_pin_env_override() != Some(true)
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    /// Release any host-pinned raw quantized GGUF PLE table so subsequent
    /// lookups fall back to `PlePool` `pread` + `PleRowCache`. Returns `true`
    /// if a pinned buffer was released.
    pub fn unpin_gguf_ple(&mut self) -> bool {
        #[cfg(any(unix, windows))]
        {
            if let Some(bytes) = self.clear_pinned_ple() {
                tracing::info!(
                    target: "mlx_core::qwen4_exp",
                    pinned_mib = bytes / (1 << 20),
                    "Released host-pinned GGUF PLE table; falling back to PlePool pread"
                );
                return true;
            }
            false
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    /// Block until any in-flight clear or critical-pressure release on this
    /// store's pinned PLE slot has finished dropping its `PinnedPleTable` and
    /// unregistering its `CacheLimitCoordinator` reservation.
    #[inline]
    pub fn wait_for_pending_ple_release(&self) {
        #[cfg(any(unix, windows))]
        {
            self.pinned_ple.wait_for_pending_release();
        }
    }

    /// Arm background and turn-path critical memory pressure auto-release for
    /// this store's releasable host-pinned GGUF PLE slot, running one immediate
    /// pressure check so an already-critical host releases right after load.
    pub fn arm_pinned_ple_pressure_release(&self) -> bool {
        #[cfg(any(unix, windows))]
        {
            self.pinned_ple.arm_pressure_release()
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    #[cfg(any(unix, windows))]
    fn gguf_ple_pin_descriptor(
        &self,
    ) -> Option<(PathBuf, u64, ple_pool::InlinePleFormat, usize, usize, usize)> {
        const KEY: &str = "per_layer_token_embd.weight";
        if !self.gguf || self.banks.contains_key(KEY) {
            return None;
        }
        let d = self.tensors.get(KEY)?;
        if d.path.as_os_str().is_empty() || !self.mapped_files.contains_key(&d.path) {
            return None;
        }
        let format = match d.encoding {
            Encoding::Gguf(GgufTensorType::IQ4NL) => ple_pool::InlinePleFormat::Iq4Nl,
            Encoding::Gguf(GgufTensorType::Q8_0) => ple_pool::InlinePleFormat::Q8_0,
            _ => return None,
        };
        let width = d.width().ok()?;
        let total_rows = d.rows().ok()?;
        if width == 0 || !width.is_multiple_of(32) || total_rows == 0 {
            return None;
        }
        let row_bytes = (width / 32) * format.block_bytes();
        if d.row_bytes().ok()? as usize != row_bytes {
            return None;
        }
        Some((
            d.path.clone(),
            d.offset,
            format,
            width,
            row_bytes,
            total_rows,
        ))
    }

    /// Raw quantized byte size of this store's eligible GGUF PLE table if it is
    /// not yet pinned and full-table host pinning was explicitly opted in via
    /// `MLX_QWEN4_PLE_PIN=1`; returns `0` in default `auto` streaming mode,
    /// when disabled via `MLX_QWEN4_PLE_PIN=0`, or when already pinned.
    pub fn gguf_ple_pin_candidate_bytes(&self) -> u64 {
        #[cfg(any(unix, windows))]
        {
            if self.has_pinned_ple() || ple_pool::ple_pin_env_override() != Some(true) {
                return 0;
            }
            let Some((_, _, _, _, row_bytes, total_rows)) = self.gguf_ple_pin_descriptor() else {
                return 0;
            };
            (total_rows as u64)
                .checked_mul(row_bytes as u64)
                .unwrap_or(0)
        }
        #[cfg(not(any(unix, windows)))]
        {
            0
        }
    }

    /// Check whether this store's GGUF PLE table is eligible for explicit
    /// opt-in host-RAM pinning (`MLX_QWEN4_PLE_PIN=1`) without allocating any
    /// buffer or reading any PLE bytes.
    ///
    /// Default `auto` mode (and `MLX_QWEN4_PLE_PIN=0`) always streams through
    /// `PlePool` + bounded `PleRowCache` and returns `false` immediately.
    pub fn can_pin_gguf_ple(&self, _ceiling_override_unified: Option<u64>) -> bool {
        #[cfg(any(unix, windows))]
        {
            if self.has_pinned_ple() {
                return false;
            }
            let env_override = ple_pool::ple_pin_env_override();
            if env_override != Some(true) {
                return false;
            }
            let Some((_, _, _, _, row_bytes, total_rows)) = self.gguf_ple_pin_descriptor() else {
                return false;
            };
            let Some(ple_bytes) = (total_rows as u64).checked_mul(row_bytes as u64) else {
                return false;
            };
            if ple_bytes == 0 {
                return false;
            }
            let phys_bytes = super::memory::host_memory()
                .map(|hm| hm.physical)
                .unwrap_or_else(|_| crate::utils::host::physical_memory().unwrap_or(0));
            if !ple_pool::should_pin_ple(env_override, phys_bytes, 0, ple_bytes) {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp",
                    phys_mib = phys_bytes / (1 << 20),
                    ple_mib = ple_bytes / (1 << 20),
                    "Host-pinned GGUF PLE refused despite MLX_QWEN4_PLE_PIN=1: table exceeds physical host RAM"
                );
                return false;
            }
            true
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    /// Admit explicit opt-in host-RAM GGUF PLE pinning (`MLX_QWEN4_PLE_PIN=1`,
    /// checked via [`Self::can_pin_gguf_ple`]), open the source descriptor, and
    /// publish the in-flight byte reservation in `PINNED_PLE_TOTAL_BYTES` and
    /// (on unified memory) [`crate::cache_limit::CacheLimitCoordinator`] —
    /// without allocating the table buffer or reading any PLE bytes.
    ///
    /// Returns `None` in default `auto` streaming mode or when disabled via
    /// `MLX_QWEN4_PLE_PIN=0`. Callers may invoke this under `pool_growth_lock()`,
    /// immediately release `pool_growth_lock()`, and complete the sequential
    /// read via [`Self::finish_gguf_ple_pin`].
    pub fn prepare_gguf_ple_pin(
        &mut self,
        ceiling_override_unified: Option<u64>,
    ) -> Option<PreparedGgufPlePin> {
        #[cfg(any(unix, windows))]
        {
            let _admission_guard = ple_pool::ple_pin_admission_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !self.can_pin_gguf_ple(ceiling_override_unified) {
                return None;
            }
            let (path, table_offset, format, width, row_bytes, total_rows) =
                self.gguf_ple_pin_descriptor()?;
            let ple_bytes = (total_rows as u64).checked_mul(row_bytes as u64)?;
            if ple_bytes == 0 {
                return None;
            }
            let started = std::time::Instant::now();
            let file = match self.ple_file_for(&path) {
                Ok(f) => f,
                Err(error) => {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp",
                        path = %path.display(),
                        error = %error.reason,
                        "Host-pinned GGUF PLE skipped: could not open PLE descriptor"
                    );
                    return None;
                }
            };
            let releasable = ple_pool::ple_pin_env_override() != Some(true);
            let reservation = ple_pool::reserve_pinned_ple(ple_bytes);
            Some(PreparedGgufPlePin {
                path,
                table_offset,
                format,
                width,
                row_bytes,
                total_rows,
                file,
                reservation,
                releasable,
                started,
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = ceiling_override_unified;
            None
        }
    }

    /// Allocate and sequentially read the raw quantized GGUF PLE table for a
    /// pre-reserved [`PreparedGgufPlePin`] handle, then re-verify
    /// `FileIdentityGuard` and install `self.pinned_ple` **unarmed** (not yet
    /// registered for asynchronous critical-pressure auto-release so callers
    /// such as `Qwen4ExpModel::load` can settle post-pin memory planning before
    /// invoking [`Self::arm_pinned_ple_pressure_release`]). Safe to invoke
    /// OUTSIDE `pool_growth_lock()`. On any error, `prepared` drops and
    /// releases its reservation cleanly.
    pub fn finish_gguf_ple_pin(&mut self, prepared: PreparedGgufPlePin) -> bool {
        #[cfg(any(unix, windows))]
        {
            if self.has_pinned_ple() {
                return false;
            }
            let PreparedGgufPlePin {
                path,
                table_offset,
                format,
                width,
                row_bytes,
                total_rows,
                file,
                reservation,
                releasable,
                started,
            } = prepared;
            let ple_bytes = reservation.bytes();
            match ple_pool::PinnedPleTable::load_from_file_with_reservation(
                &file,
                path.clone(),
                table_offset,
                format,
                width,
                row_bytes,
                total_rows,
                reservation,
            ) {
                Ok(pinned) => {
                    // Re-verify `FileIdentityGuard` after the multi-chunk read so
                    // an in-place checkpoint overwrite mid-read never publishes a
                    // torn PLE snapshot.
                    if let Err(error) = self.ple_file_for(&path) {
                        tracing::warn!(
                            target: "mlx_core::qwen4_exp",
                            path = %path.display(),
                            error = %error.reason,
                            "Host-pinned GGUF PLE discarded: checkpoint changed during sequential load"
                        );
                        return false;
                    }
                    let bytes = pinned.bytes();
                    self.count_bytes_read(bytes as u64);
                    self.pinned_ple
                        .install_unarmed(Arc::new(pinned), releasable);
                    // Drop any pre-existing `PleRowCache`-backed pool so a
                    // subsequent >64-row pinned batch builds a 0-MiB worker pool.
                    self.ple_pool = None;
                    self.ple_pool_for_pinned = false;
                    tracing::info!(
                        target: "mlx_core::qwen4_exp",
                        pinned_mib = bytes / (1 << 20),
                        format = ?format,
                        width,
                        total_rows,
                        elapsed_ms = started.elapsed().as_millis() as u64,
                        "Host-pinned raw quantized GGUF PLE table in RAM"
                    );
                    true
                }
                Err(error) => {
                    tracing::warn!(
                        target: "mlx_core::qwen4_exp",
                        path = %path.display(),
                        ple_mib = ple_bytes / (1 << 20),
                        error = %error,
                        "Host-pinned GGUF PLE load failed; falling back to PlePool pread"
                    );
                    false
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = prepared;
            false
        }
    }

    /// Check whether explicit opt-in host-RAM GGUF PLE pinning
    /// (`MLX_QWEN4_PLE_PIN=1`, via [`Self::can_pin_gguf_ple`]) is admitted and,
    /// if so, sequentially load, pin, and arm critical-pressure release for the
    /// raw quantized GGUF PLE table in host RAM. Returns `false` without
    /// reading in default `auto` streaming mode, and `true` if the table
    /// remains pinned afterwards.
    pub fn maybe_pin_gguf_ple_with_ceiling(
        &mut self,
        ceiling_override_unified: Option<u64>,
    ) -> bool {
        let pinned = self
            .prepare_gguf_ple_pin(ceiling_override_unified)
            .is_some_and(|prepared| self.finish_gguf_ple_pin(prepared));
        if pinned {
            self.arm_pinned_ple_pressure_release();
        }
        pinned && self.pinned_ple_bytes() > 0
    }

    /// Unconditionally host-pin `per_layer_token_embd.weight` for unit tests
    /// (bypassing the `MLX_QWEN4_PLE_PIN=1` opt-in gate). Returns `Ok(true)` if
    /// pinned, `Ok(false)` if this store has no eligible mapped inline GGUF PLE
    /// table.
    #[cfg(all(any(unix, windows), any(test, feature = "test-hooks")))]
    pub fn pin_gguf_ple_for_test(&mut self) -> Result<bool> {
        self.pin_gguf_ple_with_releasable_for_test(ple_pool::ple_pin_env_override() != Some(true))
    }

    /// Unconditionally host-pin `per_layer_token_embd.weight` for unit tests
    /// with an explicit `releasable` flag (`false` simulates `MLX_QWEN4_PLE_PIN=1`).
    #[cfg(all(any(unix, windows), any(test, feature = "test-hooks")))]
    pub fn pin_gguf_ple_with_releasable_for_test(&mut self, releasable: bool) -> Result<bool> {
        let Some((path, table_offset, format, width, row_bytes, total_rows)) =
            self.gguf_ple_pin_descriptor()
        else {
            return Ok(false);
        };
        let file = self.ple_file_for(&path)?;
        let pinned = ple_pool::PinnedPleTable::load_from_file(
            &file,
            path.clone(),
            table_offset,
            format,
            width,
            row_bytes,
            total_rows,
        )
        .map_err(err)?;
        self.ple_file_for(&path)?;
        self.count_bytes_read(pinned.bytes() as u64);
        self.pinned_ple.install(Arc::new(pinned), releasable);
        self.ple_pool = None;
        self.ple_pool_for_pinned = false;
        Ok(true)
    }

    /// Unconditionally host-pin `per_layer_token_embd.weight` for unit tests as
    /// an **unarmed** releasable slot (not yet registered for critical-pressure
    /// auto-release until [`Self::arm_pinned_ple_pressure_release`] is called).
    #[cfg(all(any(unix, windows), any(test, feature = "test-hooks")))]
    pub fn pin_gguf_ple_unarmed_releasable_for_test(&mut self) -> Result<bool> {
        let Some((path, table_offset, format, width, row_bytes, total_rows)) =
            self.gguf_ple_pin_descriptor()
        else {
            return Ok(false);
        };
        let file = self.ple_file_for(&path)?;
        let pinned = ple_pool::PinnedPleTable::load_from_file(
            &file,
            path.clone(),
            table_offset,
            format,
            width,
            row_bytes,
            total_rows,
        )
        .map_err(err)?;
        self.ple_file_for(&path)?;
        self.count_bytes_read(pinned.bytes() as u64);
        self.pinned_ple.install_unarmed(Arc::new(pinned), true);
        self.ple_pool = None;
        self.ple_pool_for_pinned = false;
        Ok(true)
    }

    /// Re-run host-RAM GGUF PLE pin gating (`MLX_QWEN4_PLE_PIN`) in unit tests
    /// (e.g. under `scoped_ple_pin_override` and `scoped_test_host`).
    #[cfg(all(any(unix, windows), any(test, feature = "test-hooks")))]
    pub fn maybe_pin_gguf_ple_for_test(&mut self) {
        let _ = self.maybe_pin_gguf_ple_with_ceiling(None);
    }

    /// Test helper: inspect this store's `PlePool` row-cache capacity in rows
    /// (lazily creating or rebuilding `ple_pool()` as needed).
    #[cfg(all(any(unix, windows), any(test, feature = "test-hooks")))]
    pub fn ple_pool_row_cache_capacity_for_test(&mut self) -> Result<usize> {
        Ok(self.ple_pool()?.row_cache_capacity_rows())
    }

    /// Test helper: clone the store's currently pinned [`ple_pool::PinnedPleTable`]
    /// to simulate an in-flight reader during critical-pressure auto-release.
    #[cfg(all(any(unix, windows), any(test, feature = "test-hooks")))]
    pub fn pinned_ple_table_for_test(&self) -> Option<Arc<ple_pool::PinnedPleTable>> {
        self.pinned_ple.get()
    }

    #[cfg(any(unix, windows))]
    pub(super) fn ple_pool(&mut self) -> Result<Arc<ple_pool::PlePool>> {
        let pinned_now = self.has_pinned_ple();
        if self.ple_pool.is_some() && self.ple_pool_for_pinned && !pinned_now {
            // `PinnedPleSlot` was auto-released under critical memory pressure:
            // drop the 0-MiB pinned-mode pool so it rebuilds below with
            // `default_ple_cache_mb()` instead of staying stuck with no row cache.
            self.ple_pool = None;
            self.ple_pool_for_pinned = false;
        }
        if let Some(pool) = &self.ple_pool {
            return Ok(Arc::clone(pool));
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let allow_workers = true;
        #[cfg(any(test, feature = "test-hooks"))]
        let allow_workers = self.row_readers;
        let workers = if allow_workers {
            ple_pool::default_worker_count()
        } else {
            0
        };
        let cache_mb = if pinned_now {
            0
        } else {
            ple_pool::default_ple_cache_mb()
        };
        let stats = Some(Arc::clone(&self.lookup));
        let pool = match ple_pool::PlePool::new_with_cache_mb_and_stats(
            workers,
            cache_mb,
            stats.clone(),
        ) {
            Ok(pool) => Arc::new(pool),
            Err(spawn_err) if workers > 0 => {
                tracing::warn!(
                    target: "mlx_core::qwen4_exp",
                    workers,
                    error = %spawn_err,
                    "PLE worker pool spawn failed; falling back to calling-thread inline decode"
                );
                Arc::new(
                    ple_pool::PlePool::new_with_cache_mb_and_stats(0, cache_mb, stats)
                        .map_err(err)?,
                )
            }
            Err(spawn_err) => return Err(err(spawn_err)),
        };
        self.ple_pool = Some(Arc::clone(&pool));
        self.ple_pool_for_pinned = pinned_now;
        Ok(pool)
    }

    #[cfg(any(unix, windows))]
    fn map_ple_files(&mut self) {
        let mut ranges: Vec<(PathBuf, u64, usize)> = Vec::new();
        let table_len = |t: &Tensor| -> usize {
            t.rows()
                .ok()
                .zip(t.row_bytes().ok())
                .and_then(|(r, rb)| (r as u64).checked_mul(rb))
                .and_then(|b| usize::try_from(b).ok())
                .unwrap_or(0)
        };
        #[cfg(any(unix, windows))]
        if let Some(t) = self.tensors.get("per_layer_token_embd.weight")
            && !t.path.as_os_str().is_empty()
        {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                self.ple_files.entry(t.path.clone())
            {
                match Self::open_ple_file(entry.key()) {
                    Ok(file) => {
                        if let Ok(guard) = crate::moe_stream::row_io::FileIdentityGuard::capture(
                            entry.key().clone(),
                            &file,
                        ) {
                            self.ple_file_guards
                                .insert(entry.key().clone(), Arc::new(guard));
                        }
                        entry.insert(file);
                    }
                    Err(error) => {
                        tracing::debug!(
                            path = %entry.key().display(),
                            %error,
                            "Qwen4 dedicated PLE pread descriptor unavailable"
                        );
                    }
                }
            }
            ranges.push((t.path.clone(), t.offset, table_len(t)));
        }
        for (name, tensor) in &self.tensors {
            if name.contains(".ple_embedding.ngram_embedding.")
                && !tensor.path.as_os_str().is_empty()
                && (matches!(tensor.encoding, Encoding::SafeFp8E4M3(_))
                    || matches!(
                        &tensor.encoding,
                        Encoding::Safe(dt) if matches!(dt.as_str(), "F8_E4M3" | "BF16" | "F16")
                    ))
            {
                ranges.push((tensor.path.clone(), tensor.offset, table_len(tensor)));
            }
        }
        ranges.sort();
        ranges.dedup();
        for (ple_path, offset, len) in ranges {
            let mapped = match self.mapped_files.entry(ple_path) {
                std::collections::hash_map::Entry::Occupied(entry) => Some(Arc::clone(entry.get())),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    match MappedFile::open(entry.key()) {
                        Ok(Some(mapped)) => Some(Arc::clone(entry.insert(Arc::new(mapped)))),
                        Ok(None) => None,
                        Err(error) => {
                            tracing::debug!(
                                path = %entry.key().display(),
                                %error,
                                "Qwen4 PLE mmap unavailable; falling back to pread"
                            );
                            None
                        }
                    }
                }
            };
            if let Some(mapped) = mapped {
                mapped.advise_random(offset, len);
            }
        }
        self.ple_files_mapped = true;
    }

    /// Collect and coalesce contiguous `[start, end)` byte spans per physical
    /// `mmap`-backed safetensors file for all demand-fetched PLE n-gram weight
    /// tensors (`*.ple_embedding.ngram_embedding.*.weight`), excluding non-PLE
    /// tensors and scalar scales. Returns `(coalesced_spans, total_bytes)`.
    #[cfg(any(unix, windows))]
    pub fn safe_ple_prewarm_spans(&self) -> (Vec<(Arc<MappedFile>, u64, u64)>, u64) {
        let mut by_path: std::collections::BTreeMap<&Path, Vec<(u64, u64)>> =
            std::collections::BTreeMap::new();
        for (name, tensor) in &self.tensors {
            if !name.contains(".ple_embedding.ngram_embedding.")
                || !name.ends_with(".weight")
                || self.banks.contains_key(name)
                || tensor.path.as_os_str().is_empty()
            {
                continue;
            }
            let is_safe_ple_encoding = matches!(tensor.encoding, Encoding::SafeFp8E4M3(_))
                || matches!(
                    &tensor.encoding,
                    Encoding::Safe(dt) if matches!(dt.as_str(), "F8_E4M3" | "BF16" | "F16")
                );
            if !is_safe_ple_encoding {
                continue;
            }
            let Some(mapped) = self.mapped_files.get(&tensor.path) else {
                continue;
            };
            let len = tensor
                .rows()
                .ok()
                .zip(tensor.row_bytes().ok())
                .and_then(|(r, rb)| (r as u64).checked_mul(rb))
                .unwrap_or(0);
            if len == 0 {
                continue;
            }
            let max_end = mapped.len() as u64;
            let start = tensor.offset.min(max_end);
            let end = tensor.offset.saturating_add(len).min(max_end);
            if start < end {
                by_path
                    .entry(tensor.path.as_path())
                    .or_default()
                    .push((start, end));
            }
        }
        let mut out: Vec<(Arc<MappedFile>, u64, u64)> = Vec::new();
        let mut total_bytes = 0u64;
        for (path, spans) in by_path {
            let Some(mapped) = self.mapped_files.get(path) else {
                continue;
            };
            for (start, end) in coalesce_byte_spans(spans) {
                total_bytes = total_bytes.saturating_add(end - start);
                out.push((Arc::clone(mapped), start, end));
            }
        }
        (out, total_bytes)
    }

    /// Mark a prefill pass active on this store so any background safetensors
    /// PLE pre-warmer yields between 64 MiB chunks until the returned guard drops.
    pub(super) fn enter_active_prefill(&self) -> PrefillWarmPauseGuard {
        self.ple_warm_active_prefills.fetch_add(1, Ordering::AcqRel);
        PrefillWarmPauseGuard {
            active_prefills: Arc::clone(&self.ple_warm_active_prefills),
        }
    }

    /// Spawn a cancelable background thread to sequentially pre-warm
    /// `mmap`-backed safetensors PLE shards in [`SAFE_PLE_WARM_CHUNK_BYTES`]
    /// chunks into clean OS page-cache / Standby RAM on high-RAM hosts
    /// (`>= 96 GiB` physical and `>= ple_total_bytes + 24 GiB` available, or
    /// `MLX_QWEN4_PLE_WARM=1`). Called after load admission, weight loading,
    /// and KV pool setup succeed so rejected loads submit zero I/O and warmup
    /// never competes with initial weight loading.
    pub(super) fn maybe_start_safe_ple_prewarm(&self) {
        #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
        {
            if self.gguf {
                return;
            }
            let (spans, total_bytes) = self.safe_ple_prewarm_spans();
            if total_bytes < SAFE_PLE_WARM_MIN_BYTES || spans.is_empty() {
                return;
            }
            let env_override = safe_ple_warm_env_override();
            let (phys_bytes, avail_bytes) = match super::memory::host_memory() {
                Ok(hm) => (hm.physical, hm.available()),
                Err(error) => {
                    if env_override.is_none() {
                        tracing::debug!(
                            target: "mlx_core::qwen4_exp",
                            error = %error.reason,
                            "Skipping automatic safetensors PLE pre-warm: post-admission host_memory() failed"
                        );
                    }
                    (0, 0)
                }
            };
            if !should_prewarm_safe_ple(env_override, phys_bytes, avail_bytes, total_bytes) {
                return;
            }
            let cancel = self.ple_warm_cancel.token();
            let active_prefills = Arc::clone(&self.ple_warm_active_prefills);
            let total_gib = total_bytes as f64 / (1u64 << 30) as f64;
            let span_count = spans.len();
            tracing::debug!(
                target: "mlx_core::qwen4_exp",
                spans = span_count,
                total_gib = format_args!("{total_gib:.2}"),
                phys_gib = format_args!("{:.2}", phys_bytes as f64 / (1u64 << 30) as f64),
                avail_gib = format_args!("{:.2}", avail_bytes as f64 / (1u64 << 30) as f64),
                "Starting background sequential pre-warm of mmap safetensors PLE shards"
            );
            let spawned = std::thread::Builder::new()
                .name("qwen4-ple-warm".to_string())
                .spawn(move || {
                    #[cfg(windows)]
                    win_mmap::enter_background_io_priority();
                    let started = std::time::Instant::now();
                    let (requested_bytes, cancelled) = run_safe_ple_prewarm_pausable(
                        spans,
                        SAFE_PLE_WARM_CHUNK_BYTES,
                        &cancel,
                        Some(&active_prefills),
                    );
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    let requested_gib = requested_bytes as f64 / (1u64 << 30) as f64;
                    tracing::debug!(
                        target: "mlx_core::qwen4_exp",
                        elapsed_ms,
                        requested_gib = format_args!("{requested_gib:.2}"),
                        cancelled,
                        "Background sequential pre-warm of mmap safetensors PLE shards finished"
                    );
                });
            if let Err(error) = spawned {
                tracing::debug!(
                    target: "mlx_core::qwen4_exp",
                    %error,
                    "Failed to spawn qwen4-ple-warm background thread"
                );
            }
        }
    }

    /// True when every PLE table in this store is served directly via
    /// `PlePool` / `mmap` (inline Unix `IQ4_NL` / `Q8_0` `per_layer_token_embd.weight`
    /// or Unix/Windows `mmap`-backed FP8/BF16/F16 `.ple_embedding.ngram_embedding.*`
    /// shards) without populating the decoded-row LRU (`self.cache`).
    pub fn ple_served_inline(&self) -> bool {
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
        #[cfg(any(unix, windows))]
        {
            let file_ok = |path: &Path| -> bool {
                if self.ple_files_mapped {
                    self.mapped_files.contains_key(path)
                } else {
                    !path.as_os_str().is_empty()
                }
            };
            if let Some(d) = self.tensors.get("per_layer_token_embd.weight") {
                let block_bytes = match d.encoding {
                    Encoding::Gguf(GgufTensorType::IQ4NL) => 18usize,
                    Encoding::Gguf(GgufTensorType::Q8_0) => 34usize,
                    _ => return false,
                };
                let Ok(width) = d.width() else {
                    return false;
                };
                let Ok(row_bytes) = d.row_bytes() else {
                    return false;
                };
                return width.is_multiple_of(32)
                    && row_bytes as usize == (width / 32) * block_bytes
                    && file_ok(&d.path);
            }
            let mut found_safe_ple = false;
            for (name, d) in &self.tensors {
                if !name.contains(".ple_embedding.ngram_embedding.") || !name.ends_with(".weight") {
                    continue;
                }
                found_safe_ple = true;
                let elem_bytes = match &d.encoding {
                    Encoding::SafeFp8E4M3(_) => 1usize,
                    Encoding::Safe(dt) if dt == "F8_E4M3" => 1usize,
                    Encoding::Safe(dt) if matches!(dt.as_str(), "BF16" | "F16") => 2usize,
                    _ => return false,
                };
                let Ok(width) = d.width() else {
                    return false;
                };
                let Ok(row_bytes) = d.row_bytes() else {
                    return false;
                };
                if row_bytes == 0
                    || row_bytes as usize != width.saturating_mul(elem_bytes)
                    || !file_ok(&d.path)
                {
                    return false;
                }
            }
            found_safe_ple
        }
    }

    #[cfg(all(any(test, feature = "test-hooks"), any(unix, windows)))]
    pub fn clear_mapped_files_for_test(&mut self) {
        #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
        self.ple_warm_cancel.cancel();
        self.mapped_files.clear();
    }

    /// Disable or re-enable MTP expert-bank budgeting, building, and readiness
    /// without clearing `inline_mtp_block`. Used when DFlash2 takes precedence
    /// over an inline `blk.{L}` or auxiliary MTP head (and toggled back to
    /// `false` if auto-draft fallback drops the draft).
    pub fn set_mtp_disabled(&mut self, disabled: bool) {
        self.mtp_disabled = disabled;
    }

    /// True when every MTP routed-expert bank expected by this checkpoint
    /// (inline `blk.{L}.ffn_*_exps.weight` or auxiliary `mtp.layers.0.mlp.experts.*`)
    /// is installed and resident in `self.banks`.
    pub fn mtp_banks_ready(&self) -> bool {
        if self.mtp_disabled {
            return false;
        }
        let names = self.mtp_expert_bank_names();
        !names.is_empty()
            && names
                .iter()
                .all(|name| self.tensors.contains_key(name) && self.banks.contains_key(name))
    }

    /// The tensors' descriptors and nothing else: no pack sweep, no payload.
    pub fn open_descriptors(path: &Path) -> Result<Self> {
        let cache_limit = CACHE_BYTES;
        let mut s = Self {
            #[cfg(any(test, feature = "test-hooks"))]
            fixture: false,
            tensors: HashMap::new(),
            gguf: path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
            inline_mtp_block: None,
            mtp_disabled: false,
            decision_only: false,
            metadata: HashMap::new(),
            cache: HashMap::new(),
            order: VecDeque::new(),
            recency: HashMap::new(),
            clock: 0,
            protected: HashSet::new(),
            protected_bytes: 0,
            cache_bytes: 0,
            cache_limit,
            plan: super::memory::Plan {
                budget: cache_limit,
                hot_bytes: 0,
                available_bytes: None,
                physical_bytes: None,
                resident_bank_bytes: Default::default(),
                partial_expert_slots: 0,
                direct: false,
                partial_direct_gate: false,
                direct_bytes: 0,
                direct_layers: 0,
                bank_budget: 0,
                live_non_reclaimable: 0,
                host: None,
                anonymous_need: 0,
                self_mlx_bytes: 0,
            },
            banks: HashMap::new(),
            bank_bytes: 0,
            mtp_banks_declined: false,
            draft_bank_budget: 0,
            paired_banks: HashMap::new(),
            dense_cache: HashMap::new(),
            cuda_raw_rows: HashMap::new(),
            cuda_raw_rows_order: VecDeque::new(),
            cuda_raw_rows_bytes: 0,
            file_paths: HashMap::new(),
            slots: HashMap::new(),
            direct_fill: None,
            direct_fill_remaining: 0,
            direct_error: None,
            direct_fill_pass: false,
            preloaded: HashMap::new(),
            deferred_reduction_layer: None,
            slot_capacity: None,
            slot_bank_budget: None,
            store_plan: None,
            active_ceiling: None,
            slot_bytes: 0,
            slot_upload_bytes: 0,
            slot_hits: 0,
            slot_misses: 0,
            growth_bytes: 0,
            bytes_read: 0,
            peak_cache_bytes: 0,
            gguf_source: None,
            safe_identity: None,
            index_overlay_lead: None,
            index_overlay_digest: None,
            checkpoint_identity_with_overlay: None,
            index_overlay_snapshot: None,
            slot_fill: None,
            pending_fill: None,
            #[cfg(any(test, feature = "test-hooks"))]
            no_fill_ahead: false,
            #[cfg(any(test, feature = "test-hooks"))]
            old_slot_fill: false,
            #[cfg(any(test, feature = "test-hooks"))]
            fill_batch_bytes: None,
            #[cfg(any(test, feature = "test-hooks"))]
            fail_fill_batch: None,
            #[cfg(any(test, feature = "test-hooks"))]
            slot_fill_builds: [0; 2],
            #[cfg(any(test, feature = "test-hooks"))]
            direct_gguf: true,
            #[cfg(any(test, feature = "test-hooks"))]
            direct_read_windows: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            layer_leases: HashMap::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            expert_fills: HashMap::new(),
            files: HashMap::new(),
            #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
            ple_warm_cancel: PleWarmCancelGuard::new(),
            ple_warm_active_prefills: Arc::new(AtomicUsize::new(0)),
            #[cfg(any(unix, windows))]
            mapped_files: HashMap::new(),
            #[cfg(any(unix, windows))]
            ple_files_mapped: false,
            #[cfg(any(unix, windows))]
            safe_ple_pool: None,
            #[cfg(any(unix, windows))]
            ple_files: HashMap::new(),
            #[cfg(any(unix, windows))]
            ple_file_guards: HashMap::new(),
            #[cfg(any(unix, windows))]
            ple_pool: None,
            #[cfg(any(unix, windows))]
            ple_pool_for_pinned: false,
            #[cfg(any(unix, windows))]
            pinned_ple: ple_pool::PinnedPleSlot::new_empty(),
            #[cfg(any(unix, windows))]
            ple_prefetch_gen: 0,
            rows: None,
            rows_pending: Arc::default(),
            #[cfg(any(test, feature = "test-hooks"))]
            row_readers: true,
            #[cfg(any(test, feature = "test-hooks"))]
            single_row_projections: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            vector_windows: Vec::new(),
            lookup: Arc::default(),
            live: Arc::default(),
            window_banks: HashMap::new(),
            row_bank: HashMap::new(),
            next_window_bank: 0,
            nvfp4_shards: Vec::new(),
            nvfp4_experts: Vec::new(),
            nvfp4_banks: Vec::new(),
        };
        if s.gguf {
            s.index_gguf(path)?;
        } else {
            s.index_safe(path)?;
        }
        if s.tensors.is_empty() && !s.has_any_nvfp4_experts() {
            return Err(err("No model tensors found"));
        }
        Ok(s)
    }
    pub fn cache_budget(&self) -> u64 {
        self.cache_limit
    }
    fn touch(&mut self, key: (String, usize, usize)) {
        self.clock += 1;
        self.recency.insert(key.clone(), self.clock);
        self.order.push_back((key, self.clock));
        // Lazy recency updates avoid scanning thousands of cached experts on
        // every hit. Periodic compaction bounds metadata without GPU work.
        if self.order.len() > (self.cache.len() * 2).max(64) {
            self.order
                .retain(|(key, stamp)| self.recency.get(key) == Some(stamp));
        }
    }
    pub fn evict_to(&mut self, target: u64) -> Result<()> {
        #[cfg(any(unix, windows))]
        if target == 0 {
            if let Some(pool) = &self.ple_pool {
                pool.evict_to(0);
            }
            let _ = self.clear_pinned_ple();
        }
        while self.cache_bytes > target {
            let Some((old, stamp)) = self.order.pop_front() else {
                return Err(err(
                    "Protected Qwen4 weights leave insufficient staging space",
                ));
            };
            if self.recency.get(&old) != Some(&stamp) {
                continue;
            }
            self.recency.remove(&old);
            if let Some((_, freed)) = self.uncache(&old)? {
                self.cache_bytes -= freed;
                if old.2 == 1 {
                    LookupStats::count(&self.lookup.evicted_rows);
                    self.lookup
                        .evicted_row_bytes
                        .fetch_add(freed, Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }
    /// Drop a cache entry and return it with the bytes its removal released:
    /// a row view of a window's buffer releases that buffer's bytes with the
    /// last view and nothing before, every other entry its own bytes.
    pub(super) fn uncache(
        &mut self,
        key: &(String, usize, usize),
    ) -> Result<Option<(Arc<Weight>, u64)>> {
        let Some(w) = self.cache.remove(key) else {
            return Ok(None);
        };
        let freed = match self.row_bank.remove(key) {
            Some(id) => {
                let bank = self
                    .window_banks
                    .get_mut(&id)
                    .ok_or_else(|| err("Qwen4 decoded row names a released window buffer"))?;
                bank.views -= 1;
                if bank.views == 0 {
                    let bytes = bank.bytes;
                    self.window_banks.remove(&id);
                    bytes
                } else {
                    0
                }
            }
            None => w.bytes()?,
        };
        Ok(Some((w, freed)))
    }
    pub fn has_nvfp4_experts(&self, layer: usize) -> bool {
        self.nvfp4_experts.get(layer).is_some_and(Option::is_some)
    }

    pub(crate) fn has_any_nvfp4_experts(&self) -> bool {
        self.nvfp4_experts.iter().any(Option::is_some)
    }

    pub(crate) fn nvfp4_expert_layer_count(&self) -> usize {
        self.nvfp4_experts.iter().filter(|p| p.is_some()).count()
    }

    pub(crate) fn nvfp4_expert_layer_plan(&self, layer: usize) -> Option<&Nvfp4ExpertLayerPlan> {
        self.nvfp4_experts.get(layer).and_then(Option::as_ref)
    }

    pub fn nvfp4_expert_bytes(&self) -> u64 {
        self.nvfp4_experts
            .iter()
            .flatten()
            .fold(0u64, |acc, plan| acc.saturating_add(plan.gpu_bytes()))
    }

    pub(crate) fn largest_nvfp4_expert_layer_bytes(&self) -> u64 {
        self.nvfp4_experts
            .iter()
            .flatten()
            .map(Nvfp4ExpertLayerPlan::gpu_bytes)
            .max()
            .unwrap_or(0)
    }

    pub fn nvfp4_bank(&self, layer: usize) -> Option<&Nvfp4ExpertBank> {
        self.nvfp4_banks.get(layer).and_then(Option::as_ref)
    }

    fn insert_canonical(&mut self, name: String, t: Tensor, file_len: u64) -> Result<()> {
        let elements = t
            .shape
            .iter()
            .try_fold(1usize, |a, &b| if b == 0 { None } else { a.checked_mul(b) });
        if elements.is_none()
            || t.shape.is_empty()
            || t.shape.len() > 5
            || t.bytes == 0
            || t.offset
                .checked_add(t.bytes)
                .is_none_or(|end| end > file_len)
        {
            return Err(err(format!("Invalid/truncated SSD tensor {name}")));
        }
        if !t.bytes.is_multiple_of(t.rows()? as u64) {
            return Err(err(format!("Unaligned SSD rows: {name}")));
        }
        if self.tensors.insert(name.clone(), t).is_some() {
            return Err(err(format!("Duplicate tensor {name}")));
        }
        Ok(())
    }

    fn insert(&mut self, name: String, mut t: Tensor) -> Result<()> {
        let file_len = fs::metadata(&t.path).map_or(0, |f| f.len());
        let elements = t
            .shape
            .iter()
            .try_fold(1usize, |a, &b| if b == 0 { None } else { a.checked_mul(b) });
        if elements.is_none()
            || t.shape.is_empty()
            || t.shape.len() > 5
            || t.bytes == 0
            || t.offset
                .checked_add(t.bytes)
                .is_none_or(|end| end > file_len)
        {
            return Err(err(format!("Invalid/truncated SSD tensor {name}")));
        }
        if !t.bytes.is_multiple_of(t.rows()? as u64) {
            return Err(err(format!("Unaligned SSD rows: {name}")));
        }
        // Relative, absolute and symlink aliases must share one source
        // identity and one descriptor. Resolve once while indexing.
        t.path = t.path.canonicalize().map_err(err)?;
        if self.tensors.insert(name.clone(), t).is_some() {
            return Err(err(format!("Duplicate tensor {name}")));
        }
        Ok(())
    }

    fn index_safe(&mut self, dir: &Path) -> Result<()> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Nvfp4Proj {
            Gate = 0,
            Up = 1,
            Down = 2,
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Nvfp4Field {
            Weight,
            WeightScale,
            WeightScale2,
            InputScale,
        }
        fn parse_nvfp4_key(name: &str) -> Option<(usize, usize, Nvfp4Proj, Nvfp4Field)> {
            let rest = name.strip_prefix("layers.")?;
            let (layer_s, rest) = rest.split_once(".mlp.experts.")?;
            let layer: usize = layer_s.parse().ok()?;
            let (expert_s, rest) = rest.split_once('.')?;
            let expert: usize = expert_s.parse().ok()?;
            let (proj_s, field_s) = rest.split_once('.')?;
            let proj = match proj_s {
                "gate_proj" => Nvfp4Proj::Gate,
                "up_proj" => Nvfp4Proj::Up,
                "down_proj" => Nvfp4Proj::Down,
                _ => return None,
            };
            let field = match field_s {
                "weight" => Nvfp4Field::Weight,
                "weight_scale" => Nvfp4Field::WeightScale,
                "weight_scale_2" => Nvfp4Field::WeightScale2,
                "input_scale" => Nvfp4Field::InputScale,
                _ => return None,
            };
            Some((layer, expert, proj, field))
        }

        #[derive(Default)]
        struct ProjBuilder {
            weight_shape: Option<[usize; 2]>,
            scale_shape: Option<[usize; 2]>,
            weights: Vec<Option<Nvfp4Span>>,
            scales: Vec<Option<Nvfp4Span>>,
            outer_scales: Vec<Option<Nvfp4Span>>,
        }
        impl ProjBuilder {
            fn ensure_len(&mut self, expert: usize) {
                let need = expert + 1;
                if self.weights.len() < need {
                    self.weights.resize(need, None);
                }
                if self.scales.len() < need {
                    self.scales.resize(need, None);
                }
                if self.outer_scales.len() < need {
                    self.outer_scales.resize(need, None);
                }
            }
            fn insert_span(
                slot: &mut Option<Nvfp4Span>,
                span: Nvfp4Span,
                name: &str,
            ) -> Result<()> {
                if slot.replace(span).is_some() {
                    return Err(err(format!("Duplicate NVFP4 expert tensor {name}")));
                }
                Ok(())
            }
            fn finalize(
                self,
                layer: usize,
                proj_name: &str,
                expected_experts: usize,
                expected_out: usize,
                expected_in: usize,
            ) -> Result<Nvfp4ExpertProjPlan> {
                if expected_experts == 0
                    || expected_out == 0
                    || expected_in == 0
                    || !expected_in.is_multiple_of(16)
                {
                    return Err(err(format!(
                        "Invalid NVFP4 expert dimensions at layer {layer} {proj_name}: E={expected_experts}, N={expected_out}, K={expected_in}"
                    )));
                }
                let expected_w = [expected_out, expected_in / 2];
                let expected_s = [expected_out, expected_in / 16];
                if self.weight_shape != Some(expected_w) {
                    return Err(err(format!(
                        "NVFP4 layer {layer} {proj_name}.weight shape {:?} != expected {expected_w:?}",
                        self.weight_shape
                    )));
                }
                if self.scale_shape != Some(expected_s) {
                    return Err(err(format!(
                        "NVFP4 layer {layer} {proj_name}.weight_scale shape {:?} != expected {expected_s:?}",
                        self.scale_shape
                    )));
                }
                if self.weights.len() != expected_experts
                    || self.scales.len() != expected_experts
                    || self.outer_scales.len() != expected_experts
                {
                    return Err(err(format!(
                        "NVFP4 layer {layer} {proj_name} expert count mismatch (expected {expected_experts})"
                    )));
                }
                let weights: Vec<Nvfp4Span> = self
                    .weights
                    .into_iter()
                    .enumerate()
                    .map(|(e, s)| {
                        s.ok_or_else(|| {
                            err(format!(
                                "Missing NVFP4 tensor layers.{layer}.mlp.experts.{e}.{proj_name}.weight"
                            ))
                        })
                    })
                    .collect::<Result<_>>()?;
                let scales: Vec<Nvfp4Span> = self
                    .scales
                    .into_iter()
                    .enumerate()
                    .map(|(e, s)| {
                        s.ok_or_else(|| {
                            err(format!(
                                "Missing NVFP4 tensor layers.{layer}.mlp.experts.{e}.{proj_name}.weight_scale"
                            ))
                        })
                    })
                    .collect::<Result<_>>()?;
                let outer_scales: Vec<Nvfp4Span> = self
                    .outer_scales
                    .into_iter()
                    .enumerate()
                    .map(|(e, s)| {
                        s.ok_or_else(|| {
                            err(format!(
                                "Missing NVFP4 tensor layers.{layer}.mlp.experts.{e}.{proj_name}.weight_scale_2"
                            ))
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(Nvfp4ExpertProjPlan {
                    out_dim: expected_out,
                    in_dim: expected_in,
                    weights,
                    scales,
                    outer_scales,
                })
            }
        }

        #[derive(Default)]
        struct LayerBuilder {
            projs: [ProjBuilder; 3],
        }

        struct HeaderVisitor<'a> {
            store: &'a mut Store,
            canon: &'a PathBuf,
            file_idx: u16,
            file_len: u64,
            data_base: u64,
            nvfp4: &'a mut HashMap<usize, LayerBuilder>,
            mxfp8_scales: &'a mut HashMap<String, (SafeMxfp8Scales, [usize; 2])>,
            error: Option<Error>,
        }

        impl<'de> serde::de::Visitor<'de> for HeaderVisitor<'_> {
            type Value = ();

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a safetensors JSON header object")
            }

            fn visit_map<M>(mut self, mut map: M) -> std::result::Result<(), M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                while let Some(raw_name) = map.next_key::<String>()? {
                    if raw_name == "__metadata__" {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        continue;
                    }
                    let d: SafeDescriptor = map.next_value()?;
                    if self.error.is_some() {
                        continue;
                    }
                    if let Err(e) = self.handle_entry(raw_name, d) {
                        self.error = Some(e);
                    }
                }
                if let Some(e) = self.error {
                    return Err(serde::de::Error::custom(e.reason));
                }
                Ok(())
            }
        }

        impl HeaderVisitor<'_> {
            fn handle_entry(&mut self, raw_name: String, mut d: SafeDescriptor) -> Result<()> {
                let size: u64 = match d.dtype.as_str() {
                    "U8" | "F8_E4M3" => 1,
                    "BF16" | "F16" => 2,
                    "F32" | "U32" => 4,
                    "I64" => 8,
                    other => {
                        return Err(err(format!("Unsupported SSD safetensors dtype {other}")));
                    }
                };
                let bytes = d
                    .shape
                    .iter()
                    .try_fold(size, |a: u64, &b| a.checked_mul(b as u64))
                    .ok_or_else(|| err("Tensor size overflow"))?;
                if d.data_offsets[1].checked_sub(d.data_offsets[0]) != Some(bytes) {
                    return Err(err(format!("Invalid byte span for {raw_name}")));
                }
                let offset = self
                    .data_base
                    .checked_add(d.data_offsets[0])
                    .ok_or_else(|| err("Tensor offset overflow"))?;
                if offset
                    .checked_add(bytes)
                    .is_none_or(|end| end > self.file_len)
                {
                    return Err(err(format!("Invalid/truncated SSD tensor {raw_name}")));
                }
                let stripped = raw_name
                    .strip_prefix("model.language_model.")
                    .or_else(|| raw_name.strip_prefix("language_model.model."))
                    .or_else(|| raw_name.strip_prefix("language_model."))
                    .or_else(|| raw_name.strip_prefix("model."))
                    .unwrap_or(raw_name.as_str());

                if let Some((layer, expert, proj, field)) = parse_nvfp4_key(stripped) {
                    const MAX_NVFP4_LAYERS: usize = 512;
                    const MAX_NVFP4_EXPERTS: usize = 2048;
                    if layer >= MAX_NVFP4_LAYERS || expert >= MAX_NVFP4_EXPERTS {
                        return Err(err(format!(
                            "NVFP4 expert index out of bounds in {stripped}: layer={layer} (max {}), expert={expert} (max {})",
                            MAX_NVFP4_LAYERS - 1,
                            MAX_NVFP4_EXPERTS - 1,
                        )));
                    }
                    let is_nvfp4_field = match field {
                        Nvfp4Field::Weight => d.dtype == "U8",
                        Nvfp4Field::WeightScale => matches!(d.dtype.as_str(), "F8_E4M3" | "U8"),
                        Nvfp4Field::WeightScale2 | Nvfp4Field::InputScale => {
                            d.dtype == "F32" && (d.shape.is_empty() || d.shape == [1])
                        }
                    };
                    if is_nvfp4_field {
                        if field == Nvfp4Field::InputScale {
                            return Ok(());
                        }
                        let builder =
                            &mut self.nvfp4.entry(layer).or_default().projs[proj as usize];
                        builder.ensure_len(expert);
                        let span = Nvfp4Span {
                            file_idx: self.file_idx,
                            offset,
                            bytes,
                        };
                        match field {
                            Nvfp4Field::Weight => {
                                if d.shape.len() != 2 || d.shape[0] == 0 || d.shape[1] == 0 {
                                    return Err(err(format!(
                                        "Invalid NVFP4 weight shape {:?} for {stripped}",
                                        d.shape
                                    )));
                                }
                                let s2 = [d.shape[0], d.shape[1]];
                                if let Some(prev) = builder.weight_shape {
                                    if prev != s2 {
                                        return Err(err(format!(
                                            "Mismatched NVFP4 weight shape {:?} vs {prev:?} for {stripped}",
                                            s2
                                        )));
                                    }
                                } else {
                                    builder.weight_shape = Some(s2);
                                }
                                ProjBuilder::insert_span(
                                    &mut builder.weights[expert],
                                    span,
                                    stripped,
                                )?;
                            }
                            Nvfp4Field::WeightScale => {
                                if d.shape.len() != 2 || d.shape[0] == 0 || d.shape[1] == 0 {
                                    return Err(err(format!(
                                        "Invalid NVFP4 weight_scale shape {:?} for {stripped}",
                                        d.shape
                                    )));
                                }
                                let s2 = [d.shape[0], d.shape[1]];
                                if let Some(prev) = builder.scale_shape {
                                    if prev != s2 {
                                        return Err(err(format!(
                                            "Mismatched NVFP4 weight_scale shape {:?} vs {prev:?} for {stripped}",
                                            s2
                                        )));
                                    }
                                } else {
                                    builder.scale_shape = Some(s2);
                                }
                                ProjBuilder::insert_span(
                                    &mut builder.scales[expert],
                                    span,
                                    stripped,
                                )?;
                            }
                            Nvfp4Field::WeightScale2 => {
                                if bytes != 4 {
                                    return Err(err(format!(
                                        "Invalid NVFP4 weight_scale_2 byte size {bytes} for {stripped}"
                                    )));
                                }
                                ProjBuilder::insert_span(
                                    &mut builder.outer_scales[expert],
                                    span,
                                    stripped,
                                )?;
                            }
                            Nvfp4Field::InputScale => {}
                        }
                        return Ok(());
                    }
                }

                if d.dtype == "U8"
                    && let Some(stem) = stripped.strip_suffix(".scales")
                {
                    if d.shape.len() != 2 || d.shape[0] == 0 || d.shape[1] == 0 {
                        return Err(err(format!(
                            "Invalid MXFP8 scales shape {:?} for {stripped}",
                            d.shape
                        )));
                    }
                    let weight_key = format!("{stem}.weight");
                    let sc = SafeMxfp8Scales {
                        path: self.canon.clone(),
                        offset,
                        bytes,
                    };
                    if self
                        .mxfp8_scales
                        .insert(weight_key, (sc, [d.shape[0], d.shape[1]]))
                        .is_some()
                    {
                        return Err(err(format!("Duplicate MXFP8 scales tensor {stripped}")));
                    }
                    return Ok(());
                }
                if d.dtype == "U8" {
                    return Err(err(format!(
                        "Unsupported U8 safetensors weight {stripped}; only per-expert NVFP4 weights and MXFP8 scales are supported"
                    )));
                }
                // Allow 0-D scalar scale tensors (e.g. `*.weight_scale` / `*.input_scale`)
                // by normalizing their shape to `[1]`.
                if d.shape.is_empty()
                    && (stripped.ends_with(".weight_scale")
                        || stripped.ends_with(".weight_scale_2")
                        || stripped.ends_with(".input_scale"))
                {
                    d.shape.push(1);
                }
                self.store.insert_canonical(
                    stripped.to_owned(),
                    Tensor {
                        path: self.canon.clone(),
                        shape: d.shape,
                        offset,
                        bytes,
                        encoding: Encoding::Safe(d.dtype),
                    },
                    self.file_len,
                )
            }
        }

        let root = dir.canonicalize().map_err(err)?;
        // This store reads packed K-quant rows directly off the file (row
        // windows, no `QuantizedLinear`), so an artifact whose linears were
        // written in the 64-row tiled layout would decode garbage. Refuse by
        // the config marker before indexing anything.
        if let Ok(raw) = fs::read(dir.join("config.json"))
            && let Ok(config) = serde_json::from_slice::<serde_json::Value>(&raw)
            && let Some(key) =
                crate::models::quant_dispatch::config_declares_tiled_kquant_layout(&config)
        {
            return Err(err(format!(
                "Qwen4 safetensors store cannot read '{key}': the checkpoint stores K-quant \
                 linears in the 64-row tiled layout (quantization entry layout=t64), which this \
                 row-window reader does not decode; load the GGUF source instead"
            )));
        }
        let index = dir.join("model.safetensors.index.json");
        let files = if index.exists() {
            let v: serde_json::Value =
                serde_json::from_slice(&fs::read(index).map_err(err)?).map_err(err)?;
            let map = v["weight_map"]
                .as_object()
                .ok_or_else(|| err("Missing safetensors weight_map"))?;
            let mut names = std::collections::BTreeSet::new();
            for v in map.values() {
                names.insert(
                    v.as_str()
                        .ok_or_else(|| err("Invalid shard filename"))?
                        .to_string(),
                );
            }
            names.into_iter().map(|f| dir.join(f)).collect::<Vec<_>>()
        } else {
            vec![dir.join("model.safetensors")]
        };
        let mut shard_handles: Vec<Nvfp4ShardHandle> = Vec::with_capacity(files.len());
        let mut shard_identities: Vec<(PathBuf, String)> = Vec::with_capacity(files.len());
        let mut nvfp4_builders: HashMap<usize, LayerBuilder> = HashMap::new();
        let mut mxfp8_scales: HashMap<String, (SafeMxfp8Scales, [usize; 2])> = HashMap::new();
        for path in files {
            let canon = path.canonicalize().map_err(err)?;
            if !canon.starts_with(&root) {
                return Err(err("Shard escapes model directory"));
            }
            let mut f = File::open(&canon).map_err(err)?;
            let meta = f.metadata().map_err(err)?;
            let file_len = meta.len();
            let file_modified = meta.modified().ok();
            let mut length = [0; 8];
            f.read_exact(&mut length).map_err(err)?;
            let length = u64::from_le_bytes(length);
            if length == 0 || length > MAX_HEADER_BYTES {
                return Err(err("Safetensors header exceeds metadata budget"));
            }
            let mut buf = vec![0; length as usize];
            f.read_exact(&mut buf).map_err(err)?;
            let data_base = 8u64
                .checked_add(length)
                .ok_or_else(|| err("Safetensors header length overflow"))?;
            // Bind shard identity to actual content (header + payload head/mid/tail
            // samples + file length) in addition to OS file identity so even a
            // same-size in-place rewrite with preserved timestamps invalidates the
            // persistent prefix namespace.
            let mut shard_hasher = Sha256::new();
            shard_hasher.update(b"qwen4-safe-shard-v2");
            shard_hasher.update(file_len.to_le_bytes());
            shard_hasher.update(length.to_le_bytes());
            shard_hasher.update(&buf);
            let payload_len = file_len.saturating_sub(data_base);
            if payload_len > 0 {
                const SAMPLE_BYTES: usize = 4096;
                let mut sample = [0u8; SAMPLE_BYTES];
                let sample_offsets = [
                    data_base,
                    data_base.saturating_add(payload_len / 2),
                    file_len.saturating_sub(SAMPLE_BYTES as u64).max(data_base),
                ];
                for off in sample_offsets {
                    let take = file_len.saturating_sub(off).min(SAMPLE_BYTES as u64) as usize;
                    if take > 0 {
                        f.read_exact_at(&mut sample[..take], off).map_err(err)?;
                        shard_hasher.update(off.to_le_bytes());
                        shard_hasher.update(&sample[..take]);
                    }
                }
            }
            let file_id = source_file_identity_digest(&canon, &meta);
            shard_hasher.update((file_id.len() as u64).to_le_bytes());
            shard_hasher.update(file_id.as_bytes());
            let shard_digest: String = shard_hasher
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            shard_identities.push((canon.clone(), shard_digest));
            let file_idx = u16::try_from(shard_handles.len())
                .map_err(|_| err("Too many safetensors shards"))?;
            shard_handles.push(Nvfp4ShardHandle {
                path: canon.clone(),
                file: Arc::new(f),
                len: file_len,
                modified: file_modified,
            });
            let mut de = serde_json::Deserializer::from_slice(&buf);
            let visitor = HeaderVisitor {
                store: self,
                canon: &canon,
                file_idx,
                file_len,
                data_base,
                nvfp4: &mut nvfp4_builders,
                mxfp8_scales: &mut mxfp8_scales,
                error: None,
            };
            serde::Deserializer::deserialize_map(&mut de, visitor).map_err(err)?;
        }

        if !nvfp4_builders.is_empty() {
            let max_layer = nvfp4_builders.keys().copied().max().unwrap_or(0);
            let mut plans: Vec<Option<Nvfp4ExpertLayerPlan>> = vec![None; max_layer + 1];
            for (layer, builder) in nvfp4_builders {
                let [gate_b, up_b, down_b] = builder.projs;
                let num_experts = gate_b.weights.len();
                let Some([i_dim, h_half]) = gate_b.weight_shape else {
                    return Err(err(format!(
                        "NVFP4 layer {layer} is missing gate_proj.weight tensors"
                    )));
                };
                let h_dim = h_half
                    .checked_mul(2)
                    .ok_or_else(|| err("NVFP4 hidden_size overflow"))?;
                let gate = gate_b.finalize(layer, "gate_proj", num_experts, i_dim, h_dim)?;
                let up = up_b.finalize(layer, "up_proj", num_experts, i_dim, h_dim)?;
                let down = down_b.finalize(layer, "down_proj", num_experts, h_dim, i_dim)?;
                plans[layer] = Some(Nvfp4ExpertLayerPlan {
                    num_experts,
                    hidden_size: h_dim,
                    intermediate_size: i_dim,
                    gate,
                    up,
                    down,
                });
            }
            self.nvfp4_shards = shard_handles;
            self.nvfp4_experts = plans;
        }
        self.attach_fp8_luts()?;
        self.attach_mxfp8_scales(mxfp8_scales)?;
        if !shard_identities.is_empty() {
            shard_identities.sort_by(|a, b| a.0.cmp(&b.0));
            shard_identities.dedup_by(|a, b| a.0 == b.0);
            let mut hasher = Sha256::new();
            hasher.update(b"qwen4-safe-v1");
            for (ordinal, (canon, file_id)) in shard_identities.iter().enumerate() {
                hasher.update((ordinal as u64).to_le_bytes());
                let path = canon.as_os_str().as_encoded_bytes();
                hasher.update((path.len() as u64).to_le_bytes());
                hasher.update(path);
                hasher.update((file_id.len() as u64).to_le_bytes());
                hasher.update(file_id.as_bytes());
            }
            self.safe_identity = Some(
                hasher
                    .finalize()
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect(),
            );
        }
        Ok(())
    }

    /// Precompute per-tensor `F8_E4M3 -> BF16` lookup tables for any indexed
    /// safetensors FP8 tensors (such as `ngram_embedding.shard_{0..127}.weight`),
    /// folding in their companion scalar `*.weight_scale` (default `1.0`).
    fn attach_fp8_luts(&mut self) -> Result<()> {
        let fp8_keys: Vec<String> = self
            .tensors
            .iter()
            .filter(|(_, t)| matches!(&t.encoding, Encoding::Safe(dt) if dt == "F8_E4M3"))
            .map(|(k, _)| k.clone())
            .collect();
        if fp8_keys.is_empty() {
            return Ok(());
        }
        let mut lut_cache: HashMap<String, Arc<[u16; 256]>> = HashMap::new();
        for name in fp8_keys {
            // Only PLE n-gram embedding tables are decoded via per-table FP8 LUTs.
            // Validated NVFP4 expert weight_scales are indexed separately into
            // `nvfp4_experts` and never enter `self.tensors`. Reject any other
            // `F8_E4M3` tensor (e.g. dense FP8 linear projections with blockwise
            // `.weight_scale_inv`) rather than silently applying unit scale.
            let is_ple_ngram = name.contains(".ple_embedding.ngram_embedding.");
            if !is_ple_ngram {
                return Err(err(format!(
                    "Unsupported FP8 safetensors weight {name}; only PLE n-gram FP8 tables and NVFP4 expert scales are supported"
                )));
            }
            if let Some(stem) = name.strip_suffix(".weight") {
                let block_scale_key = format!("{stem}.weight_scale_inv");
                if self.tensors.contains_key(&block_scale_key) {
                    return Err(err(format!(
                        "Unsupported block-scaled FP8 safetensors weight {name} (found {block_scale_key})"
                    )));
                }
            }
            let scale_key = name
                .strip_suffix(".weight")
                .map(|stem| format!("{stem}.weight_scale"))
                .filter(|k| self.tensors.contains_key(k))
                .or_else(|| {
                    name.split_once(".shard_")
                        .map(|(prefix, _)| format!("{prefix}.weight_scale"))
                        .filter(|k| self.tensors.contains_key(k))
                });
            let lut = if let Some(sk) = scale_key {
                if let Some(cached) = lut_cache.get(&sk) {
                    Arc::clone(cached)
                } else {
                    let scale = self.read_scalar_f32(&sk)?;
                    let built = build_fp8_bf16_lut(scale);
                    lut_cache.insert(sk, Arc::clone(&built));
                    built
                }
            } else {
                Arc::clone(default_fp8_bf16_lut())
            };
            if let Some(tensor) = self.tensors.get_mut(&name) {
                tensor.encoding = Encoding::SafeFp8E4M3(lut);
            }
        }
        Ok(())
    }

    /// Pair every safetensors `U32 [N, K/4]` packed MXFP8 weight with its
    /// companion `U8 [N, K/32]` `.scales` tensor (same shard or cross-shard),
    /// rewriting the descriptor to logical `[N, K]` under `Encoding::SafeMxfp8`.
    /// Fails closed on any unpaired `U32` weight or orphan `.scales` entry.
    fn attach_mxfp8_scales(
        &mut self,
        mut mxfp8_scales: HashMap<String, (SafeMxfp8Scales, [usize; 2])>,
    ) -> Result<()> {
        let mut u32_keys: Vec<String> = self
            .tensors
            .iter()
            .filter(|(_, t)| matches!(&t.encoding, Encoding::Safe(dt) if dt == "U32"))
            .map(|(k, _)| k.clone())
            .collect();
        u32_keys.sort();
        for name in u32_keys {
            if !name.ends_with(".weight") {
                return Err(err(format!(
                    "Unsupported U32 safetensors tensor {name}; MXFP8 packed weights must end with .weight"
                )));
            }
            let Some((sc, sc_shape)) = mxfp8_scales.remove(&name) else {
                return Err(err(format!(
                    "Missing MXFP8 companion .scales tensor for U32 weight {name}"
                )));
            };
            let tensor = self
                .tensors
                .get_mut(&name)
                .ok_or_else(|| err(format!("Missing MXFP8 weight descriptor {name}")))?;
            if tensor.shape.len() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0 {
                return Err(err(format!(
                    "Invalid MXFP8 weight shape {:?} for {name}; expected 2-D [N, K/4]",
                    tensor.shape
                )));
            }
            let n = tensor.shape[0];
            let k_u32 = tensor.shape[1];
            let k = k_u32
                .checked_mul(4)
                .ok_or_else(|| err(format!("MXFP8 width overflow for {name}")))?;
            if !k.is_multiple_of(32) {
                return Err(err(format!(
                    "Invalid MXFP8 logical width {k} for {name}; must be divisible by 32"
                )));
            }
            let expected_weight_bytes = (n as u64)
                .checked_mul(k as u64)
                .ok_or_else(|| err(format!("MXFP8 weight byte size overflow for {name}")))?;
            if tensor.bytes != expected_weight_bytes {
                return Err(err(format!(
                    "Invalid MXFP8 weight byte size {} for {name} (expected {expected_weight_bytes})",
                    tensor.bytes
                )));
            }
            let expected_sc_shape = [n, k / 32];
            if sc_shape != expected_sc_shape {
                return Err(err(format!(
                    "MXFP8 scales shape {sc_shape:?} does not match weight {name} logical shape [{n}, {k}] (expected {expected_sc_shape:?})"
                )));
            }
            let expected_sc_bytes = (n as u64)
                .checked_mul((k / 32) as u64)
                .ok_or_else(|| err(format!("MXFP8 scales byte size overflow for {name}")))?;
            if sc.bytes != expected_sc_bytes {
                return Err(err(format!(
                    "Invalid MXFP8 scales byte size {} for {name} (expected {expected_sc_bytes})",
                    sc.bytes
                )));
            }
            tensor.shape = vec![n, k];
            tensor.encoding = Encoding::SafeMxfp8(sc);
        }
        if !mxfp8_scales.is_empty() {
            let mut orphans: Vec<String> = mxfp8_scales.into_keys().collect();
            orphans.sort();
            let orphan_stem = orphans[0].strip_suffix(".weight").unwrap_or(&orphans[0]);
            return Err(err(format!(
                "Orphan MXFP8 scales tensor {orphan_stem}.scales without matching U32 weight {}",
                orphans[0]
            )));
        }
        Ok(())
    }

    /// Read a 1-element floating-point safetensors scalar (`F32`/`BF16`/`F16`).
    fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let d = self.descriptor(name)?;
        if d.path.as_os_str().is_empty() {
            return Ok(1.0);
        }
        let mut f = File::open(&d.path).map_err(err)?;
        f.seek(SeekFrom::Start(d.offset)).map_err(err)?;
        match &d.encoding {
            Encoding::Safe(dt) if dt == "F32" && d.bytes == 4 => {
                let mut b = [0u8; 4];
                f.read_exact(&mut b).map_err(err)?;
                Ok(f32::from_le_bytes(b))
            }
            Encoding::Safe(dt) if dt == "BF16" && d.bytes == 2 => {
                let mut b = [0u8; 2];
                f.read_exact(&mut b).map_err(err)?;
                Ok(half::bf16::from_le_bytes(b).to_f32())
            }
            Encoding::Safe(dt) if dt == "F16" && d.bytes == 2 => {
                let mut b = [0u8; 2];
                f.read_exact(&mut b).map_err(err)?;
                Ok(half::f16::from_le_bytes(b).to_f32())
            }
            _ => Err(err(format!(
                "Invalid scalar scale tensor {name} (bytes={})",
                d.bytes
            ))),
        }
    }
    fn index_gguf(&mut self, first: &Path) -> Result<()> {
        let initial = parse_gguf(first)?;
        let count = initial
            .metadata
            .get("split.count")
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(1);
        if count == 0 || count > 1024 {
            return Err(err("Invalid GGUF split count"));
        }
        if initial
            .metadata
            .get("split.no")
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(0)
            != 0
        {
            return Err(err("Open the first GGUF split (-00001-of-...)"));
        }
        if initial
            .metadata
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str)
            != Some("qwen4exp")
        {
            return Err(err("Expected qwen4exp GGUF"));
        }
        let (paths, engram_sidecar) = match crate::utils::gguf::resolve_gguf_shards(first, count) {
            Ok(paths) => (paths, None),
            Err(orig_err) => {
                if count >= 2
                    && let Some(mut prefix_paths) =
                        crate::utils::gguf::resolve_gguf_shards_missing_last(first, count)?
                    && let Some((engram_path, engram_header)) =
                        crate::utils::gguf::discover_qwen4_engram_sidecar(first, &initial, true)?
                {
                    tracing::info!(
                        "Qwen4Exp: using standalone engram sidecar '{}' in place of missing final split {count:05}-of-{count:05}",
                        engram_path.display()
                    );
                    prefix_paths.push(engram_path);
                    (prefix_paths, Some(engram_header))
                } else {
                    return Err(orig_err);
                }
            }
        };
        self.metadata = initial.metadata.clone();
        for (i, path) in paths.iter().enumerate() {
            let i = i as u32;
            let is_engram_sidecar = engram_sidecar.is_some() && i + 1 == count;
            let parsed_shard;
            let g = if i == 0 {
                &initial
            } else if is_engram_sidecar {
                engram_sidecar
                    .as_ref()
                    .ok_or_else(|| err("Missing engram sidecar header"))?
            } else {
                parsed_shard = parse_gguf(path)?;
                &parsed_shard
            };
            if !is_engram_sidecar {
                crate::utils::gguf_source::check_tensor_bounds(
                    g,
                    fs::metadata(path).map_err(err)?.len(),
                    path,
                )?;
                if g.metadata
                    .get("split.no")
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(0)
                    != i
                    || g.metadata
                        .get("split.count")
                        .and_then(GgufMetaValue::as_u32)
                        .unwrap_or(1)
                        != count
                {
                    return Err(err("Inconsistent GGUF split metadata"));
                }
            }
            for t in &g.tensors {
                if t.tensor_type == GgufTensorType::PQ2_0 {
                    return Err(err(format!(
                        "Qwen4 does not support PQ2_0 tensor '{}'",
                        t.name
                    )));
                }
                if t.dims.is_empty()
                    || t.dims.iter().any(|&d| d == 0 || d > i64::MAX as u64)
                    || t.dims
                        .iter()
                        .try_fold(1u64, |a, &b| a.checked_mul(b))
                        .is_none()
                    || !t.dims[0].is_multiple_of(t.tensor_type.block_size() as u64)
                {
                    return Err(err(format!("Invalid GGUF tensor dimensions: {}", t.name)));
                }
                let shape = t.dims.iter().rev().map(|&d| d as usize).collect();
                let bytes = t.data_size()?;
                self.insert(
                    t.name.clone(),
                    Tensor {
                        path: path.clone(),
                        shape,
                        offset: g
                            .data_offset
                            .checked_add(t.offset)
                            .ok_or_else(|| err("GGUF offset overflow"))?,
                        bytes,
                        encoding: Encoding::Gguf(t.tensor_type),
                    },
                )?;
            }
        }
        if let Some(total) = self
            .metadata
            .get("split.tensors.count")
            .and_then(GgufMetaValue::as_u64)
            && total != self.tensors.len() as u64
        {
            return Err(err("GGUF split tensor count mismatch"));
        }
        self.split_fused_hc_down_inject()?;
        self.detect_inline_mtp_block()?;
        let source = DirectGgufSource::new(&paths)?;
        source.verify_path()?;
        let files = source.open_files()?;
        let file_refs: Vec<&File> = files.iter().collect();
        source.verify(&file_refs)?;
        self.gguf_source = Some(source);
        Ok(())
    }

    /// Split fused `blk.{b}.hc_{attn,ffn}_down_inject.weight` (`[hc_lowrank + hc_count, 4H]`)
    /// into separate `blk.{b}.hc_{attn,ffn}_down.weight` (`[hc_lowrank, 4H]`) and
    /// `blk.{b}.hc_{attn,ffn}_inject.weight` (`[hc_count, 4H]`) descriptors on the
    /// exact GGUF row byte boundary. Splitting keeps `hc_*_down` 64-aligned for
    /// Tiled64 Q8_0 repacking and fused Metal `hc_down_inject`, while preserving
    /// demand-read support for every quantization (e.g. Q8_0 trunk and Q5_K MTP).
    fn split_fused_hc_down_inject(&mut self) -> Result<()> {
        let mut fused_keys: Vec<String> = self
            .tensors
            .keys()
            .filter(|name| {
                name.starts_with("blk.")
                    && (name.ends_with(".hc_attn_down_inject.weight")
                        || name.ends_with(".hc_ffn_down_inject.weight"))
            })
            .cloned()
            .collect();
        if fused_keys.is_empty() {
            return Ok(());
        }
        fused_keys.sort();
        let lowrank = self
            .metadata
            .get("qwen4exp.hyper_connection.low_rank")
            .and_then(GgufMetaValue::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                err("Missing/invalid GGUF metadata qwen4exp.hyper_connection.low_rank")
            })?;
        let hc_count = self
            .metadata
            .get("qwen4exp.hyper_connection.count")
            .and_then(GgufMetaValue::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| err("Missing/invalid GGUF metadata qwen4exp.hyper_connection.count"))?;
        let expected_rows = lowrank
            .checked_add(hc_count)
            .ok_or_else(|| err("Overflow computing fused HC down+inject row count"))?;
        for key in fused_keys {
            let tensor = self
                .tensors
                .remove(&key)
                .ok_or_else(|| err(format!("Missing fused HC tensor {key}")))?;
            if tensor.shape.len() != 2 || tensor.shape[0] != expected_rows {
                return Err(err(format!(
                    "Invalid fused HC tensor {key}: expected [{expected_rows}, W], got {:?}",
                    tensor.shape
                )));
            }
            let width = tensor.shape[1];
            let row_bytes = tensor.row_bytes()?;
            let down_bytes = row_bytes
                .checked_mul(lowrank as u64)
                .ok_or_else(|| err("Fused HC down byte size overflow"))?;
            let inject_bytes = row_bytes
                .checked_mul(hc_count as u64)
                .ok_or_else(|| err("Fused HC inject byte size overflow"))?;
            if down_bytes.checked_add(inject_bytes) != Some(tensor.bytes) {
                return Err(err(format!("Unaligned fused HC tensor {key}")));
            }
            let inject_offset = tensor
                .offset
                .checked_add(down_bytes)
                .ok_or_else(|| err("Fused HC inject offset overflow"))?;
            let prefix = key
                .strip_suffix("_down_inject.weight")
                .ok_or_else(|| err(format!("Unexpected fused HC tensor name {key}")))?;
            let down_name = format!("{prefix}_down.weight");
            let inject_name = format!("{prefix}_inject.weight");
            self.insert(
                down_name,
                Tensor {
                    path: tensor.path.clone(),
                    shape: vec![lowrank, width],
                    offset: tensor.offset,
                    bytes: down_bytes,
                    encoding: tensor.encoding.clone(),
                },
            )?;
            self.insert(
                inject_name,
                Tensor {
                    path: tensor.path,
                    shape: vec![hc_count, width],
                    offset: inject_offset,
                    bytes: inject_bytes,
                    encoding: tensor.encoding,
                },
            )?;
        }
        Ok(())
    }

    fn detect_inline_mtp_block(&mut self) -> Result<()> {
        let nextn = self
            .metadata
            .get("qwen4exp.nextn_predict_layers")
            .and_then(GgufMetaValue::as_u64)
            .unwrap_or(0);
        if nextn == 0 {
            return Ok(());
        }
        if nextn > 1 {
            return Err(err(format!(
                "Unsupported qwen4exp.nextn_predict_layers {nextn}; only 0 or 1 is supported"
            )));
        }
        let block_count = self
            .metadata
            .get("qwen4exp.block_count")
            .and_then(GgufMetaValue::as_u64)
            .ok_or_else(|| err("Missing GGUF metadata qwen4exp.block_count"))?;
        let mtp_block = block_count
            .checked_sub(nextn)
            .filter(|&n| n > 0)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| err("Invalid qwen4exp.block_count for inline MTP"))?;
        let prefix = format!("blk.{mtp_block}.");
        if self.tensors.keys().any(|k| k.starts_with(&prefix)) {
            self.inline_mtp_block = Some(mtp_block);
        }
        Ok(())
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn lru_holds(&self, name: &str) -> bool {
        self.cache.keys().any(|(n, _, _)| n == name)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn cached_bytes(&self) -> u64 {
        self.cache_bytes
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn protected_bytes(&self) -> u64 {
        self.protected_bytes
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn protected_holds(&self, name: &str) -> bool {
        self.protected.iter().any(|(n, _, _)| n == name)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_cache_limit(&mut self, bytes: u64) {
        self.cache_limit = bytes;
        self.plan.budget = bytes;
        self.slot_bank_budget = None;
    }
    pub fn descriptor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| err(format!("Missing qwen4_exp tensor {name}")))
    }

    /// Validate and prepare dense-float `visual.*` tensor descriptors from a
    /// companion `mmproj-*.gguf` without mutating `self`.
    pub(super) fn prepare_gguf_vision(
        &self,
        mmproj_path: &Path,
        header: &GgufFile,
    ) -> Result<Vec<(String, Tensor)>> {
        let canonical = mmproj_path.canonicalize().map_err(err)?;
        let file_len = fs::metadata(&canonical).map_err(err)?.len();
        crate::utils::gguf_source::check_tensor_bounds(header, file_len, &canonical)?;
        if header.tensors.is_empty() {
            return Err(err(format!(
                "Qwen4 vision mmproj '{}' contains no tensors",
                canonical.display()
            )));
        }
        let mut prepared = Vec::with_capacity(header.tensors.len());
        let mut seen = HashSet::with_capacity(header.tensors.len());
        for t in &header.tensors {
            if !matches!(
                t.tensor_type,
                GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16
            ) {
                return Err(err(format!(
                    "Qwen4 vision mmproj tensor '{}' has unsupported type {}; only F32/F16/BF16 are supported",
                    t.name,
                    t.tensor_type.name()
                )));
            }
            if t.dims.is_empty()
                || t.dims.iter().any(|&d| d == 0 || d > i64::MAX as u64)
                || t.dims
                    .iter()
                    .try_fold(1u64, |a, &b| a.checked_mul(b))
                    .is_none()
            {
                return Err(err(format!(
                    "Invalid Qwen4 vision mmproj tensor dimensions: {}",
                    t.name
                )));
            }
            let mapped = crate::utils::gguf::gguf_name_to_hf(&t.name);
            let Some(rest) = mapped.strip_prefix("vision_tower.") else {
                return Err(err(format!(
                    "Unexpected Qwen4 vision mmproj tensor '{}' (mapped to '{mapped}')",
                    t.name
                )));
            };
            let key = format!("visual.{rest}");
            if !seen.insert(key.clone()) || self.tensors.contains_key(&key) {
                return Err(err(format!(
                    "Duplicate Qwen4 vision mmproj tensor '{key}' (from '{}')",
                    t.name
                )));
            }
            let shape = t
                .dims
                .iter()
                .rev()
                .map(|&d| usize::try_from(d).map_err(err))
                .collect::<Result<Vec<_>>>()?;
            let offset = header
                .data_offset
                .checked_add(t.offset)
                .ok_or_else(|| err("GGUF offset overflow"))?;
            let bytes = t.data_size()?;
            prepared.push((
                key,
                Tensor {
                    path: canonical.clone(),
                    shape,
                    offset,
                    bytes,
                    encoding: Encoding::Gguf(t.tensor_type),
                },
            ));
        }
        Ok(prepared)
    }

    pub(super) fn insert_gguf_vision(&mut self, prepared: Vec<(String, Tensor)>) -> Result<()> {
        for (key, tensor) in prepared {
            self.insert(key, tensor)?;
        }
        Ok(())
    }

    /// Attach dense-float vision tensors from a companion `mmproj-*.gguf`
    /// projector into `self.tensors` under the `"visual."` namespace, without
    /// altering `self.gguf_source` (which tracks only main model shards).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn attach_gguf_vision(&mut self, mmproj_path: &Path, header: &GgufFile) -> Result<()> {
        let prepared = self.prepare_gguf_vision(mmproj_path, header)?;
        self.insert_gguf_vision(prepared)
    }

    /// Attach only the released auxiliary subtrees. Target weights and their
    /// quantization remain those of this store; the caller validates configs.
    pub fn attach_auxiliary(&mut self, source: Store) -> Result<()> {
        if source.gguf {
            return Err(err(
                "Qwen4 auxiliaryModelPath must be a safetensors directory",
            ));
        }
        let additions = source
            .tensors
            .into_iter()
            .filter(|(name, _)| {
                name.starts_with("mtp.")
                    || name.starts_with("visual.")
                    || name.starts_with("vision_tower.")
            })
            .collect::<Vec<_>>();
        if additions.iter().any(|(name, _)| {
            self.tensors.contains_key(name)
                || (self.inline_mtp_block.is_some() && name.starts_with("mtp."))
        }) {
            return Err(err(
                "Auxiliary checkpoint duplicates embedded Qwen4 tensors",
            ));
        }
        for (name, tensor) in additions {
            self.insert(name, tensor)?;
        }
        Ok(())
    }

    /// Validate and atomically attach a `qwen4-index.safetensors` BF16 overlay
    /// (verified against `saladday1/Qwen4-35B-A3B-MFlashKV`: 40-layer Qwen4-35B-A3B
    /// QSA geometry, `__metadata__` `{"scope": "qsa", "shared": "residual", "lead": "3"}`,
    /// 20 finite BF16 tensors across QSA layers `{3, 7, ..., 39}`).
    ///
    /// On GGUF checkpoints, replaces `blk.{L}.indexer.q_proj.weight` (rows `0..512`
    /// of `index_qk_proj.weight`) and `blk.{L}.hc_attn_up.weight` with
    /// `Encoding::Safe("BF16")` descriptors pointing at the canonical overlay path,
    /// leaving `blk.{L}.indexer.k_proj.weight` untouched.
    ///
    /// On SafeTensors checkpoints (whose `model.` prefix is stripped during
    /// `index_safe`), replaces `layers.{L}.self_attn.indexer.index_qk_proj.weight`
    /// (`[640, 2048]`, or only `layers.{L}.self_attn.indexer.q_proj.weight` when
    /// split) and `layers.{L}.attn_hyper_connection.input_mix_weight_up.weight`
    /// (`[8192, 256]`) with `Encoding::Safe("BF16")` descriptors.
    ///
    /// Fails closed without mutating `self` on any validation, I/O, or non-finite
    /// weight error.
    pub fn attach_qwen4_index_overlay(
        &mut self,
        overlay_path: &Path,
        config: &super::config::Config,
    ) -> Result<()> {
        if self.index_overlay_lead.is_some() {
            return Err(err("Qwen4 index overlay is already attached to this store"));
        }
        if !self.banks.is_empty()
            || !self.cache.is_empty()
            || !self.paired_banks.is_empty()
            || !self.dense_cache.is_empty()
        {
            return Err(err(
                "Qwen4 index overlay must be attached before loading weights or banks",
            ));
        }

        validate_qwen4_index_overlay_config(config)?;

        let canon_path = overlay_path.canonicalize().map_err(|e| {
            err(format!(
                "Failed to resolve Qwen4 index overlay '{}': {e}",
                overlay_path.display()
            ))
        })?;
        let mut file = File::open(&canon_path).map_err(|e| {
            err(format!(
                "Failed to open Qwen4 index overlay '{}': {e}",
                canon_path.display()
            ))
        })?;
        let meta = file.metadata().map_err(err)?;
        if !meta.is_file() {
            return Err(err(format!(
                "Qwen4 index overlay '{}' is not a regular file",
                canon_path.display()
            )));
        }
        let file_len = meta.len();
        if file_len < 8 {
            return Err(err(format!(
                "Qwen4 index overlay '{}' is truncated ({file_len} bytes)",
                canon_path.display()
            )));
        }

        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(|e| {
            err(format!(
                "Failed to read Qwen4 index overlay header length '{}': {e}",
                canon_path.display()
            ))
        })?;
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(err(format!(
                "Qwen4 index overlay header length {header_len} exceeds metadata budget"
            )));
        }
        let data_base = 8u64
            .checked_add(header_len)
            .ok_or_else(|| err("Qwen4 index overlay header length overflow"))?;
        if data_base > file_len {
            return Err(err(format!(
                "Qwen4 index overlay '{}' is truncated: header ends at {data_base}, file length is {file_len}",
                canon_path.display()
            )));
        }

        let mut header_buf = vec![0u8; header_len as usize];
        file.read_exact(&mut header_buf).map_err(|e| {
            err(format!(
                "Failed to read Qwen4 index overlay header '{}': {e}",
                canon_path.display()
            ))
        })?;
        let header = parse_qwen4_index_overlay_header(&header_buf)?;

        let meta_map = header
            .metadata
            .ok_or_else(|| err("Qwen4 index overlay is missing __metadata__ header"))?;
        let scope = meta_map.get("scope").map(String::as_str);
        if scope != Some("qsa") {
            return Err(err(format!(
                "Qwen4 index overlay __metadata__.scope must be \"qsa\", got {scope:?}"
            )));
        }
        let shared = meta_map.get("shared").map(String::as_str);
        if shared != Some("residual") {
            return Err(err(format!(
                "Qwen4 index overlay __metadata__.shared must be \"residual\", got {shared:?}"
            )));
        }
        let lead_raw = meta_map.get("lead").map(String::as_str);
        if lead_raw != Some("3") {
            return Err(err(format!(
                "Qwen4 index overlay __metadata__.lead must be \"3\", got {lead_raw:?}"
            )));
        }

        const EXPECTED_TENSOR_COUNT: usize = QWEN4_INDEX_OVERLAY_QSA_LAYERS.len() * 2;
        if header.tensors.len() != EXPECTED_TENSOR_COUNT {
            return Err(err(format!(
                "Qwen4 index overlay must contain exactly {EXPECTED_TENSOR_COUNT} tensors, found {}",
                header.tensors.len()
            )));
        }

        let max_file_len = data_base
            .checked_add(QWEN4_INDEX_OVERLAY_EXPECTED_PAYLOAD_BYTES)
            .and_then(|v| v.checked_add(QWEN4_INDEX_OVERLAY_MAX_PADDING_BYTES))
            .ok_or_else(|| err("Qwen4 index overlay expected file size overflow"))?;
        if file_len > max_file_len {
            return Err(err(format!(
                "Qwen4 index overlay '{}' exceeds expected payload size ({file_len} > {max_file_len} bytes)",
                canon_path.display()
            )));
        }

        let mut layer_offsets = Vec::with_capacity(QWEN4_INDEX_OVERLAY_QSA_LAYERS.len());
        let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(EXPECTED_TENSOR_COUNT);
        for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
            let qk_name = format!("layers.{layer}.self_attn.indexer.index_qk_proj.weight");
            let qk_desc = header.tensors.get(&qk_name).ok_or_else(|| {
                err(format!(
                    "Qwen4 index overlay is missing required tensor '{qk_name}'"
                ))
            })?;
            let qk_start = validate_overlay_bf16_descriptor(
                &qk_name,
                qk_desc,
                [QWEN4_INDEX_OVERLAY_QK_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS],
                QWEN4_INDEX_OVERLAY_QK_BYTES,
                data_base,
                file_len,
            )?;
            let qk_end = qk_start + QWEN4_INDEX_OVERLAY_QK_BYTES;

            let up_name =
                format!("layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight");
            let up_desc = header.tensors.get(&up_name).ok_or_else(|| {
                err(format!(
                    "Qwen4 index overlay is missing required tensor '{up_name}'"
                ))
            })?;
            let up_start = validate_overlay_bf16_descriptor(
                &up_name,
                up_desc,
                [QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS],
                QWEN4_INDEX_OVERLAY_UP_BYTES,
                data_base,
                file_len,
            )?;
            let up_end = up_start + QWEN4_INDEX_OVERLAY_UP_BYTES;

            layer_offsets.push((layer, qk_start, up_start));
            spans.push((qk_start, qk_end, qk_name));
            spans.push((up_start, up_end, up_name));
        }

        spans.sort_unstable_by_key(|(start, end, _)| (*start, *end));
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(err(format!(
                    "Qwen4 index overlay tensors '{}' and '{}' have overlapping byte ranges",
                    pair[0].2, pair[1].2
                )));
            }
        }

        // Validate target store keys and stage all descriptor replacements before
        // scanning the 65 MiB payload so store mismatches fail fast and atomically.
        let mut replacements: Vec<(String, Tensor)> = Vec::with_capacity(EXPECTED_TENSOR_COUNT);
        for &(layer, qk_start, up_start) in &layer_offsets {
            if self.gguf {
                let q_key = format!("blk.{layer}.indexer.q_proj.weight");
                let existing_q = self.tensors.get(&q_key).ok_or_else(|| {
                    err(format!(
                        "GGUF checkpoint is missing '{q_key}' required by Qwen4 index overlay"
                    ))
                })?;
                if existing_q.shape != [QWEN4_INDEX_OVERLAY_QK_Q_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS]
                {
                    return Err(err(format!(
                        "GGUF tensor '{q_key}' has shape {:?}, expected [{}, {}]",
                        existing_q.shape,
                        QWEN4_INDEX_OVERLAY_QK_Q_ROWS,
                        QWEN4_INDEX_OVERLAY_QK_COLS
                    )));
                }

                let k_key = format!("blk.{layer}.indexer.k_proj.weight");
                let existing_k = self.tensors.get(&k_key).ok_or_else(|| {
                    err(format!(
                        "GGUF checkpoint is missing '{k_key}' required by Qwen4 index overlay"
                    ))
                })?;
                if existing_k.shape != [QWEN4_INDEX_OVERLAY_QK_K_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS]
                {
                    return Err(err(format!(
                        "GGUF tensor '{k_key}' has shape {:?}, expected [{}, {}]",
                        existing_k.shape,
                        QWEN4_INDEX_OVERLAY_QK_K_ROWS,
                        QWEN4_INDEX_OVERLAY_QK_COLS
                    )));
                }

                let up_key = format!("blk.{layer}.hc_attn_up.weight");
                let existing_up = self.tensors.get(&up_key).ok_or_else(|| {
                    err(format!(
                        "GGUF checkpoint is missing '{up_key}' required by Qwen4 index overlay"
                    ))
                })?;
                if existing_up.shape != [QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS] {
                    return Err(err(format!(
                        "GGUF tensor '{up_key}' has shape {:?}, expected [{}, {}]",
                        existing_up.shape, QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS
                    )));
                }

                replacements.push((
                    q_key,
                    Tensor {
                        path: canon_path.clone(),
                        shape: vec![QWEN4_INDEX_OVERLAY_QK_Q_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS],
                        offset: qk_start,
                        bytes: QWEN4_INDEX_OVERLAY_QK_Q_BYTES,
                        encoding: Encoding::Safe("BF16".to_owned()),
                    },
                ));
                replacements.push((
                    up_key,
                    Tensor {
                        path: canon_path.clone(),
                        shape: vec![QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS],
                        offset: up_start,
                        bytes: QWEN4_INDEX_OVERLAY_UP_BYTES,
                        encoding: Encoding::Safe("BF16".to_owned()),
                    },
                ));
            } else {
                let fused_key = format!("layers.{layer}.self_attn.indexer.index_qk_proj.weight");
                let split_q_key = format!("layers.{layer}.self_attn.indexer.q_proj.weight");
                let split_k_key = format!("layers.{layer}.self_attn.indexer.k_proj.weight");
                let has_fused = self.tensors.contains_key(&fused_key);
                let has_split_q = self.tensors.contains_key(&split_q_key);
                let has_split_k = self.tensors.contains_key(&split_k_key);

                if has_fused {
                    if has_split_q || has_split_k {
                        return Err(err(format!(
                            "SafeTensors checkpoint has ambiguous fused '{fused_key}' and split indexer weights for layer {layer}"
                        )));
                    }
                    let existing = self.tensors.get(&fused_key).ok_or_else(|| {
                        err(format!("SafeTensors checkpoint is missing '{fused_key}'"))
                    })?;
                    if existing.shape != [QWEN4_INDEX_OVERLAY_QK_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS]
                    {
                        return Err(err(format!(
                            "SafeTensors tensor '{fused_key}' has shape {:?}, expected [{}, {}]",
                            existing.shape,
                            QWEN4_INDEX_OVERLAY_QK_ROWS,
                            QWEN4_INDEX_OVERLAY_QK_COLS
                        )));
                    }
                    replacements.push((
                        fused_key,
                        Tensor {
                            path: canon_path.clone(),
                            shape: vec![QWEN4_INDEX_OVERLAY_QK_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS],
                            offset: qk_start,
                            bytes: QWEN4_INDEX_OVERLAY_QK_BYTES,
                            encoding: Encoding::Safe("BF16".to_owned()),
                        },
                    ));
                } else if has_split_q && has_split_k {
                    let existing_q = self.tensors.get(&split_q_key).ok_or_else(|| {
                        err(format!("SafeTensors checkpoint is missing '{split_q_key}'"))
                    })?;
                    if existing_q.shape
                        != [QWEN4_INDEX_OVERLAY_QK_Q_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS]
                    {
                        return Err(err(format!(
                            "SafeTensors tensor '{split_q_key}' has shape {:?}, expected [{}, {}]",
                            existing_q.shape,
                            QWEN4_INDEX_OVERLAY_QK_Q_ROWS,
                            QWEN4_INDEX_OVERLAY_QK_COLS
                        )));
                    }
                    let existing_k = self.tensors.get(&split_k_key).ok_or_else(|| {
                        err(format!("SafeTensors checkpoint is missing '{split_k_key}'"))
                    })?;
                    if existing_k.shape
                        != [QWEN4_INDEX_OVERLAY_QK_K_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS]
                    {
                        return Err(err(format!(
                            "SafeTensors tensor '{split_k_key}' has shape {:?}, expected [{}, {}]",
                            existing_k.shape,
                            QWEN4_INDEX_OVERLAY_QK_K_ROWS,
                            QWEN4_INDEX_OVERLAY_QK_COLS
                        )));
                    }
                    replacements.push((
                        split_q_key,
                        Tensor {
                            path: canon_path.clone(),
                            shape: vec![QWEN4_INDEX_OVERLAY_QK_Q_ROWS, QWEN4_INDEX_OVERLAY_QK_COLS],
                            offset: qk_start,
                            bytes: QWEN4_INDEX_OVERLAY_QK_Q_BYTES,
                            encoding: Encoding::Safe("BF16".to_owned()),
                        },
                    ));
                } else {
                    return Err(err(format!(
                        "SafeTensors checkpoint is missing indexer weights for QSA layer {layer} (expected '{fused_key}' or split '{split_q_key}' + '{split_k_key}')"
                    )));
                }

                let up_key =
                    format!("layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight");
                let existing_up = self.tensors.get(&up_key).ok_or_else(|| {
                    err(format!(
                        "SafeTensors checkpoint is missing '{up_key}' required by Qwen4 index overlay"
                    ))
                })?;
                if existing_up.shape != [QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS] {
                    return Err(err(format!(
                        "SafeTensors tensor '{up_key}' has shape {:?}, expected [{}, {}]",
                        existing_up.shape, QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS
                    )));
                }
                replacements.push((
                    up_key,
                    Tensor {
                        path: canon_path.clone(),
                        shape: vec![QWEN4_INDEX_OVERLAY_UP_ROWS, QWEN4_INDEX_OVERLAY_UP_COLS],
                        offset: up_start,
                        bytes: QWEN4_INDEX_OVERLAY_UP_BYTES,
                        encoding: Encoding::Safe("BF16".to_owned()),
                    },
                ));
            }
        }

        // Precompute updated hot_bytes before scanning/mutating so overflow fails cleanly.
        let updated_hot_bytes = if self.plan.hot_bytes != 0 {
            let replacement_map: HashMap<&str, &Tensor> =
                replacements.iter().map(|(k, t)| (k.as_str(), t)).collect();
            let tensor_bytes = self
                .tensors
                .iter()
                .filter(|(name, _)| self.is_hot(name))
                .try_fold(0u64, |acc, (name, orig)| {
                    let tensor = replacement_map.get(name.as_str()).copied().unwrap_or(orig);
                    acc.checked_add(tensor.bank_bytes(name)?)
                        .ok_or_else(|| err("Hot weight inventory overflow"))
                })?;
            Some(
                tensor_bytes
                    .checked_add(self.nvfp4_expert_bytes())
                    .ok_or_else(|| err("Hot weight inventory overflow"))?,
            )
        } else {
            None
        };

        // Read the validated overlay file ONCE into an immutable in-memory
        // snapshot, verify every BF16 weight across all 20 tensor spans on
        // that exact buffer, and compute the full-file SHA-256 over it so
        // subsequent tensor loads never reopen the file on disk (no TOCTOU).
        let (overlay_bytes, overlay_sha256) = read_and_validate_qwen4_index_overlay(
            &mut file,
            &canon_path,
            len_bytes,
            &header_buf,
            data_base,
            file_len,
            &spans,
        )?;
        let overlay_digest_hex: String =
            overlay_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let base_identity = self
            .gguf_source
            .as_ref()
            .map(|source| source.identity.as_str())
            .or(self.safe_identity.as_deref());
        let combined_identity = base_identity.map(|base_id| {
            let mut hasher = Sha256::new();
            hasher.update(b"qwen4-checkpoint-with-index-overlay-v1");
            hasher.update((base_id.len() as u64).to_le_bytes());
            hasher.update(base_id.as_bytes());
            hasher.update((QWEN4_INDEX_OVERLAY_LEAD as u64).to_le_bytes());
            hasher.update(overlay_sha256);
            hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        });

        // Commit atomically: every fallible check above has succeeded.
        for (key, tensor) in replacements {
            self.tensors.insert(key, tensor);
        }
        if let Some(hot_bytes) = updated_hot_bytes {
            self.plan.hot_bytes = hot_bytes;
        }
        self.index_overlay_lead = Some(QWEN4_INDEX_OVERLAY_LEAD);
        self.index_overlay_digest = Some(overlay_digest_hex);
        self.checkpoint_identity_with_overlay = combined_identity;
        self.index_overlay_snapshot = Some((canon_path, overlay_bytes));
        Ok(())
    }
    pub fn read(&mut self, name: &str, start: usize, rows: usize) -> Result<Arc<Weight>> {
        self.read_impl(name, start, rows, false)
    }

    /// Bounded positional read that skips `Store.cache` and `Store.protected`.
    /// Used by one-shot consumers (such as `Vision::load`) that retain the
    /// assembled tensors directly and are already budgeted separately.
    pub fn read_uncached(&mut self, name: &str, start: usize, rows: usize) -> Result<Weight> {
        let direct_gate = self.plan.use_direct_turn_floor();
        let weight = self.import_bounded_with(name, start, rows, false, || {
            super::memory::check_growth_headroom(direct_gate)
        })?;
        self.growth_bytes += weight.bytes()?;
        Ok(weight)
    }

    /// Import a bounded group through the ordinary checkpoint reader.
    fn read_expert_batch(
        &mut self,
        requests: &[(String, usize, usize)],
    ) -> Result<Vec<Arc<Weight>>> {
        requests
            .iter()
            .map(|(name, start, rows)| self.read(name, *start, *rows))
            .collect()
    }

    fn file(&mut self, path: &Path) -> Result<Arc<File>> {
        if let Some(file) = self.files.get(path) {
            return Ok(Arc::clone(file));
        }
        let file = Arc::new(File::open(path).map_err(err)?);
        self.files.insert(path.to_path_buf(), Arc::clone(&file));
        Ok(file)
    }

    fn path_arc(&mut self, path: &Path) -> Arc<PathBuf> {
        if let Some(arc) = self.file_paths.get(path) {
            return Arc::clone(arc);
        }
        let arc = Arc::new(path.to_path_buf());
        self.file_paths.insert(path.to_path_buf(), Arc::clone(&arc));
        arc
    }

    fn overlay_rows_slice<'a>(
        &'a self,
        d: &Tensor,
        start: usize,
        rows: usize,
    ) -> Result<Option<&'a [u8]>> {
        let Some((overlay_path, overlay_bytes)) = &self.index_overlay_snapshot else {
            return Ok(None);
        };
        if d.path != *overlay_path {
            return Ok(None);
        }
        let (offset, bytes) = d.range(start, rows)?;
        let start_idx = usize::try_from(offset)
            .map_err(|_| err("Qwen4 index overlay byte offset exceeds usize"))?;
        let byte_len = usize::try_from(bytes)
            .map_err(|_| err("Qwen4 index overlay byte span exceeds usize"))?;
        let end_idx = start_idx
            .checked_add(byte_len)
            .ok_or_else(|| err("Qwen4 index overlay byte span overflow"))?;
        let slice = overlay_bytes.get(start_idx..end_idx).ok_or_else(|| {
            err("Qwen4 index overlay descriptor span exceeds immutable snapshot length")
        })?;
        Ok(Some(slice))
    }

    /// Import `rows` rows of `d`: immutable overlay snapshot when `d` belongs to
    /// an attached index overlay, bytes a reader thread fetched for a single
    /// row, else a `pread` through the shared descriptor. A reader's error is
    /// dropped, never returned: it may be older than this lookup, and only the
    /// read done now says whether the row is readable.
    fn import_rows(&mut self, d: &Tensor, name: &str, start: usize, rows: usize) -> Result<Weight> {
        if let Some(bytes) = self.overlay_rows_slice(d, start, rows)? {
            return d.import_bytes(bytes, rows);
        }
        if let Encoding::SafeMxfp8(sc) = &d.encoding {
            let weight_file = self.file(&d.path)?;
            let scale_file = self.file(&sc.path)?;
            return d.read_mxfp8_rows(&weight_file, &scale_file, sc, start, rows, true);
        }
        let fetched = if rows == 1 {
            self.rows
                .as_ref()
                .and_then(|fetcher| fetcher.take(&(name.to_string(), start)))
        } else {
            None
        };
        let bytes = match fetched {
            Some((Ok(bytes), late)) => {
                LookupStats::count(if late {
                    &self.lookup.late
                } else {
                    &self.lookup.prefetched
                });
                bytes
            }
            fetched => {
                if fetched.is_some() {
                    LookupStats::count(&self.lookup.late);
                }
                let file = self.file(&d.path)?;
                d.read_rows(&file, start, rows)?
            }
        };
        if self.decision_only
            && !crate::accelerator::host_has_metal()
            && !crate::accelerator::host_has_cuda()
            && let Encoding::Gguf(ty) = d.encoding
            && let Some(weight) = cpu::decode(ty, &bytes, rows, d.width()?)?
        {
            return Ok(weight);
        }
        d.import_bytes(&bytes, rows)
    }

    fn read_impl(
        &mut self,
        name: &str,
        start: usize,
        rows: usize,
        lookup: bool,
    ) -> Result<Arc<Weight>> {
        let direct_gate = self.plan.use_direct_turn_floor();
        self.read_impl_with(name, start, rows, lookup, || {
            super::memory::check_growth_headroom(direct_gate)
        })
    }

    fn import_bounded_with(
        &mut self,
        name: &str,
        start: usize,
        rows: usize,
        lookup: bool,
        growth_check: impl FnOnce() -> Result<()>,
    ) -> Result<Weight> {
        let d = self.descriptor(name)?.clone();
        let (_, weight_bytes) = d.range(start, rows)?;
        let bytes = if let Encoding::SafeMxfp8(sc) = &d.encoding {
            let (_, scale_bytes) = d.mxfp8_scales_range(sc, start, rows)?;
            weight_bytes.saturating_add(scale_bytes)
        } else {
            weight_bytes
        };
        let cache_limit = self.cache_limit;
        // Refuse before allocation, also accounting for other models in this
        // process. Trim only the freelist shortfall: MLX's active count does
        // not include the freelist, so the trim cannot lower the budget
        // reading; the safety limit is decided by the live arrays.
        if let Some(limit) =
            self.active_limit(crate::cache_limit::coordinator().registered_pool_bytes())
        {
            super::memory::check_active_memory_budget(
                limit,
                crate::array::memory::anonymous_active_memory,
                crate::array::memory::cache_memory_bytes,
                crate::array::memory::trim_cache,
                std::thread::sleep,
            )?;
        }
        super::memory::maintain_freelist(self.plan.physical_bytes);
        // Full direct experts do not pass through this per-row importer;
        // token/PLE rows, auxiliary weights and fallback projection chunks
        // still consume the applicable headroom reserve.
        if cfg!(target_os = "macos") && self.growth_bytes >= 256 << 20 {
            growth_check()?;
            self.growth_bytes = 0;
        }
        self.evict_to(cache_limit.saturating_sub(self.import_staging_bytes()?))?;
        let weight = self.import_rows(&d, name, start, rows)?;
        let arrays: Vec<_> = [
            Some(&weight.values),
            weight.scales.as_ref(),
            weight.biases.as_ref(),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !lookup {
            MxArray::eval_arrays_with_context(&arrays, "qwen4::weights::loaded")?;
        }
        self.count_bytes_read(bytes);
        Ok(weight)
    }

    pub fn read_impl_with(
        &mut self,
        name: &str,
        start: usize,
        rows: usize,
        lookup: bool,
        growth_check: impl FnOnce() -> Result<()>,
    ) -> Result<Arc<Weight>> {
        if let Some(bank) = self.banks.get(name) {
            let d = self.descriptor(name)?;
            d.range(start, rows)?;
            return Ok(Arc::new(bank.slice_rows(start, rows)?));
        }
        let key = (name.to_string(), start, rows);
        if let Some(w) = self.cache.get(&key).cloned() {
            if !self.protected.contains(&key) {
                self.touch(key);
            }
            return Ok(w);
        }
        let weight = self.import_bounded_with(name, start, rows, lookup, growth_check)?;
        self.retain_read(name, key, weight, lookup, rows)
    }

    /// Cache, protect and account a freshly imported chunk.
    fn retain_read(
        &mut self,
        name: &str,
        key: (String, usize, usize),
        weight: Weight,
        lookup: bool,
        rows: usize,
    ) -> Result<Arc<Weight>> {
        let cache_limit = self.cache_limit;
        let d = self.descriptor(name)?.clone();
        // Embedding lookup already produces BF16 values. Retain that result
        // for a reused row instead of launching a dequantization on every
        // token/PLE access. Charge its actual bytes to the same bounded LRU;
        // expert matrices and persistent packed entries remain quantized.
        let weight = if rows == 1
            && weight.scales.is_some()
            && (name == "token_embd.weight"
                || name == "embed_tokens.weight"
                || name == "per_layer_token_embd.weight"
                || name.contains("ngram_embedding"))
        {
            Weight {
                dense_bf16: None,
                values: if lookup {
                    weight.dense_pending()?
                } else {
                    weight.dense()?
                },
                scales: None,
                biases: None,
                group: 0,
                bits: 0,
                mode: String::new(),
                q8_symmetric_128: false,
                qlinear: None,
            }
        } else {
            weight
        };
        let weight = Arc::new(weight);
        // Always-used projections have a protected segment; experts and sparse
        // rows use the remaining LRU. Cap protection at 75%, so new reads retain
        // staging headroom even for a different/BF16 checkpoint topology.
        // Assembled banks and protected chunks share the pinned allowance;
        // at least 25% stays available to the expert/row LRU.
        let protect_limit =
            (cache_limit.saturating_sub(self.slot_bytes) * 3 / 4).saturating_sub(self.bank_bytes);
        if (d.shape.len() <= 2
            || (d.shape.len() == 3 && d.shape[1] == 1 && residency::is_conv1d_weight(name)))
            && name != "token_embd.weight"
            && name != "embed_tokens.weight"
            && name != "per_layer_token_embd.weight"
            && !name.contains("ngram_embedding")
            && !name.contains(".experts.")
            && !name.contains("_exps.")
            && self.protected_bytes + weight.bytes()? <= protect_limit
        {
            self.protected.insert(key.clone());
            self.protected_bytes += weight.bytes()?;
        }
        self.cache_bytes += weight.bytes()?;
        self.growth_bytes += weight.bytes()?;
        self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
        if !self.protected.contains(&key) {
            self.touch(key.clone());
        }
        self.cache.insert(key, Arc::clone(&weight));
        Ok(weight)
    }
}

impl Tensor {
    /// Import `rows` rows from `start` straight from the checkpoint: raw
    /// safetensors bytes, or GGUF blocks through the K-quant repack. No cache
    /// or accounting is touched; the arrays are lazy.
    pub fn import_rows(&self, start: usize, rows: usize) -> Result<Weight> {
        let file = File::open(&self.path).map_err(err)?;
        if let Encoding::SafeMxfp8(sc) = &self.encoding {
            if sc.path == self.path {
                return self.read_mxfp8_rows(&file, &file, sc, start, rows, true);
            }
            let scale_file = File::open(&sc.path).map_err(err)?;
            return self.read_mxfp8_rows(&file, &scale_file, sc, start, rows, true);
        }
        self.import_bytes(&self.read_rows(&file, start, rows)?, rows)
    }

    pub(super) fn read_mxfp8_rows(
        &self,
        weight_file: &File,
        scale_file: &File,
        sc: &SafeMxfp8Scales,
        start: usize,
        rows: usize,
        cache_qlinear: bool,
    ) -> Result<Weight> {
        let width = self.width()?;
        if !width.is_multiple_of(32) {
            return Err(err("SSD MXFP8 tensor width must be divisible by 32"));
        }
        let w_buf = self.read_rows(weight_file, start, rows)?;
        let (sc_off, sc_bytes) = self.mxfp8_scales_range(sc, start, rows)?;
        let mut s_buf = vec![0u8; sc_bytes as usize];
        scale_file.read_exact_at(&mut s_buf, sc_off).map_err(err)?;
        self.import_mxfp8_bytes(&w_buf, &s_buf, rows, cache_qlinear)
    }

    pub(super) fn import_mxfp8_bytes(
        &self,
        w_buf: &[u8],
        s_buf: &[u8],
        rows: usize,
        cache_qlinear: bool,
    ) -> Result<Weight> {
        let width = self.width()?;
        if rows == 0 || !width.is_multiple_of(32) {
            return Err(err("SSD MXFP8 tensor width must be divisible by 32"));
        }
        let expected_w = self.row_bytes()?.saturating_mul(rows as u64);
        let expected_s = ((width / 32) as u64).saturating_mul(rows as u64);
        if w_buf.len() as u64 != expected_w || s_buf.len() as u64 != expected_s {
            return Err(err("SSD MXFP8 payload does not match its descriptor"));
        }
        let (chunks, rem) = w_buf.as_chunks::<4>();
        if !rem.is_empty() {
            return Err(err("SSD MXFP8 packed weight payload is not 4-byte aligned"));
        }
        let words: Vec<u32> = chunks.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let values = MxArray::from_uint32(&words, &[rows as i64, (width / 4) as i64])?;
        let scales = MxArray::from_uint8(s_buf, &[rows as i64, (width / 32) as i64])?;
        let w = Weight {
            dense_bf16: None,
            values,
            scales: Some(scales),
            biases: None,
            group: crate::models::quantized_linear::MXFP8_GROUP_SIZE,
            bits: crate::models::quantized_linear::MXFP8_BITS,
            mode: crate::models::quantized_linear::MXFP8_MODE.into(),
            q8_symmetric_128: false,
            qlinear: None,
        };
        Ok(if cache_qlinear {
            w.with_cached_qlinear()
        } else {
            w
        })
    }

    /// The checkpoint bytes of `rows` rows from `start`, through an open
    /// descriptor of the tensor's file.
    pub(super) fn read_rows(&self, file: &File, start: usize, rows: usize) -> Result<Vec<u8>> {
        let (offset, bytes) = self.range(start, rows)?;
        let mut buf = vec![0; bytes as usize];
        file.read_exact_at(&mut buf, offset).map_err(err)?;
        Ok(buf)
    }

    /// Decode the checkpoint bytes of `rows` consecutive rows into lazy arrays.
    pub(super) fn import_bytes(&self, buf: &[u8], rows: usize) -> Result<Weight> {
        self.import_bytes_with_cache(buf, rows, true)
    }

    pub(super) fn import_bytes_with_cache(
        &self,
        buf: &[u8],
        rows: usize,
        cache_qlinear: bool,
    ) -> Result<Weight> {
        if rows == 0 || buf.len() as u64 != self.row_bytes()?.saturating_mul(rows as u64) {
            return Err(err("SSD row payload does not match its descriptor"));
        }
        let shape = [rows as i64, self.width()? as i64];
        Ok(match &self.encoding {
            Encoding::SafeMxfp8(_) => {
                return Err(err(
                    "SafeMxfp8 tensor requires companion scales; use import_rows instead of import_bytes",
                ));
            }
            Encoding::SafeFp8E4M3(lut) => {
                let mut out = vec![0u16; buf.len()];
                for (dst, &src) in out.iter_mut().zip(buf.iter()) {
                    *dst = lut[src as usize];
                }
                Weight {
                    dense_bf16: None,
                    values: MxArray::from_bfloat16(&out, &shape)?,
                    scales: None,
                    biases: None,
                    group: 0,
                    bits: 0,
                    mode: String::new(),
                    q8_symmetric_128: false,
                    qlinear: None,
                }
            }
            Encoding::Safe(dtype) => {
                let values = match dtype.as_str() {
                    "U8" => MxArray::from_uint8(buf, &shape)?,
                    "F8_E4M3" => {
                        let lut = default_fp8_bf16_lut();
                        let mut out = vec![0u16; buf.len()];
                        for (dst, &src) in out.iter_mut().zip(buf.iter()) {
                            *dst = lut[src as usize];
                        }
                        MxArray::from_bfloat16(&out, &shape)?
                    }
                    "BF16" | "F16" => {
                        let v: Vec<u16> = buf
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| u16::from_le_bytes([b[0], b[1]]))
                            .collect();
                        if dtype == "BF16" {
                            MxArray::from_bfloat16(&v, &shape)?
                        } else {
                            MxArray::from_float16(&v, &shape)?
                        }
                    }
                    "F32" => MxArray::from_float32(
                        &buf.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b))
                            .collect::<Vec<_>>(),
                        &shape,
                    )?,
                    "I64" => MxArray::from_int64(
                        &buf.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|b| i64::from_le_bytes(*b))
                            .collect::<Vec<_>>(),
                        &shape,
                    )?,
                    other => {
                        return Err(err(format!(
                            "Unsupported SSD safetensors dtype {other} in import_bytes"
                        )));
                    }
                };
                Weight {
                    dense_bf16: None,
                    values,
                    scales: None,
                    biases: None,
                    group: 0,
                    bits: 0,
                    mode: String::new(),
                    q8_symmetric_128: false,
                    qlinear: None,
                }
            }
            Encoding::Gguf(ty) => {
                let tensor = GgufTensorInfo {
                    name: "weight".into(),
                    n_dims: 2,
                    dims: vec![self.width()? as u64, rows as u64],
                    tensor_type: *ty,
                    offset: 0,
                };
                let g = GgufFile {
                    version: 3,
                    tensor_count: 1,
                    metadata: HashMap::new(),
                    tensors: Vec::new(),
                    alignment: 32,
                    data_offset: 0,
                };
                let mut a: HashMap<String, MxArray> = load_gguf_tensor(
                    &mut Cursor::new(buf),
                    &g,
                    &tensor,
                    GgufLoadOptions {
                        verbose: false,
                        import_k_quants: true,
                    },
                )?
                .into_iter()
                .collect();
                let values = a
                    .remove("weight")
                    .ok_or_else(|| err("GGUF row reader produced no weight"))?;
                let scales = a.remove("weight.scales");
                let mut biases = a.remove("weight.biases");
                if let Some(zero) = symmetric_zero_point(*ty) {
                    biases = Some(
                        scales
                            .as_ref()
                            .ok_or_else(|| err("Missing affine scales"))?
                            .mul_scalar(-(zero as f64))?,
                    );
                }
                let (group, bits, mode) = if let Some(k) = ty.k_quant_format() {
                    (k.group_size() as i32, k.bits() as i32, k.mlx_mode())
                } else if matches!(ty, GgufTensorType::NVFP4) {
                    (16, 4, "nvfp4")
                } else if matches!(ty, GgufTensorType::MXFP4) {
                    (32, 4, "mxfp4")
                } else {
                    (
                        32,
                        match ty {
                            GgufTensorType::Q5_1 => 5,
                            GgufTensorType::Q8_0 => 8,
                            _ => 4,
                        },
                        "affine",
                    )
                };
                let w = Weight {
                    dense_bf16: None,
                    values,
                    scales,
                    biases,
                    group,
                    bits,
                    mode: mode.into(),
                    q8_symmetric_128: matches!(ty, GgufTensorType::Q8_0),
                    qlinear: None,
                };
                if cache_qlinear {
                    w.with_cached_qlinear()
                } else {
                    w
                }
            }
        })
    }
}

impl Store {
    /// True when the checkpoint's token embedding produces BF16 activations
    /// (GGUF quantized / BF16 or safetensors BF16), as opposed to FP32 fixtures.
    pub fn embedding_is_bf16(&self) -> bool {
        let Some(d) = self
            .tensors
            .get("token_embd.weight")
            .or_else(|| self.tensors.get("embed_tokens.weight"))
        else {
            return false;
        };
        match &d.encoding {
            Encoding::Gguf(ty) => !matches!(ty, GgufTensorType::F32 | GgufTensorType::F16),
            Encoding::Safe(dt) => dt == "BF16",
            Encoding::SafeFp8E4M3(_) | Encoding::SafeMxfp8(_) => true,
        }
    }

    pub fn dense(&mut self, name: &str) -> Result<MxArray> {
        if let Some(cached) = self.dense_cache.get(name) {
            return Ok(cached.clone());
        }
        let d = self.descriptor(name)?;
        let shape = d.shape.iter().map(|&i| i as i64).collect::<Vec<_>>();
        let rows = d.rows()?;
        let mut out = if let Some(bank) = self.banks.get(name)
            && bank.scales.is_none()
        {
            if bank.values.shape()?.as_ref() == shape.as_slice() {
                bank.values.clone()
            } else {
                bank.values.reshape(&shape)?
            }
        } else {
            self.read(name, 0, rows)?.dense()?.reshape(&shape)?
        };
        if (residency::is_ple_conv_weight(name)
            || (residency::is_linear_attn_conv_weight(name)
                && crate::accelerator::cuda_ops_available()))
            && out.dtype()? != DType::Float32
        {
            out = out.astype(DType::Float32)?;
        }
        if self.banks.contains_key(name) {
            self.dense_cache.insert(name.to_owned(), out.clone());
        }
        Ok(out)
    }

    pub fn integers(&self, name: &str) -> Result<Vec<u64>> {
        let d = self.descriptor(name)?;
        if !matches!(&d.encoding, Encoding::Safe(t) if t == "I64") || d.bytes > 4096 {
            return Err(err("Invalid PLE integer constants"));
        }
        let mut f = File::open(&d.path).map_err(err)?;
        f.seek(SeekFrom::Start(d.offset)).map_err(err)?;
        let mut b = vec![0; d.bytes as usize];
        f.read_exact(&mut b).map_err(err)?;
        Ok(b.as_chunks::<8>()
            .0
            .iter()
            .map(|x| u64::from_le_bytes(*x))
            .collect())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn install_test_bank(&mut self, name: &str, shape: Vec<usize>, weight: Weight) {
        let encoding = if weight.scales.is_some() {
            Encoding::Gguf(GgufTensorType::Q8_0)
        } else {
            Encoding::Safe("F32".to_owned())
        };
        self.tensors.insert(
            name.to_owned(),
            Tensor {
                path: PathBuf::new(),
                shape,
                offset: 0,
                bytes: 0,
                encoding,
            },
        );
        self.dense_cache.remove(name);
        self.paired_banks.retain(|(k, _), _| k != name);
        self.banks.insert(name.to_owned(), Arc::new(weight));
    }
}

/// `blk.{layer}.ffn_{gate|up|down}_exps.weight` -> `(layer, part)`.
pub fn routed_expert_tensor(name: &str) -> Option<(usize, usize)> {
    let (layer, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer = layer.parse::<usize>().ok()?;
    let part = [
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ]
    .iter()
    .position(|p| *p == rest)?;
    Some((layer, part))
}

struct Qwen4IndexOverlayHeader {
    metadata: Option<HashMap<String, String>>,
    tensors: HashMap<String, SafeDescriptor>,
}

fn validate_qwen4_index_overlay_config(config: &super::config::Config) -> Result<()> {
    if config.num_hidden_layers != QWEN4_INDEX_OVERLAY_NUM_LAYERS
        || config.hidden_size != QWEN4_INDEX_OVERLAY_HIDDEN_SIZE
        || config.hc_count != QWEN4_INDEX_OVERLAY_HC_COUNT
        || config.hc_lowrank != QWEN4_INDEX_OVERLAY_HC_LOWRANK
        || config.indexer_n_heads != QWEN4_INDEX_OVERLAY_INDEXER_N_HEADS
        || config.indexer_kv_heads != QWEN4_INDEX_OVERLAY_INDEXER_KV_HEADS
        || config.indexer_head_dim != QWEN4_INDEX_OVERLAY_INDEXER_HEAD_DIM
    {
        return Err(err(format!(
            "Qwen4 index overlay requires 40-layer Qwen4-35B-A3B geometry \
             (layers={QWEN4_INDEX_OVERLAY_NUM_LAYERS}, hidden={QWEN4_INDEX_OVERLAY_HIDDEN_SIZE}, \
             hc_count={QWEN4_INDEX_OVERLAY_HC_COUNT}, hc_lowrank={QWEN4_INDEX_OVERLAY_HC_LOWRANK}, \
             indexer_n_heads={QWEN4_INDEX_OVERLAY_INDEXER_N_HEADS}, \
             indexer_kv_heads={QWEN4_INDEX_OVERLAY_INDEXER_KV_HEADS}, \
             indexer_head_dim={QWEN4_INDEX_OVERLAY_INDEXER_HEAD_DIM}), got \
             (layers={}, hidden={}, hc_count={}, hc_lowrank={}, indexer_n_heads={}, \
             indexer_kv_heads={}, indexer_head_dim={})",
            config.num_hidden_layers,
            config.hidden_size,
            config.hc_count,
            config.hc_lowrank,
            config.indexer_n_heads,
            config.indexer_kv_heads,
            config.indexer_head_dim,
        )));
    }
    if !config.layer_types.is_empty()
        && (config.layer_types.len() != QWEN4_INDEX_OVERLAY_NUM_LAYERS
            || config.layer_types.iter().any(|kind| {
                !matches!(
                    kind.as_str(),
                    "linear_attention" | "full_attention" | "qwen_sparse_attention"
                )
            }))
    {
        return Err(err(
            "Qwen4 index overlay rejected invalid config.layer_types",
        ));
    }
    let qsa_layers: Vec<usize> = (0..config.num_hidden_layers)
        .filter(|&layer| !config.linear(layer))
        .collect();
    if qsa_layers != QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        return Err(err(format!(
            "Qwen4 index overlay requires QSA layers {:?}, got {qsa_layers:?}",
            QWEN4_INDEX_OVERLAY_QSA_LAYERS
        )));
    }
    Ok(())
}

fn parse_qwen4_index_overlay_header(header_buf: &[u8]) -> Result<Qwen4IndexOverlayHeader> {
    struct UniqueStringMap(HashMap<String, String>);

    impl<'de> Deserialize<'de> for UniqueStringMap {
        fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            struct MapVisitor;
            impl<'de> serde::de::Visitor<'de> for MapVisitor {
                type Value = UniqueStringMap;

                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a safetensors __metadata__ string map")
                }

                fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
                where
                    M: serde::de::MapAccess<'de>,
                {
                    let mut out = HashMap::new();
                    while let Some((k, v)) = map.next_entry::<String, String>()? {
                        if out.insert(k.clone(), v).is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "Duplicate __metadata__ key '{k}' in Qwen4 index overlay header"
                            )));
                        }
                    }
                    Ok(UniqueStringMap(out))
                }
            }
            deserializer.deserialize_map(MapVisitor)
        }
    }

    struct OverlayHeaderVisitor;

    impl<'de> serde::de::Visitor<'de> for OverlayHeaderVisitor {
        type Value = Qwen4IndexOverlayHeader;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a safetensors JSON header object")
        }

        fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
        where
            M: serde::de::MapAccess<'de>,
        {
            let mut metadata = None;
            let mut tensors = HashMap::new();
            while let Some(key) = map.next_key::<String>()? {
                if key == "__metadata__" {
                    if metadata.is_some() {
                        return Err(serde::de::Error::custom(
                            "Duplicate __metadata__ in Qwen4 index overlay header",
                        ));
                    }
                    metadata = Some(map.next_value::<UniqueStringMap>()?.0);
                } else {
                    let desc = map.next_value::<SafeDescriptor>()?;
                    if tensors.insert(key.clone(), desc).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "Duplicate tensor '{key}' in Qwen4 index overlay header"
                        )));
                    }
                }
            }
            Ok(Qwen4IndexOverlayHeader { metadata, tensors })
        }
    }

    let mut de = serde_json::Deserializer::from_slice(header_buf);
    let parsed =
        serde::Deserializer::deserialize_map(&mut de, OverlayHeaderVisitor).map_err(|e| {
            err(format!(
                "Invalid Qwen4 index overlay safetensors header: {e}"
            ))
        })?;
    de.end().map_err(|e| {
        err(format!(
            "Invalid trailing data in Qwen4 index overlay header: {e}"
        ))
    })?;
    Ok(parsed)
}

fn validate_overlay_bf16_descriptor(
    name: &str,
    desc: &SafeDescriptor,
    expected_shape: [usize; 2],
    expected_bytes: u64,
    data_base: u64,
    file_len: u64,
) -> Result<u64> {
    if desc.dtype != "BF16" {
        return Err(err(format!(
            "Qwen4 index overlay tensor '{name}' has dtype '{}', expected \"BF16\"",
            desc.dtype
        )));
    }
    if desc.shape != expected_shape {
        return Err(err(format!(
            "Qwen4 index overlay tensor '{name}' has shape {:?}, expected {expected_shape:?}",
            desc.shape
        )));
    }
    if desc.data_offsets[1].checked_sub(desc.data_offsets[0]) != Some(expected_bytes) {
        return Err(err(format!(
            "Qwen4 index overlay tensor '{name}' has invalid byte span {:?} (expected {expected_bytes} bytes)",
            desc.data_offsets
        )));
    }
    let abs_start = data_base
        .checked_add(desc.data_offsets[0])
        .ok_or_else(|| err(format!("Qwen4 index overlay offset overflow for '{name}'")))?;
    let abs_end = abs_start.checked_add(expected_bytes).ok_or_else(|| {
        err(format!(
            "Qwen4 index overlay end offset overflow for '{name}'"
        ))
    })?;
    if abs_end > file_len {
        return Err(err(format!(
            "Qwen4 index overlay tensor '{name}' ends at {abs_end}, beyond file length {file_len}"
        )));
    }
    Ok(abs_start)
}

fn read_and_validate_qwen4_index_overlay(
    file: &mut File,
    canon_path: &Path,
    len_bytes: [u8; 8],
    header_buf: &[u8],
    data_base: u64,
    file_len: u64,
    spans: &[(u64, u64, String)],
) -> Result<(Arc<Vec<u8>>, [u8; 32])> {
    let total_len = usize::try_from(file_len)
        .map_err(|_| err("Qwen4 index overlay file length exceeds usize"))?;
    let expected_payload_len = file_len
        .checked_sub(data_base)
        .ok_or_else(|| err("Qwen4 index overlay payload length underflow"))?;

    let mut raw_bytes = Vec::with_capacity(total_len);
    raw_bytes.extend_from_slice(&len_bytes);
    raw_bytes.extend_from_slice(header_buf);

    // Bound the read to `expected_payload_len + 1` so both truncation and
    // concurrent growth past `file_len` fail closed without unbounded growth.
    let read_cap = expected_payload_len.saturating_add(1);
    file.take(read_cap)
        .read_to_end(&mut raw_bytes)
        .map_err(|e| {
            err(format!(
                "Failed to read Qwen4 index overlay '{}': {e}",
                canon_path.display()
            ))
        })?;

    if raw_bytes.len() as u64 != file_len {
        return Err(err(format!(
            "Qwen4 index overlay '{}' changed size or was truncated during verification (read {} of {file_len} bytes)",
            canon_path.display(),
            raw_bytes.len()
        )));
    }

    // Validate every BF16 weight across all 20 tensor spans directly on the
    // exact immutable snapshot buffer that serves all subsequent tensor loads.
    for &(span_start, span_end, ref span_name) in spans {
        let start = usize::try_from(span_start).map_err(|_| {
            err(format!(
                "Qwen4 index overlay span start overflow for '{span_name}'"
            ))
        })?;
        let end = usize::try_from(span_end).map_err(|_| {
            err(format!(
                "Qwen4 index overlay span end overflow for '{span_name}'"
            ))
        })?;
        let slice = raw_bytes.get(start..end).ok_or_else(|| {
            err(format!(
                "Qwen4 index overlay tensor '{span_name}' span [{start}, {end}) exceeds buffer length {}",
                raw_bytes.len()
            ))
        })?;
        let (pairs, rem) = slice.as_chunks::<2>();
        if !rem.is_empty() {
            return Err(err(format!(
                "Qwen4 index overlay tensor '{span_name}' has odd byte length"
            )));
        }
        for &[lo, hi] in pairs {
            let bits = u16::from_le_bytes([lo, hi]);
            if (bits & 0x7f80) == 0x7f80 {
                return Err(err(format!(
                    "Qwen4 index overlay tensor '{span_name}' contains non-finite BF16 weight (bits=0x{bits:04x})"
                )));
            }
        }
    }

    let overlay_sha256: [u8; 32] = Sha256::digest(&raw_bytes).into();
    Ok((Arc::new(raw_bytes), overlay_sha256))
}

#[cfg(all(test, any(unix, windows)))]
mod prewarm_pause_tests {
    use super::*;
    use std::io::Write;
    use std::time::{Duration, Instant};

    #[test]
    fn safe_ple_prewarm_pauses_while_prefill_active_and_resumes_or_cancels() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_ple_prewarm_pause_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard.bin");
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&vec![0x5Au8; 4096]).unwrap();
        }
        let mapped = Arc::new(
            MappedFile::open(&path)
                .unwrap()
                .expect("non-empty temp shard should mmap"),
        );

        // 1. Paused while active_prefills > 0, resumes once decremented to 0.
        let cancel = Arc::new(AtomicBool::new(false));
        let active = Arc::new(AtomicUsize::new(1));
        let chunks_seen = Arc::new(AtomicUsize::new(0));
        let spans = vec![(Arc::clone(&mapped), 0u64, 4096u64)];
        let cancel_bg = Arc::clone(&cancel);
        let active_bg = Arc::clone(&active);
        let chunks_bg = Arc::clone(&chunks_seen);
        let handle = std::thread::spawn(move || {
            run_safe_ple_prewarm_pausable_with(
                spans,
                1024,
                &cancel_bg,
                Some(&active_bg),
                |_m, _off, _len| {
                    chunks_bg.fetch_add(1, Ordering::AcqRel);
                },
            )
        });
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(
            chunks_seen.load(Ordering::Acquire),
            0,
            "pre-warmer must not issue chunks while active_prefills > 0"
        );
        active.store(0, Ordering::Release);
        let (warmed, cancelled) = handle.join().unwrap();
        assert!(!cancelled);
        assert_eq!(warmed, 4096);
        assert_eq!(chunks_seen.load(Ordering::Acquire), 4);

        // 2. Cancels immediately even while paused on active_prefills > 0.
        let cancel2 = Arc::new(AtomicBool::new(false));
        let active2 = Arc::new(AtomicUsize::new(1));
        let spans2 = vec![(Arc::clone(&mapped), 0u64, 4096u64)];
        let cancel2_bg = Arc::clone(&cancel2);
        let active2_bg = Arc::clone(&active2);
        let handle2 = std::thread::spawn(move || {
            run_safe_ple_prewarm_pausable_with(
                spans2,
                1024,
                &cancel2_bg,
                Some(&active2_bg),
                |_m, _off, _len| {},
            )
        });
        std::thread::sleep(Duration::from_millis(15));
        cancel2.store(true, Ordering::Release);
        let (warmed2, cancelled2) = handle2.join().unwrap();
        assert!(cancelled2);
        assert_eq!(warmed2, 0);

        drop(mapped);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
