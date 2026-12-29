//! SSD-tiered 8-token-block KV swap pool (`NemoChonkSsdKvPool`) and load-time
//! planner (`NemoChonkSsdKvPlan`) for Mistral 5 / NemoChonk DSA long contexts.
//!
//! Architecture overview:
//! - Each NemoChonk DSA layer keeps `hot_slots_per_layer` 8-token KV slots
//!   (`Hkv = 1, D = 256` in FP8, INT8, or BF16) plus persistent device metadata
//!   (`bt: [max_blocks]` Int32, `res_bits: [res_words]` Uint32) in CUDA VRAM via
//!   [`NemoChonkSsdKvPlanes`].
//! - Linear Lightning Indexer planes (`index_k: [max_tokens, 128]` + optional
//!   `index_scales: [max_tokens]`) remain 100% resident in VRAM ONLY on
//!   `DsaMode::Full` layers (`DsaMode::Shared` layers allocate `0` index bytes
//!   and follow their anchor layer's top-K selection).
//! - Evicted dirty 8-token KV records spill to an unlinked/delete-on-close
//!   sparse [`SwapFile`] in layer-major order via a single FIFO async
//!   [`WriteBehind`] thread bounded by [`NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES`].
//! - Cold misses check the writer's in-flight RAM table first (100%
//!   read-after-write consistency, zero disk wait) and otherwise coalesce into
//!   contiguous runs (`<= 64` blocks) dispatched to a parallel [`ReadPool`]
//!   supporting both blocking exact faults and 1-step-ahead async `ReadWave`
//!   prefetching overlapped with decode compute.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
#[cfg(not(target_os = "windows"))]
use std::fs::OpenOptions;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub use mlx_paged_attn::nemochonk_ssd_kv::{
    NEMOCHONK_SSD_KV_PAGE_TOKENS, NemoChonkIndexLayerHandles, NemoChonkKvLayerHandles,
    NemoChonkSsdIndexFormat, NemoChonkSsdKvFormat, NemoChonkSsdKvPlanes,
};
use napi::{Error, Result};
use uuid::Uuid;

use super::config::{DsaMode, MixerKind, NemoChonkConfig};
use crate::array::{DType, MxArray};

/// Maximum combined producer-staging + queued/active async write-behind bytes
/// permitted at any instant (`16 MiB`).
pub const NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum contiguous logical 8-token blocks coalesced into a single SSD I/O.
const MAX_COALESCE_BLOCKS: usize = 64;

/// Source `LayerKVPool` page size (tokens per block) migrated by
/// [`NemoChonkSsdKvPool::migrate_from_paged_pool`].
#[cfg(not(target_os = "macos"))]
const SOURCE_PAGE_TOKENS: u32 = 32;

/// Maximum dirty 8-token blocks packed into a single write-behind sub-batch
/// (~4 MiB, clamped to `128..=1024` blocks, strictly `<= 16 MiB` for every format).
#[inline]
const fn max_write_batch_blocks(format: NemoChonkSsdKvFormat) -> usize {
    let n = (4 * 1024 * 1024) / format.record_bytes();
    if n < 128 {
        128
    } else if n > 1024 {
        1024
    } else {
        n
    }
}

const _: () = {
    assert!(
        (max_write_batch_blocks(NemoChonkSsdKvFormat::Fp8) as u64)
            * (NemoChonkSsdKvFormat::Fp8.record_bytes() as u64)
            <= NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
    assert!(
        (max_write_batch_blocks(NemoChonkSsdKvFormat::Int8) as u64)
            * (NemoChonkSsdKvFormat::Int8.record_bytes() as u64)
            <= NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
    assert!(
        (max_write_batch_blocks(NemoChonkSsdKvFormat::Bf16) as u64)
            * (NemoChonkSsdKvFormat::Bf16.record_bytes() as u64)
            <= NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES
    );
};

// ============================================================================
// Environment Helpers & Residency Bonus Quantization
// ============================================================================

fn parse_bool_env(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
}

fn env_disabled() -> bool {
    parse_bool_env("MLX_NEMOCHONK_SSD_KV_DISABLE") == Some(true)
}

fn env_force() -> bool {
    parse_bool_env("MLX_NEMOCHONK_SSD_KV_FORCE") == Some(true)
}

fn env_max_hot_mb() -> Option<u64> {
    std::env::var("MLX_NEMOCHONK_SSD_KV_MAX_HOT_MB")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
}

fn env_prefetch_enabled() -> bool {
    parse_bool_env("MLX_NEMOCHONK_SSD_KV_PREFETCH").unwrap_or(true)
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static TEST_SWAP_DIR_OVERRIDE: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Thread-local RAII override for the SSD-KV swap directory used in tests so
/// unwritable-path preflight tests never mutate process-global environment
/// variables or race with sibling tests.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct NemoChonkSwapDirOverrideGuard {
    prev: Option<PathBuf>,
}

#[cfg(feature = "test-hooks")]
impl NemoChonkSwapDirOverrideGuard {
    pub fn new(dir: PathBuf) -> Self {
        let prev = TEST_SWAP_DIR_OVERRIDE.with(|slot| slot.borrow_mut().replace(dir));
        Self { prev }
    }
}

#[cfg(feature = "test-hooks")]
impl Drop for NemoChonkSwapDirOverrideGuard {
    fn drop(&mut self) {
        TEST_SWAP_DIR_OVERRIDE.with(|slot| {
            *slot.borrow_mut() = self.prev.take();
        });
    }
}

fn swap_temp_dir() -> PathBuf {
    #[cfg(feature = "test-hooks")]
    if let Some(dir) = TEST_SWAP_DIR_OVERRIDE.with(|slot| slot.borrow().clone()) {
        return dir;
    }
    for var in ["MLX_NEMOCHONK_SSD_KV_DIR", "MLX_QWEN4_SSD_KV_DIR"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
    }
    std::env::temp_dir()
}

/// Configuration for the MFlashKV residency bonus applied to resident tokens in
/// `dsa_indexer_dual_topk_linear_cuda` (`sel_next`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResidencyBonusConfig {
    /// No residency bias (`0.0`).
    Disabled,
    /// Adaptive per-Full-layer integral controller added to `base_scale`,
    /// quantized to `0.25` steps so CUDA Graph cache keys stay tiny.
    Adaptive { base_scale: f32 },
}

impl ResidencyBonusConfig {
    /// Parse `MLX_NEMOCHONK_SSD_KV_RESIDENCY_BONUS` (`auto`, `0`, `off`,
    /// `false`, `none`, or a positive finite float).
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Adaptive { base_scale: 0.0 };
        };
        if s.eq_ignore_ascii_case("auto") {
            return Self::Adaptive { base_scale: 0.0 };
        }
        if s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("none")
        {
            return Self::Disabled;
        }
        if let Ok(v) = s.parse::<f32>()
            && v.is_finite()
        {
            if v <= 0.0 {
                return Self::Disabled;
            }
            return Self::Adaptive { base_scale: v };
        }
        Self::Adaptive { base_scale: 0.0 }
    }

    /// Read [`ResidencyBonusConfig`] from `MLX_NEMOCHONK_SSD_KV_RESIDENCY_BONUS`.
    pub fn from_env() -> Self {
        let raw = std::env::var("MLX_NEMOCHONK_SSD_KV_RESIDENCY_BONUS").ok();
        Self::parse(raw.as_deref())
    }
}

/// Quantize a raw residency bonus to `0.25`-step increments (`0.0, 0.25, 0.50,
/// ...`, clamped to `[0.0, 4.0]`) so CUDA Graph cache keys stay tiny across
/// consecutive decode steps.
#[inline]
pub fn quantize_residency_bonus(raw: f32) -> f32 {
    if !raw.is_finite() || raw <= 0.0 {
        return 0.0;
    }
    (raw.clamp(0.0, 4.0) * 4.0).round() * 0.25
}

// ============================================================================
// NemoChonkSsdKvPlan
// ============================================================================

/// Resolved load-time geometry and VRAM budget for [`NemoChonkSsdKvPool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkSsdKvPlan {
    pub kv_format: NemoChonkSsdKvFormat,
    pub index_format: NemoChonkSsdIndexFormat,
    pub virtual_window_tokens: u32,
    pub physical_window_tokens: u32,
    pub num_dsa_layers: usize,
    /// `true` for `DsaMode::Full` layers (own linear indexer planes); `false`
    /// for `DsaMode::Shared` layers (0 index VRAM bytes).
    pub has_indexer: Vec<bool>,
    /// Anchor DSA layer index (`layer` for `Full`, `anchor_dsa_idx` for `Shared`).
    pub anchor_of_layer: Vec<usize>,
    /// For each DSA layer: all DSA layers sharing its top-K (including itself
    /// when `Full`; empty when `Shared`).
    pub consumers_of_anchor: Vec<Vec<usize>>,
    /// Hot 8-token KV slots allocated per DSA layer.
    pub hot_slots_per_layer: u32,
    /// Total VRAM bytes occupied by linear indexer planes (`Full` layers ONLY).
    pub index_bytes: u64,
    /// Total planned budget (`index_bytes + hot_kv_bytes + meta_bytes + staging_bytes`).
    pub budget_bytes: u64,
}

impl NemoChonkSsdKvPlan {
    /// Resolve an SSD-KV plan for `config`, returning `None` by default when:
    /// - `NemoChonkSsdKvPlanes::is_supported()` is `false` (macOS / no CUDA),
    /// - `force_serial` is `true`,
    /// - `MLX_NEMOCHONK_SSD_KV_DISABLE` is `1`/`true`,
    /// - `config` has no sparse DSA layers or incompatible head/index dimensions,
    /// - `physical_window_tokens >= target_virtual` and `MLX_NEMOCHONK_SSD_KV_FORCE` is unset, or
    /// - `pool_budget_bytes` cannot fit `index_bytes + meta_bytes + staging + min_hot_slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        config: &NemoChonkConfig,
        kv_format: NemoChonkSsdKvFormat,
        index_format: NemoChonkSsdIndexFormat,
        physical_window_tokens: u32,
        trained_window_tokens: u32,
        pool_budget_bytes: u64,
        explicit_max_context: Option<u32>,
        force_serial: bool,
    ) -> Option<Self> {
        Self::resolve_with_overrides(
            config,
            kv_format,
            index_format,
            physical_window_tokens,
            trained_window_tokens,
            pool_budget_bytes,
            explicit_max_context,
            force_serial,
            NemoChonkSsdKvPlanes::is_supported(),
            env_disabled(),
            env_force(),
            env_max_hot_mb(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_with_overrides(
        config: &NemoChonkConfig,
        kv_format: NemoChonkSsdKvFormat,
        index_format: NemoChonkSsdIndexFormat,
        physical_window_tokens: u32,
        trained_window_tokens: u32,
        pool_budget_bytes: u64,
        explicit_max_context: Option<u32>,
        force_serial: bool,
        supported: bool,
        disabled_env: bool,
        force_env: bool,
        max_hot_mb: Option<u64>,
    ) -> Option<Self> {
        if !supported || force_serial || disabled_env {
            return None;
        }
        let dsa = config.dsa.as_ref()?;
        if dsa.topk == 0
            || config.n_kv_heads != 1
            || config.head_dim != 256
            || config.dsa_index_dim() != 128
        {
            return None;
        }
        let num_dsa_layers = config.num_dsa_layers();
        if num_dsa_layers == 0 {
            return None;
        }

        let mut has_indexer = vec![false; num_dsa_layers];
        let mut anchor_of_layer = vec![0usize; num_dsa_layers];
        let mut consumers_of_anchor: Vec<Vec<usize>> = vec![Vec::new(); num_dsa_layers];
        let mut seen = vec![false; num_dsa_layers];

        for block in &config.blocks {
            if block.mixer != MixerKind::Dsa {
                continue;
            }
            let l = block.dsa_layer_idx?;
            if l >= num_dsa_layers || seen[l] {
                return None;
            }
            seen[l] = true;
            match block.dsa_mode {
                DsaMode::Full => {
                    has_indexer[l] = true;
                    anchor_of_layer[l] = l;
                    consumers_of_anchor[l].push(l);
                }
                DsaMode::Shared { anchor_dsa_idx } => {
                    if anchor_dsa_idx >= num_dsa_layers || !has_indexer[anchor_dsa_idx] {
                        return None;
                    }
                    has_indexer[l] = false;
                    anchor_of_layer[l] = anchor_dsa_idx;
                    consumers_of_anchor[anchor_dsa_idx].push(l);
                }
                DsaMode::Off => return None,
            }
        }
        if !seen.into_iter().all(|s| s) {
            return None;
        }
        let num_full_layers = has_indexer.iter().filter(|&&f| f).count();
        if num_full_layers == 0 {
            return None;
        }

        let virtual_window_tokens = explicit_max_context
            .map_or(trained_window_tokens, |cap| trained_window_tokens.min(cap));
        if virtual_window_tokens == 0 {
            return None;
        }
        if physical_window_tokens >= virtual_window_tokens && !force_env {
            return None;
        }

        let max_logical_blocks =
            virtual_window_tokens.div_ceil(NEMOCHONK_SSD_KV_PAGE_TOKENS as u32);
        let res_words = max_logical_blocks.div_ceil(32).max(1);

        let index_bytes = (num_full_layers as u64)
            .checked_mul(u64::from(virtual_window_tokens))?
            .checked_mul(index_format.bytes_per_token() as u64)?;
        let meta_per_layer = u64::from(max_logical_blocks)
            .checked_mul(4)?
            .checked_add(u64::from(res_words).checked_mul(4)?)?;
        let meta_bytes = (num_dsa_layers as u64).checked_mul(meta_per_layer)?;
        let staging_bytes = NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES;
        let fixed_bytes = index_bytes
            .checked_add(meta_bytes)?
            .checked_add(staging_bytes)?;

        let remaining_kv_bytes = pool_budget_bytes.checked_sub(fixed_bytes)?;
        let bytes_per_slot_all_layers =
            (num_dsa_layers as u64).checked_mul(kv_format.record_bytes() as u64)?;
        if bytes_per_slot_all_layers == 0 {
            return None;
        }

        let min_hot_slots = u32::try_from(dsa.topk).ok()?.saturating_add(64);
        let mut hot_slots_per_layer =
            (remaining_kv_bytes / bytes_per_slot_all_layers).min(u64::from(u32::MAX)) as u32;

        if let Some(cap_mb) = max_hot_mb {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            let cap_slots = (cap_bytes / bytes_per_slot_all_layers).min(u64::from(u32::MAX)) as u32;
            hot_slots_per_layer = hot_slots_per_layer.min(cap_slots.max(min_hot_slots));
        }

        hot_slots_per_layer = hot_slots_per_layer.min(max_logical_blocks);
        if hot_slots_per_layer < min_hot_slots {
            return None;
        }

        let hot_kv_bytes = u64::from(hot_slots_per_layer).checked_mul(bytes_per_slot_all_layers)?;
        let budget_bytes = fixed_bytes.checked_add(hot_kv_bytes)?;
        let effective_physical = if force_env && physical_window_tokens >= virtual_window_tokens {
            hot_slots_per_layer
                .saturating_mul(NEMOCHONK_SSD_KV_PAGE_TOKENS as u32)
                .min(physical_window_tokens)
        } else {
            physical_window_tokens
        };

        Some(Self {
            kv_format,
            index_format,
            virtual_window_tokens,
            physical_window_tokens: effective_physical,
            num_dsa_layers,
            has_indexer,
            anchor_of_layer,
            consumers_of_anchor,
            hot_slots_per_layer,
            index_bytes,
            budget_bytes,
        })
    }

    /// Maximum logical 8-token blocks addressable by this plan.
    #[inline]
    pub fn max_logical_blocks(&self) -> u32 {
        self.virtual_window_tokens
            .div_ceil(NEMOCHONK_SSD_KV_PAGE_TOKENS as u32)
    }

    /// Validate internal plan invariants before allocating device planes.
    fn validate(&self) -> Result<()> {
        if self.num_dsa_layers == 0 {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPlan: num_dsa_layers must be > 0",
            ));
        }
        if self.virtual_window_tokens == 0 {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPlan: virtual_window_tokens must be > 0",
            ));
        }
        if self.hot_slots_per_layer == 0 {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPlan: hot_slots_per_layer must be > 0",
            ));
        }
        if self.has_indexer.len() != self.num_dsa_layers
            || self.anchor_of_layer.len() != self.num_dsa_layers
            || self.consumers_of_anchor.len() != self.num_dsa_layers
        {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPlan: layer metadata lengths do not match num_dsa_layers",
            ));
        }
        for l in 0..self.num_dsa_layers {
            let anchor = self.anchor_of_layer[l];
            if anchor >= self.num_dsa_layers || !self.has_indexer[anchor] {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPlan: layer {l} references invalid anchor {anchor}"
                )));
            }
            for &c in &self.consumers_of_anchor[l] {
                if c >= self.num_dsa_layers {
                    return Err(Error::from_reason(format!(
                        "NemoChonkSsdKvPlan: anchor {l} references out-of-range consumer {c}"
                    )));
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Telemetry Stats
// ============================================================================

/// Runtime telemetry counters for [`NemoChonkSsdKvPool`].
#[derive(Debug, Clone, Default)]
pub struct NemoChonkSsdKvStats {
    pub ssd_writes: u64,
    pub ssd_reads: u64,
    pub evictions: u64,
    pub hot_hits: u64,
    pub inflight_hits: u64,
    pub gpu_syncs: u64,
    pub prefill_sub_tiles: u64,
    pub read_waves: u64,
}

// ============================================================================
// SwapFile (OS-native private sparse delete-on-close / unlinked swap file)
// ============================================================================

fn query_swap_available_bytes(
    #[cfg(any(unix, windows))] file: &File,
    #[cfg(all(not(unix), not(windows)))] _file: &File,
) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `libc::statvfs` is a POD struct safe to zero-initialize, and
        // `file.as_raw_fd()` is a live open file descriptor.
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstatvfs(file.as_raw_fd(), &mut st) };
        if rc == 0 {
            let block_size = if st.f_frsize != 0 {
                st.f_frsize as u64
            } else {
                st.f_bsize as u64
            };
            return Some((st.f_bavail as u64).saturating_mul(block_size));
        }
        None
    }

    #[cfg(windows)]
    {
        use std::ffi::{OsStr, OsString};
        use std::os::windows::ffi::{OsStrExt, OsStringExt};
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            GetDiskFreeSpaceExW, GetFinalPathNameByHandleW,
        };

        let dir_path = (|| -> Option<PathBuf> {
            let handle = file.as_raw_handle() as _;
            let mut buf = vec![0u16; 1024];
            // SAFETY: `handle` is a live Win32 file handle and `buf` is writable.
            let len =
                unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, 0) };
            let final_len = if len == 0 {
                return None;
            } else if (len as usize) >= buf.len() {
                buf.resize((len as usize) + 1, 0);
                // SAFETY: `buf` now holds `len + 1` UTF-16 code units.
                let len2 = unsafe {
                    GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, 0)
                };
                if len2 == 0 || (len2 as usize) >= buf.len() {
                    return None;
                }
                len2 as usize
            } else {
                len as usize
            };
            let path = PathBuf::from(OsString::from_wide(&buf[..final_len]));
            path.parent().map(PathBuf::from)
        })()
        .unwrap_or_else(swap_temp_dir);

        let wide: Vec<u16> = OsStr::new(&dir_path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_bytes_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free_bytes: u64 = 0;
        // SAFETY: `wide` is NUL-terminated UTF-16 and all out-pointers are valid `u64`s.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_bytes_avail,
                &mut total_bytes,
                &mut total_free_bytes,
            )
        };
        if ok != 0 {
            Some(free_bytes_avail)
        } else {
            None
        }
    }

    #[cfg(all(not(unix), not(windows)))]
    {
        None
    }
}

#[cfg(windows)]
static NEXT_SWAP_FILE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(windows)]
fn windows_read_exact_at(file: &File, offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut cur_off = offset;
    while !buf.is_empty() {
        match file.seek_read(buf, cur_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("NemoChonk SwapFile short seek_read at offset {cur_off}"),
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                cur_off = cur_off.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn windows_write_all_at(file: &File, offset: u64, mut buf: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut cur_off = offset;
    while !buf.is_empty() {
        match file.seek_write(buf, cur_off) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "NemoChonk SwapFile seek_write returned 0 bytes",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                cur_off = cur_off.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

struct SwapFile {
    #[cfg(unix)]
    file: File,
    #[cfg(windows)]
    id: u64,
    #[cfg(windows)]
    file: Option<File>,
    #[cfg(all(not(unix), not(windows)))]
    file: Mutex<File>,
    #[cfg(not(unix))]
    #[cfg_attr(all(windows, not(test)), allow(dead_code))]
    path: PathBuf,
    kv_format: NemoChonkSsdKvFormat,
    max_logical_blocks: u32,
}

impl SwapFile {
    fn create(
        num_layers: usize,
        max_logical_blocks: u32,
        kv_format: NemoChonkSsdKvFormat,
    ) -> Result<Self> {
        if num_layers == 0 || max_logical_blocks == 0 {
            return Err(Error::from_reason(format!(
                "NemoChonk SwapFile::create: invalid geometry (layers={num_layers}, max_blocks={max_logical_blocks})"
            )));
        }
        let rec_bytes = kv_format.record_bytes() as u64;
        let required_bytes = (num_layers as u64)
            .checked_mul(u64::from(max_logical_blocks))
            .and_then(|blocks| blocks.checked_mul(rec_bytes))
            .ok_or_else(|| {
                Error::from_reason("NemoChonk SwapFile::create: KV swap byte size overflows u64")
            })?;

        let dir = swap_temp_dir();
        std::fs::create_dir_all(&dir).map_err(|e| {
            Error::from_reason(format!(
                "NemoChonk SwapFile::create: failed to ensure swap directory {}: {e}",
                dir.display()
            ))
        })?;

        let path = dir.join(format!(
            "mlx-nemochonk-ssd-kv-{}-{}.swap",
            std::process::id(),
            Uuid::new_v4()
        ));

        #[cfg(target_os = "windows")]
        let file = mlx_paged_attn::win_security::create_private_delete_on_close_file(
            &path, true, true,
        )
        .map_err(|e| {
            Error::from_reason(format!(
                "NemoChonk SwapFile::create: failed to create private sparse swap file {}: {e}",
                path.display()
            ))
        })?;

        #[cfg(not(target_os = "windows"))]
        let file = {
            let mut open_opts = OpenOptions::new();
            open_opts.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                open_opts.mode(0o600);
            }
            open_opts.open(&path).map_err(|e| {
                Error::from_reason(format!(
                    "NemoChonk SwapFile::create: failed to create swap file {}: {e}",
                    path.display()
                ))
            })?
        };

        #[cfg(unix)]
        {
            // Unlink immediately so the OS reclaims disk space even on crash/SIGKILL.
            std::fs::remove_file(&path).map_err(|e| {
                Error::from_reason(format!(
                    "NemoChonk SwapFile::create: failed to unlink swap file {}: {e}",
                    path.display()
                ))
            })?;
        }

        if let Some(avail) = query_swap_available_bytes(&file)
            && avail < required_bytes
        {
            drop(file);
            #[cfg(all(not(unix), not(windows)))]
            let _ = std::fs::remove_file(&path);
            return Err(Error::from_reason(format!(
                "NemoChonk SwapFile::create: insufficient free disk space in {} ({:.1} MiB available < {:.1} MiB required)",
                dir.display(),
                avail as f64 / (1024.0 * 1024.0),
                required_bytes as f64 / (1024.0 * 1024.0),
            )));
        }

        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(windows)]
            id: NEXT_SWAP_FILE_ID.fetch_add(1, Ordering::Relaxed),
            #[cfg(windows)]
            file: Some(file),
            #[cfg(all(not(unix), not(windows)))]
            file: Mutex::new(file),
            #[cfg(not(unix))]
            path,
            kv_format,
            max_logical_blocks,
        })
    }

    #[inline]
    fn record_bytes(&self) -> usize {
        self.kv_format.record_bytes()
    }

    #[inline]
    fn kv_offset(&self, layer: usize, block: u32) -> u64 {
        ((layer as u64) * u64::from(self.max_logical_blocks) + u64::from(block))
            * (self.kv_format.record_bytes() as u64)
    }

    #[cfg(windows)]
    fn open_read_handle(&self) -> io::Result<File> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle};
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, ReOpenFile,
        };
        let primary = self
            .file
            .as_ref()
            .ok_or_else(|| io::Error::other("NemoChonk SwapFile handle already closed"))?;
        // SAFETY: `primary.as_raw_handle()` is a live Win32 handle for the
        // duration of this call; `ReOpenFile` opens an independent read handle
        // directly on the live kernel file object with zero path TOCTOU.
        let raw = unsafe {
            ReOpenFile(
                primary.as_raw_handle() as _,
                FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                0,
            )
        };
        if raw.is_null() || raw == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is a fresh owned Win32 file handle returned by `ReOpenFile`.
        Ok(unsafe { File::from_raw_handle(raw as _) })
    }

    #[cfg(unix)]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(buf, offset)
    }

    #[cfg(unix)]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.file.write_all_at(buf, offset)
    }

    #[cfg(windows)]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| io::Error::other("NemoChonk SwapFile handle already closed"))?;
        windows_write_all_at(file, offset, buf)
    }

    #[cfg(all(not(unix), not(windows)))]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }

    #[cfg(all(not(unix), not(windows)))]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(buf)
    }
}

#[cfg(not(unix))]
impl Drop for SwapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            // Opened with `FILE_FLAG_DELETE_ON_CLOSE`: closing the handle
            // deletes the kernel file object automatically.
            let _ = self.file.take();
        }
        #[cfg(not(windows))]
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ============================================================================
// WriteBehind (single FIFO async writer thread with in-flight RAM lookup)
// ============================================================================

struct WriteRun {
    layer: usize,
    start_block: u32,
    count: u32,
    data_offset: usize,
}

struct WriteBatch {
    generation: u64,
    reserved_bytes: u64,
    data: Arc<Vec<u8>>,
    runs: Vec<WriteRun>,
    blocks: Vec<(usize, u32)>,
}

struct StagedWriteBatch {
    data: Vec<u8>,
    runs: Vec<WriteRun>,
    blocks: Vec<(usize, u32)>,
}

struct WriteBehindState {
    queue: VecDeque<WriteBatch>,
    /// In-flight `(layer, logical_block) -> (generation, data_buf, byte_offset)`.
    /// Enables 100% read-after-write consistency without waiting for disk flush.
    in_flight: HashMap<(usize, u32), (u64, Arc<Vec<u8>>, usize)>,
    reserved_bytes: u64,
    active_batch_bytes: u64,
    active_writing: bool,
    next_gen: u64,
    io_error: Option<String>,
    shutdown: bool,
}

struct WriteBehindShared {
    swap_file: Arc<SwapFile>,
    state: Mutex<WriteBehindState>,
    cv_work: Condvar,
    cv_space: Condvar,
}

struct StagingLease {
    shared: Arc<WriteBehindShared>,
    bytes: u64,
}

impl StagingLease {
    fn take(&mut self) -> u64 {
        let bytes = self.bytes;
        self.bytes = 0;
        bytes
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.reserved_bytes = state.reserved_bytes.saturating_sub(self.bytes);
            self.bytes = 0;
            self.shared.cv_space.notify_all();
        }
    }
}

struct WriterPanicGuard<'a> {
    shared: &'a WriteBehindShared,
}

impl Drop for WriterPanicGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.io_error.is_none() {
                state.io_error = Some("nemochonk-ssd-kv-writer thread panicked".to_string());
            }
            while let Some(dropped) = state.queue.pop_front() {
                let dropped_bytes = dropped.reserved_bytes;
                remove_batch_in_flight_entries(&mut state, &dropped);
                drop(dropped);
                state.reserved_bytes = state.reserved_bytes.saturating_sub(dropped_bytes);
            }
            let active_bytes = state.active_batch_bytes;
            state.active_batch_bytes = 0;
            state.reserved_bytes = state.reserved_bytes.saturating_sub(active_bytes);
            state.active_writing = false;
            state.in_flight.clear();
            self.shared.cv_space.notify_all();
        }
    }
}

struct WriteBehind {
    shared: Arc<WriteBehindShared>,
    handle: Option<JoinHandle<()>>,
}

impl WriteBehind {
    fn new(swap_file: Arc<SwapFile>) -> Result<Self> {
        let shared = Arc::new(WriteBehindShared {
            swap_file,
            state: Mutex::new(WriteBehindState {
                queue: VecDeque::new(),
                in_flight: HashMap::new(),
                reserved_bytes: 0,
                active_batch_bytes: 0,
                active_writing: false,
                next_gen: 1,
                io_error: None,
                shutdown: false,
            }),
            cv_work: Condvar::new(),
            cv_space: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("nemochonk-ssd-kv-writer".to_string())
            .spawn(move || writer_loop(worker_shared))
            .map_err(|e| {
                Error::from_reason(format!(
                    "NemoChonk WriteBehind::new: failed to spawn writer thread: {e}"
                ))
            })?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    fn reserve_staging(&self, bytes: u64) -> Result<StagingLease> {
        if bytes > NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES {
            return Err(Error::from_reason(format!(
                "NemoChonk WriteBehind::reserve_staging: requested {bytes} bytes exceeds staging budget {NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES}"
            )));
        }
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.io_error.is_none()
            && !state.shutdown
            && state.reserved_bytes.saturating_add(bytes)
                > NEMOCHONK_SSD_KV_WRITE_STAGING_BUDGET_BYTES
        {
            state = self
                .shared
                .cv_space
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPool async write-behind is shut down",
            ));
        }
        state.reserved_bytes = state.reserved_bytes.saturating_add(bytes);
        Ok(StagingLease {
            shared: Arc::clone(&self.shared),
            bytes,
        })
    }

    fn submit_with_lease(&self, mut lease: StagingLease, batch: StagedWriteBatch) -> Result<()> {
        let batch_bytes = batch.data.len() as u64;
        if batch_bytes != lease.bytes {
            return Err(Error::from_reason(format!(
                "NemoChonk WriteBehind::submit_with_lease: data length {batch_bytes} != leased bytes {}",
                lease.bytes
            )));
        }
        if batch.blocks.is_empty() {
            return Ok(());
        }
        let StagedWriteBatch { data, runs, blocks } = batch;
        let data = Arc::new(data);

        let err_msg = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(err) = &state.io_error {
                Some(format!(
                    "NemoChonkSsdKvPool async write-behind failed: {err}"
                ))
            } else if state.shutdown {
                Some("NemoChonkSsdKvPool async write-behind is shut down".to_string())
            } else {
                let reserved_bytes = lease.take();
                let generation = state.next_gen;
                state.next_gen = state.next_gen.wrapping_add(1).max(1);
                let rec_bytes = self.shared.swap_file.record_bytes();
                for (i, &(layer, block)) in blocks.iter().enumerate() {
                    let byte_off = i * rec_bytes;
                    state
                        .in_flight
                        .insert((layer, block), (generation, Arc::clone(&data), byte_off));
                }
                state.queue.push_back(WriteBatch {
                    generation,
                    reserved_bytes,
                    data,
                    runs,
                    blocks,
                });
                self.shared.cv_work.notify_one();
                None
            }
        };

        if let Some(msg) = err_msg {
            return Err(Error::from_reason(msg));
        }
        Ok(())
    }

    fn lookup_in_flight(&self, layer: usize, block: u32, dst: &mut [u8]) -> Result<bool> {
        let rec_bytes = self.shared.swap_file.record_bytes();
        if dst.len() != rec_bytes {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool in-flight lookup buffer len {} != expected {rec_bytes}",
                dst.len()
            )));
        }
        let hit = {
            let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(err) = &state.io_error {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool async write-behind failed: {err}"
                )));
            }
            state
                .in_flight
                .get(&(layer, block))
                .map(|(_, data, off)| (Arc::clone(data), *off))
        };
        let Some((data, off)) = hit else {
            return Ok(false);
        };
        let end = off.saturating_add(rec_bytes);
        let Some(src) = data.get(off..end) else {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool in-flight slice out of bounds ({off}..{end}, len={})",
                data.len()
            )));
        };
        dst.copy_from_slice(src);
        Ok(true)
    }

    fn drain(&self) -> Result<()> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while (!state.queue.is_empty() || state.active_writing) && !state.shutdown {
            state = self
                .shared
                .cv_space
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPool async write-behind is shut down",
            ));
        }
        Ok(())
    }

    fn check_health(&self) -> Result<()> {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.io_error {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool async write-behind failed: {err}"
            )));
        }
        if state.shutdown {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPool async write-behind is shut down",
            ));
        }
        Ok(())
    }

    fn mark_unusable(&self, msg: String) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.io_error.get_or_insert(msg);
        self.shared.cv_space.notify_all();
        self.shared.cv_work.notify_all();
    }

    fn shutdown(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            self.shared.cv_work.notify_all();
            self.shared.cv_space.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WriteBehind {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn writer_loop(shared: Arc<WriteBehindShared>) {
    let _panic_guard = WriterPanicGuard { shared: &shared };
    loop {
        let batch = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    return;
                }
                if state.io_error.is_some() {
                    while let Some(dropped) = state.queue.pop_front() {
                        let dropped_bytes = dropped.reserved_bytes;
                        remove_batch_in_flight_entries(&mut state, &dropped);
                        drop(dropped);
                        state.reserved_bytes = state.reserved_bytes.saturating_sub(dropped_bytes);
                    }
                    shared.cv_space.notify_all();
                    state = shared
                        .cv_work
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                if let Some(batch) = state.queue.pop_front() {
                    state.active_writing = true;
                    state.active_batch_bytes = batch.reserved_bytes;
                    break batch;
                }
                state = shared
                    .cv_work
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        let rec_bytes = shared.swap_file.record_bytes();
        let mut write_err: Option<String> = None;
        for run in &batch.runs {
            let byte_len = (run.count as usize).saturating_mul(rec_bytes);
            let end = run.data_offset.saturating_add(byte_len);
            let Some(slice) = batch.data.get(run.data_offset..end) else {
                write_err = Some(format!(
                    "write run out of bounds ({}..{}, len={})",
                    run.data_offset,
                    end,
                    batch.data.len()
                ));
                break;
            };
            let offset = shared.swap_file.kv_offset(run.layer, run.start_block);
            if let Err(err) = shared.swap_file.write_all_at(offset, slice) {
                write_err = Some(format!(
                    "pwrite failed (layer={}, block={}, count={}): {err}",
                    run.layer, run.start_block, run.count
                ));
                break;
            }
        }

        let batch_bytes = batch.reserved_bytes;
        let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        remove_batch_in_flight_entries(&mut state, &batch);
        drop(batch);
        state.reserved_bytes = state.reserved_bytes.saturating_sub(batch_bytes);
        state.active_batch_bytes = 0;
        if let Some(err) = write_err
            && state.io_error.is_none()
        {
            state.io_error = Some(err);
        }
        state.active_writing = false;
        shared.cv_space.notify_all();
    }
}

fn remove_batch_in_flight_entries(state: &mut WriteBehindState, batch: &WriteBatch) {
    for &(layer, block) in &batch.blocks {
        let key = (layer, block);
        if state
            .in_flight
            .get(&key)
            .is_some_and(|entry| entry.0 == batch.generation)
        {
            state.in_flight.remove(&key);
        }
    }
}

// ============================================================================
// ReadPool (parallel pread / ReOpenFile workers + async ReadWave)
// ============================================================================

struct ReadRun {
    layer: usize,
    start_block: u32,
    count: u32,
}

struct ReadRunResult {
    layer: usize,
    start_block: u32,
    count: u32,
    data: Vec<u8>,
}

struct ReadWaveJob {
    swap_file: Arc<SwapFile>,
    runs: Vec<ReadRun>,
    run_buffers: Vec<Mutex<Vec<u8>>>,
    next_run: AtomicUsize,
    remaining_runs: AtomicUsize,
    aborted: AtomicBool,
    done: AtomicBool,
    error: Mutex<Option<String>>,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

impl ReadWaveJob {
    fn new(swap_file: &Arc<SwapFile>, runs: Vec<ReadRun>) -> Arc<Self> {
        let num_runs = runs.len();
        let run_buffers = (0..num_runs).map(|_| Mutex::new(Vec::new())).collect();
        Arc::new(Self {
            swap_file: Arc::clone(swap_file),
            runs,
            run_buffers,
            next_run: AtomicUsize::new(0),
            remaining_runs: AtomicUsize::new(num_runs),
            aborted: AtomicBool::new(false),
            done: AtomicBool::new(num_runs == 0),
            error: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        })
    }

    fn signal_abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    fn record_error(&self, err: String) {
        {
            let mut slot = self.error.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(err);
            }
        }
        self.signal_abort();
    }
}

struct ReadRunGuard<'a> {
    job: &'a ReadWaveJob,
}

impl Drop for ReadRunGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.job
                .record_error("nemochonk-ssd-kv-reader worker panicked".to_string());
        }
        if self.job.remaining_runs.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _lock = self.job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.job.done.store(true, Ordering::Release);
            self.job.done_cv.notify_all();
        }
    }
}

struct ReadPoolState {
    shutdown: bool,
    job_id: u64,
    active_job: Option<Arc<ReadWaveJob>>,
    busy_workers: usize,
    max_active_workers: usize,
    claimed_workers: usize,
}

struct ReadPoolShared {
    state: Mutex<ReadPoolState>,
    cv_work: Condvar,
    cv_idle: Condvar,
}

struct WorkerJobGuard<'a> {
    shared: &'a ReadPoolShared,
    job: Option<Arc<ReadWaveJob>>,
}

impl Drop for WorkerJobGuard<'_> {
    fn drop(&mut self) {
        drop(self.job.take());
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.busy_workers = state.busy_workers.saturating_sub(1);
        if state.busy_workers == 0 {
            self.shared.cv_idle.notify_all();
        }
    }
}

/// Per-thread reader state: caches an independent `ReOpenFile` read handle on
/// Windows so parallel workers get lock-free concurrent NVMe queue depth.
struct WorkerReader {
    #[cfg(windows)]
    cached_handle: Option<(u64, File)>,
}

impl WorkerReader {
    fn new() -> Self {
        Self {
            #[cfg(windows)]
            cached_handle: None,
        }
    }

    #[cfg(windows)]
    fn clear_handle(&mut self) {
        self.cached_handle = None;
    }

    fn read_exact_at(
        &mut self,
        swap_file: &SwapFile,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<()> {
        #[cfg(windows)]
        {
            let id = swap_file.id;
            let file = match &self.cached_handle {
                Some((hid, file)) if *hid == id => file,
                _ => {
                    let file = swap_file.open_read_handle()?;
                    &self.cached_handle.insert((id, file)).1
                }
            };
            windows_read_exact_at(file, offset, dst)
        }
        #[cfg(not(windows))]
        {
            swap_file.read_exact_at(offset, dst)
        }
    }
}

struct ReadPool {
    shared: Arc<ReadPoolShared>,
    workers: Vec<JoinHandle<()>>,
    inline_reader: WorkerReader,
}

impl ReadPool {
    fn new() -> Result<Self> {
        let num_workers = thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(2, 4);
        let shared = Arc::new(ReadPoolShared {
            state: Mutex::new(ReadPoolState {
                shutdown: false,
                job_id: 0,
                active_job: None,
                busy_workers: 0,
                max_active_workers: 0,
                claimed_workers: 0,
            }),
            cv_work: Condvar::new(),
            cv_idle: Condvar::new(),
        });

        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(num_workers),
            inline_reader: WorkerReader::new(),
        };
        for idx in 0..num_workers {
            let worker_shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("nemochonk-ssd-kv-reader-{idx}"))
                .spawn(move || reader_worker_loop(worker_shared))
                .map_err(|e| {
                    Error::from_reason(format!(
                        "NemoChonk ReadPool::new: failed to spawn reader worker {idx}: {e}"
                    ))
                })?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    #[inline]
    fn target_workers(&self, num_runs: usize) -> usize {
        let max_workers = self.workers.len().max(1);
        num_runs.clamp(1, max_workers)
    }

    fn start_wave(&mut self, swap_file: &Arc<SwapFile>, runs: Vec<ReadRun>) -> Arc<ReadWaveJob> {
        let num_runs = runs.len();
        let job = ReadWaveJob::new(swap_file, runs);
        if num_runs == 0 {
            return job;
        }
        let target_workers = self.target_workers(num_runs);
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.job_id = state.job_id.wrapping_add(1);
        state.active_job = Some(Arc::clone(&job));
        state.max_active_workers = target_workers;
        state.claimed_workers = 0;
        for _ in 0..target_workers {
            self.shared.cv_work.notify_one();
        }
        job
    }

    fn finish_wave(&mut self, job: Arc<ReadWaveJob>, abort: bool) -> Result<Vec<ReadRunResult>> {
        if abort {
            job.signal_abort();
        } else if !job.done.load(Ordering::Acquire) {
            execute_read_wave(&job, &mut self.inline_reader);
            if !job.done.load(Ordering::Acquire) {
                let mut guard = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                while !job.done.load(Ordering::Acquire) {
                    guard = job.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if state
                .active_job
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(active, &job))
            {
                state.active_job = None;
                state.max_active_workers = 0;
            }
            while state.busy_workers > 0 {
                state = self
                    .shared
                    .cv_idle
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        if abort {
            return Ok(Vec::new());
        }
        if let Some(err) = job.error.lock().unwrap_or_else(|e| e.into_inner()).take() {
            return Err(Error::from_reason(err));
        }

        let mut results = Vec::with_capacity(job.runs.len());
        for (idx, run) in job.runs.iter().enumerate() {
            let data = std::mem::take(
                &mut *job.run_buffers[idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            results.push(ReadRunResult {
                layer: run.layer,
                start_block: run.start_block,
                count: run.count,
                data,
            });
        }
        Ok(results)
    }

    fn read_blocks_exact(
        &mut self,
        swap_file: &Arc<SwapFile>,
        runs: Vec<ReadRun>,
    ) -> Result<Vec<ReadRunResult>> {
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        if runs.len() <= 2 || self.workers.is_empty() {
            let rec_bytes = swap_file.record_bytes();
            let mut out = Vec::with_capacity(runs.len());
            for run in runs {
                let byte_len = (run.count as usize).checked_mul(rec_bytes).ok_or_else(|| {
                    Error::from_reason("NemoChonk ReadPool: read run byte size overflow")
                })?;
                let mut data = vec![0u8; byte_len];
                let offset = swap_file.kv_offset(run.layer, run.start_block);
                self.inline_reader
                    .read_exact_at(swap_file, offset, &mut data)
                    .map_err(|e| {
                        Error::from_reason(format!(
                            "NemoChonk SSD KV pread failed (layer={}, block={}, count={}): {e}",
                            run.layer, run.start_block, run.count
                        ))
                    })?;
                out.push(ReadRunResult {
                    layer: run.layer,
                    start_block: run.start_block,
                    count: run.count,
                    data,
                });
            }
            return Ok(out);
        }
        let job = self.start_wave(swap_file, runs);
        self.finish_wave(job, false)
    }

    fn abort_active_and_wait_idle(&self) {
        let active = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.max_active_workers = 0;
            state.active_job.take()
        };
        if let Some(job) = active {
            job.signal_abort();
            drop(job);
        }
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.busy_workers > 0 {
            state = self
                .shared
                .cv_idle
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn shutdown(&mut self) {
        let active = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            state.max_active_workers = 0;
            self.shared.cv_work.notify_all();
            state.active_job.take()
        };
        if let Some(job) = active {
            job.signal_abort();
            drop(job);
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        #[cfg(windows)]
        self.inline_reader.clear_handle();
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn reader_worker_loop(shared: Arc<ReadPoolShared>) {
    let mut last_job_id = 0u64;
    let mut reader = WorkerReader::new();
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    break None;
                }
                if state.job_id != last_job_id {
                    last_job_id = state.job_id;
                    if state.claimed_workers < state.max_active_workers
                        && let Some(active) = state.active_job.clone()
                    {
                        state.claimed_workers += 1;
                        state.busy_workers = state.busy_workers.saturating_add(1);
                        break Some(active);
                    }
                }
                state = shared
                    .cv_work
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(job) = job else {
            break;
        };
        let guard = WorkerJobGuard {
            shared: &shared,
            job: Some(job),
        };
        if let Some(job_ref) = guard.job.as_deref() {
            execute_read_wave(job_ref, &mut reader);
        }
    }
}

fn execute_read_wave(job: &ReadWaveJob, reader: &mut WorkerReader) {
    let total = job.runs.len();
    loop {
        if job.next_run.load(Ordering::Acquire) >= total {
            return;
        }
        let idx = job.next_run.fetch_add(1, Ordering::AcqRel);
        if idx >= total {
            return;
        }
        let _guard = ReadRunGuard { job };
        if job.aborted.load(Ordering::Acquire) {
            continue;
        }
        let run = &job.runs[idx];
        let rec_bytes = job.swap_file.record_bytes();
        let Some(byte_len) = (run.count as usize).checked_mul(rec_bytes) else {
            job.record_error("NemoChonk ReadPool: read run byte size overflow".to_string());
            continue;
        };
        let mut buf = vec![0u8; byte_len];
        let offset = job.swap_file.kv_offset(run.layer, run.start_block);
        if let Err(err) = reader.read_exact_at(&job.swap_file, offset, &mut buf) {
            job.record_error(format!(
                "NemoChonk SSD KV pread failed (layer={}, block={}, count={}): {err}",
                run.layer, run.start_block, run.count
            ));
            continue;
        }
        *job.run_buffers[idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = buf;
    }
}

/// Coalesce sorted `(layer, logical_block)` pairs into contiguous `ReadRun`s
/// capped at [`MAX_COALESCE_BLOCKS`] per run.
fn coalesce_read_runs(sorted_blocks: &[(usize, u32)]) -> Vec<ReadRun> {
    let mut runs: Vec<ReadRun> = Vec::new();
    for &(layer, block) in sorted_blocks {
        if let Some(last) = runs.last_mut()
            && last.layer == layer
            && last.start_block.checked_add(last.count) == Some(block)
            && (last.count as usize) < MAX_COALESCE_BLOCKS
        {
            last.count += 1;
        } else {
            runs.push(ReadRun {
                layer,
                start_block: block,
                count: 1,
            });
        }
    }
    runs
}

// ============================================================================
// Per-Layer Host State & Pending Async ReadWave
// ============================================================================

struct LayerState {
    bt_host: Vec<i32>,
    res_bits_host: Vec<u32>,
    slot_to_block: Vec<Option<u32>>,
    slot_dirty: Vec<bool>,
    slot_last_use: Vec<u64>,
    on_ssd: Vec<bool>,
    free_slots: Vec<u32>,
    /// Exact count of logical blocks that are currently evicted (`on_ssd[b] && bt_host[b] < 0`).
    cold_count: usize,
}

impl LayerState {
    fn new(hot_slots: u32, max_blocks: u32, res_words: u32) -> Self {
        let hot = hot_slots as usize;
        let max_b = max_blocks as usize;
        Self {
            bt_host: vec![-1; max_b],
            res_bits_host: vec![0u32; res_words as usize],
            slot_to_block: vec![None; hot],
            slot_dirty: vec![false; hot],
            slot_last_use: vec![0u64; hot],
            on_ssd: vec![false; max_b],
            free_slots: (0..hot_slots).rev().collect(),
            cold_count: 0,
        }
    }

    fn reset(&mut self, hot_slots: u32) {
        self.bt_host.fill(-1);
        self.res_bits_host.fill(0);
        self.slot_to_block.fill(None);
        self.slot_dirty.fill(false);
        self.slot_last_use.fill(0);
        self.on_ssd.fill(false);
        self.free_slots.clear();
        self.free_slots.extend((0..hot_slots).rev());
        self.cold_count = 0;
    }

    #[inline]
    fn has_cold(&self) -> bool {
        self.cold_count > 0
    }

    #[inline]
    fn set_res_bit(&mut self, block: u32) {
        let b = block as usize;
        self.res_bits_host[b >> 5] |= 1u32 << (b & 31);
    }

    #[inline]
    fn clear_res_bit(&mut self, block: u32) {
        let b = block as usize;
        self.res_bits_host[b >> 5] &= !(1u32 << (b & 31));
    }

    /// Pick an unpinned LRU victim slot not already in `chosen_slots`.
    ///
    /// Ordering priority (ascending): `(slot_last_use, slot_dirty, block_id)`.
    /// Tie-breaking equal `(last_use, dirty)` by logical `block_id` instead of
    /// physical `slot` keeps eviction decisions deterministic across `Full`
    /// anchor and `DsaMode::Shared` consumer layers regardless of slot layout.
    fn pick_lru_victim(
        &self,
        pinned: &HashSet<u32>,
        chosen_slots: &[u32],
    ) -> Option<(u32, u32, bool)> {
        let mut best: Option<(u64, u32, u32, bool)> = None;
        for (s_idx, block_opt) in self.slot_to_block.iter().enumerate() {
            let Some(block) = *block_opt else {
                continue;
            };
            let slot = s_idx as u32;
            if pinned.contains(&block) || chosen_slots.contains(&slot) {
                continue;
            }
            let ts = self.slot_last_use[s_idx];
            let dirty = self.slot_dirty[s_idx];
            let better = match best {
                None => true,
                Some((best_ts, _, best_block, best_dirty)) => {
                    (ts, dirty, block) < (best_ts, best_dirty, best_block)
                }
            };
            if better {
                best = Some((ts, slot, block, dirty));
            }
        }
        best.map(|(_, slot, block, dirty)| (slot, block, dirty))
    }
}

struct PendingReadWave {
    job: Option<Arc<ReadWaveJob>>,
    /// Blocks satisfied directly from `WriteBehind::in_flight` at submit time.
    inflight_records: Vec<(usize, u32, Vec<u8>)>,
    /// Complete deduplicated predicted block set per DSA layer (both already-hot
    /// hits AND cold misses, propagated from Full anchors to Shared consumers)
    /// so `complete_pending_wave_and_patch` protects all predicted resident blocks
    /// from eviction and refreshes their LRU timestamps.
    predicted_blocks_per_layer: Vec<Vec<u32>>,
    /// Blocks pinned across all layers when committing the wave (e.g., active
    /// frontier / tail blocks).
    pinned_tail_blocks: Vec<u32>,
    num_runs: u64,
}

#[cfg(test)]
static TEST_INJECT_ZERO_ALL_FAILURE: AtomicBool = AtomicBool::new(false);

/// RAII guard for cloned raw [`NemoChonkIndexLayerHandles`] during migration.
#[cfg(not(target_os = "macos"))]
struct OwnedIndexHandles(NemoChonkIndexLayerHandles);

#[cfg(not(target_os = "macos"))]
impl Drop for OwnedIndexHandles {
    fn drop(&mut self) {
        let raw = NemoChonkIndexLayerHandles {
            index_k: std::mem::replace(&mut self.0.index_k, std::ptr::null_mut()),
            index_scales: self.0.index_scales.take(),
        };
        // SAFETY: `raw` owns its cloned handles exclusively until drop here.
        unsafe { raw.delete_all() };
    }
}

// ============================================================================
// NemoChonkSsdKvPreflight & NemoChonkSsdKvPool
// ============================================================================

/// Pre-validated swap backing (`SwapFile` + `WriteBehind` + `ReadPool`) created
/// BEFORE clearing parked prefix state or dropping an active `LayerKVPool`.
///
/// Field drop order is CRITICAL on Windows: `reader` (`ReOpenFile` handles)
/// drops BEFORE `writer` and `swap` (primary `FILE_FLAG_DELETE_ON_CLOSE` handle).
pub struct NemoChonkSsdKvPreflight {
    reader: ReadPool,
    writer: WriteBehind,
    swap: Arc<SwapFile>,
    plan: NemoChonkSsdKvPlan,
}

impl NemoChonkSsdKvPreflight {
    /// Validate `plan`, create the private sparse [`SwapFile`] (including
    /// directory creation, Windows DACL/sparse setup, and disk-space preflight),
    /// and spawn the [`WriteBehind`] and [`ReadPool`] workers without touching
    /// GPU VRAM.
    pub fn prepare(plan: NemoChonkSsdKvPlan) -> Result<Self> {
        plan.validate()?;
        if !NemoChonkSsdKvPlanes::is_supported() {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPreflight::prepare: NemoChonkSsdKvPlanes is only supported on CUDA backends",
            ));
        }
        let max_blocks = plan.max_logical_blocks();
        let swap = Arc::new(SwapFile::create(
            plan.num_dsa_layers,
            max_blocks,
            plan.kv_format,
        )?);
        let writer = WriteBehind::new(Arc::clone(&swap))?;
        let reader = ReadPool::new()?;
        Ok(Self {
            reader,
            writer,
            swap,
            plan,
        })
    }
}

/// SSD-tiered 8-token-block KV swap pool with LRU eviction, FIFO async
/// write-behind, parallel SSD read pool, 1-step-ahead async `ReadWave`, and
/// `LayerKVPool` live migration for NemoChonk DSA.
pub struct NemoChonkSsdKvPool {
    pending_wave: Option<PendingReadWave>,
    // Field drop order is CRITICAL on Windows: `reader` (ReOpenFile handles)
    // drops BEFORE `writer` and `swap` (primary FILE_FLAG_DELETE_ON_CLOSE handle).
    reader: ReadPool,
    writer: WriteBehind,
    swap: Arc<SwapFile>,
    planes: Arc<NemoChonkSsdKvPlanes>,
    plan: NemoChonkSsdKvPlan,
    layers: Vec<LayerState>,
    request_tokens: Vec<u32>,
    step_counter: u64,
    planes_corrupted: bool,
    stats: NemoChonkSsdKvStats,
    prefetch_enabled: bool,
    residency_bonus_cfg: ResidencyBonusConfig,
    bonus_raw: Vec<f32>,
    bonus_quantized: Vec<f32>,
}

impl Drop for NemoChonkSsdKvPool {
    fn drop(&mut self) {
        self.discard_pending_wave();
        self.reader.shutdown();
        self.writer.shutdown();
    }
}

impl NemoChonkSsdKvPool {
    /// Allocate CUDA [`NemoChonkSsdKvPlanes`] from an already-validated
    /// [`NemoChonkSsdKvPreflight`], returning the intact `preflight` alongside
    /// the error if device-plane allocation fails so callers can drop it outside
    /// `pool_growth_lock()` or retry after releasing `LayerKVPool`.
    pub(crate) fn try_from_preflight(
        preflight: NemoChonkSsdKvPreflight,
    ) -> std::result::Result<Self, Box<(Error, NemoChonkSsdKvPreflight)>> {
        let max_blocks = preflight.plan.max_logical_blocks();
        let planes = match NemoChonkSsdKvPlanes::new(
            &preflight.plan.has_indexer,
            preflight.plan.hot_slots_per_layer,
            preflight.plan.virtual_window_tokens,
            preflight.plan.kv_format,
            preflight.plan.index_format,
        ) {
            Ok(planes) => Arc::new(planes),
            Err(err) => return Err(Box::new((Error::from_reason(err), preflight))),
        };
        let NemoChonkSsdKvPreflight {
            reader,
            writer,
            swap,
            plan,
        } = preflight;
        let res_words = planes.res_words();
        let layers = (0..plan.num_dsa_layers)
            .map(|_| LayerState::new(plan.hot_slots_per_layer, max_blocks, res_words))
            .collect();
        let residency_bonus_cfg = ResidencyBonusConfig::from_env();
        let init_q = match residency_bonus_cfg {
            ResidencyBonusConfig::Disabled => 0.0,
            ResidencyBonusConfig::Adaptive { base_scale } => quantize_residency_bonus(base_scale),
        };
        Ok(Self {
            pending_wave: None,
            reader,
            writer,
            swap,
            planes,
            plan: plan.clone(),
            layers,
            request_tokens: Vec::new(),
            step_counter: 0,
            planes_corrupted: false,
            stats: NemoChonkSsdKvStats::default(),
            prefetch_enabled: env_prefetch_enabled(),
            residency_bonus_cfg,
            bonus_raw: vec![0.0; plan.num_dsa_layers],
            bonus_quantized: vec![init_q; plan.num_dsa_layers],
        })
    }

    /// Allocate CUDA [`NemoChonkSsdKvPlanes`] and assemble a live
    /// [`NemoChonkSsdKvPool`] from a preflighted swap file + I/O worker set.
    #[allow(dead_code)]
    pub fn from_preflight(preflight: NemoChonkSsdKvPreflight) -> Result<Self> {
        Self::try_from_preflight(preflight).map_err(|err_box| err_box.0)
    }

    /// Allocate CUDA [`NemoChonkSsdKvPlanes`], create the private sparse
    /// [`SwapFile`], and spawn the [`WriteBehind`] and [`ReadPool`] workers.
    #[allow(dead_code)]
    pub fn new(plan: NemoChonkSsdKvPlan) -> Result<Self> {
        Self::from_preflight(NemoChonkSsdKvPreflight::prepare(plan)?)
    }

    /// Zero-copy cloned MLX array handles for `layer`'s hot KV, optional scale,
    /// `bt`, and `res_bits` device planes.
    pub fn kv_handles(&self, layer: usize) -> Result<NemoChonkKvLayerHandles> {
        self.check_health()?;
        self.planes
            .kv_pool_handles(layer)
            .map_err(Error::from_reason)
    }

    /// Zero-copy cloned MLX array handles for `layer`'s linear Lightning
    /// Indexer device planes (`Ok(None)` for `DsaMode::Shared` layers).
    pub fn index_handles(&self, layer: usize) -> Result<Option<NemoChonkIndexLayerHandles>> {
        self.check_health()?;
        self.planes
            .try_index_pool_handles(layer)
            .map_err(Error::from_reason)
    }

    /// Returns `true` if ANY DSA layer currently has evicted blocks on SSD.
    #[inline]
    pub fn has_cold_any(&self) -> bool {
        self.layers.iter().any(LayerState::has_cold)
    }

    /// Returns `true` if DSA `layer` currently has evicted blocks on SSD.
    #[inline]
    pub fn has_cold_layer(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(LayerState::has_cold)
    }

    /// Exact total CUDA device bytes allocated across all planes.
    #[inline]
    pub fn allocated_bytes(&self) -> u64 {
        self.planes.allocated_bytes()
    }

    /// Read-only view of runtime telemetry counters.
    #[inline]
    pub fn stats(&self) -> &NemoChonkSsdKvStats {
        &self.stats
    }

    /// Increment the prefill sub-tile telemetry counter.
    #[inline]
    pub fn add_prefill_sub_tiles(&mut self, count: u64) {
        self.stats.prefill_sub_tiles = self.stats.prefill_sub_tiles.saturating_add(count);
    }

    /// Exact committed token history for warm multi-turn prefix matching.
    #[inline]
    pub fn request_tokens(&self) -> &[u32] {
        &self.request_tokens
    }

    /// Resolved load-time plan backing this pool.
    #[inline]
    pub fn plan(&self) -> &NemoChonkSsdKvPlan {
        &self.plan
    }

    /// Whether 1-step-ahead `ReadWave` prefetching is enabled.
    #[inline]
    pub fn prefetch_enabled(&self) -> bool {
        self.prefetch_enabled
    }

    /// Toggle 1-step-ahead `ReadWave` prefetching (useful in tests/benchmarks).
    #[cfg(feature = "test-hooks")]
    #[inline]
    pub fn set_prefetch_enabled(&mut self, enabled: bool) {
        self.prefetch_enabled = enabled;
    }

    /// Test helper: returns `true` iff logical 8-token `block` is currently
    /// resident in a hot VRAM slot on DSA `layer`.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[inline]
    pub fn is_block_resident_for_test(&self, layer: usize, block: u32) -> bool {
        self.layers
            .get(layer)
            .and_then(|s| s.bt_host.get(block as usize))
            .is_some_and(|&slot| slot >= 0)
    }

    /// Test helper: returns `true` iff a background `ReadWave` is currently pending.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[inline]
    pub fn has_pending_wave_for_test(&self) -> bool {
        self.pending_wave.is_some()
    }

    /// Test helper: poison `planes_corrupted` so callers can test fail-closed teardown.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[inline]
    pub fn mark_poisoned_for_test(&mut self) {
        self.planes_corrupted = true;
    }

    /// Test helper: returns a zero-copy `MxArray` view of `layer`'s device
    /// `[res_words]` Uint32 residency bitmap plane.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn device_res_bits_array_for_test(&self, layer: usize) -> Result<MxArray> {
        self.check_health()?;
        let handle = self
            .planes
            .device_res_bits_handle(layer)
            .map_err(Error::from_reason)?;
        MxArray::from_handle(handle, "nemochonk::ssd_kv:device_res_bits_test")
    }

    /// Append committed tokens to the request token history, enforcing
    /// `plan.virtual_window_tokens`.
    pub fn record_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.check_health()?;
        let new_len = self
            .request_tokens
            .len()
            .checked_add(tokens.len())
            .ok_or_else(|| {
                Error::from_reason("NemoChonkSsdKvPool::record_tokens: token count overflow")
            })?;
        if new_len > self.plan.virtual_window_tokens as usize {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool::record_tokens: {new_len} exceeds virtual_window_tokens {}",
                self.plan.virtual_window_tokens
            )));
        }
        self.request_tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Fail-closed health check: returns `Err` if device planes were corrupted
    /// by a failed `zero_all` or H2D upload, or if the background write-behind
    /// worker hit an I/O error or shut down.
    pub fn check_health(&self) -> Result<()> {
        if self.planes_corrupted {
            return Err(Error::from_reason(
                "NemoChonkSsdKvPool: planes corrupted after failed device clear or H2D upload",
            ));
        }
        self.writer.check_health()
    }

    /// Quiesce any active `ReadWave` and drain [`WriteBehind`], check
    /// `check_cancel`, then clear all device planes via `planes.zero_all()`
    /// (setting `planes_corrupted = true` fail-closed on failure) and reset
    /// host block tables and `request_tokens`.
    ///
    /// If `check_cancel` returns `Err` BEFORE `zero_all()`, device planes and
    /// host metadata remain completely intact for the current sequence.
    pub fn reset_cancellable<F: FnMut() -> Result<()>>(
        &mut self,
        mut check_cancel: F,
    ) -> Result<()> {
        self.check_health()?;
        check_cancel()?;

        if let Some(wave) = self.pending_wave.take()
            && let Some(job) = wave.job
        {
            self.reader.finish_wave(job, true)?;
        }
        self.reader.abort_active_and_wait_idle();
        self.writer.drain()?;

        check_cancel()?;

        let zero_res = {
            #[cfg(test)]
            {
                if TEST_INJECT_ZERO_ALL_FAILURE.swap(false, Ordering::AcqRel) {
                    Err("injected zero_all failure".to_string())
                } else {
                    // SAFETY: All reader waves were aborted/joined, writer is drained,
                    // and `&mut self` guarantees exclusive CPU access.
                    unsafe { self.planes.zero_all() }
                }
            }
            #[cfg(not(test))]
            {
                // SAFETY: All reader waves were aborted/joined, writer is drained,
                // and `&mut self` guarantees exclusive CPU access.
                unsafe { self.planes.zero_all() }
            }
        };

        if let Err(err) = zero_res {
            let msg = format!("NemoChonkSsdKvPool::reset_cancellable: device clear failed: {err}");
            self.planes_corrupted = true;
            self.writer.mark_unusable(msg.clone());
            return Err(Error::from_reason(msg));
        }

        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        self.request_tokens.clear();
        self.step_counter = 0;
        let hot = self.plan.hot_slots_per_layer;
        for state in &mut self.layers {
            state.reset(hot);
        }
        self.bonus_raw.fill(0.0);
        let init_q = match self.residency_bonus_cfg {
            ResidencyBonusConfig::Disabled => 0.0,
            ResidencyBonusConfig::Adaptive { base_scale } => quantize_residency_bonus(base_scale),
        };
        self.bonus_quantized.fill(init_q);
        Ok(())
    }

    /// Prepare hot KV slots across ALL DSA layers up front for writing
    /// `num_tokens` starting at `start_pos`.
    ///
    /// - Evicts LRU unpinned victims as needed (D2H-flushing all dirty victims
    ///   across all layers in batched `read_kv_slots_batch` calls -> `WriteBehind`).
    /// - Faults back any partially written cold frontier block (`on_ssd[b] == true`)
    ///   so existing prefix tokens inside that 8-token block are preserved.
    /// - Delta-patches `bt` and `res_bits` across all layers in ONE coalesced
    ///   `apply_h2d_kv_and_meta_batch` call.
    /// - Returns `(kv_slot_mappings_per_layer, idx_slot_mapping)` ready for
    ///   `dsa_kv_index_store_decoupled_cuda`.
    pub fn prepare_write_tokens(
        &mut self,
        start_pos: usize,
        num_tokens: usize,
        pinned_blocks_per_layer: Option<&[HashSet<u32>]>,
    ) -> Result<(Vec<Vec<i32>>, Vec<i32>)> {
        self.check_health()?;
        if let Some(pinned) = pinned_blocks_per_layer
            && pinned.len() != self.layers.len()
        {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool::prepare_write_tokens: pinned_blocks_per_layer len {} != num_dsa_layers {}",
                pinned.len(),
                self.layers.len()
            )));
        }
        let all_layers: Vec<usize> = (0..self.layers.len()).collect();
        let kv_maps = self.prepare_write_layers_inner(
            &all_layers,
            start_pos,
            num_tokens,
            pinned_blocks_per_layer,
        )?;
        let idx_map: Vec<i32> = (0..num_tokens)
            .map(|i| {
                i32::try_from(start_pos + i).map_err(|_| {
                    Error::from_reason("NemoChonkSsdKvPool: token position overflows i32")
                })
            })
            .collect::<Result<Vec<i32>>>()?;
        Ok((kv_maps, idx_map))
    }

    /// Single-layer convenience wrapper over [`Self::prepare_write_tokens`].
    #[allow(dead_code)]
    pub fn prepare_write_layer_tokens(
        &mut self,
        layer: usize,
        start_pos: usize,
        num_tokens: usize,
    ) -> Result<Vec<i32>> {
        self.check_health()?;
        self.validate_layer(layer, "NemoChonkSsdKvPool::prepare_write_layer_tokens")?;
        let mut maps = self.prepare_write_layers_inner(&[layer], start_pos, num_tokens, None)?;
        Ok(maps.pop().unwrap_or_default())
    }

    /// Exact-mode fault-in for `anchor_layer` AND all of its `DsaMode::Shared`
    /// consumer layers (`plan.consumers_of_anchor[anchor_layer]`) simultaneously
    /// in ONE coalesced SSD read + D2H eviction + H2D upload pass.
    pub fn ensure_anchor_group_tokens_resident_exact(
        &mut self,
        anchor_layer: usize,
        token_ids: &[i32],
        pinned_blocks: &[u32],
    ) -> Result<()> {
        self.check_health()?;
        self.validate_layer(
            anchor_layer,
            "NemoChonkSsdKvPool::ensure_anchor_group_tokens_resident_exact",
        )?;
        let anchor = self.plan.anchor_of_layer[anchor_layer];
        let consumers = self.plan.consumers_of_anchor[anchor].clone();
        self.ensure_layers_tokens_resident_exact(&consumers, token_ids, pinned_blocks)
    }

    /// Flush all currently dirty hot slots of `layer` to [`WriteBehind`] in
    /// staging-budgeted (`<= 4 MiB`) batched D2H transfers (`sync_compute = true`).
    ///
    /// After this returns `Ok(())`, every resident block on `layer` is clean
    /// (`slot_dirty[s] == false`) and safely backed in `WriteBehind` / [`SwapFile`]
    /// (`on_ssd[b] == true`), allowing subsequent KV-partition loads on `layer`
    /// to overwrite slots with zero dirty evictions.
    pub fn flush_dirty_layer_to_swap(&mut self, layer: usize) -> Result<()> {
        self.check_health()?;
        self.validate_layer(layer, "NemoChonkSsdKvPool::flush_dirty_layer_to_swap")?;
        let dirty_victims: Vec<(usize, u32, u32)> = self.layers[layer]
            .slot_to_block
            .iter()
            .enumerate()
            .filter_map(|(s_idx, block_opt)| {
                let block = (*block_opt)?;
                if self.layers[layer].slot_dirty[s_idx] {
                    Some((layer, s_idx as u32, block))
                } else {
                    None
                }
            })
            .collect();
        if dirty_victims.is_empty() {
            return Ok(());
        }
        let _ = self.flush_dirty_victims_batched(&dirty_victims, false)?;
        Ok(())
    }

    /// Load a contiguous range of logical 8-token blocks `[start_block..end_block)`
    /// (`end_block - start_block <= hot_slots_per_layer`) exclusively into `layer`'s
    /// hot VRAM slots for KV-Partitioned Online-Softmax Flash-SSD Prefill:
    /// - Any dirty hot slots on `layer` are flushed to [`WriteBehind`] first so
    ///   evictions are clean.
    /// - Blocks already resident inside `[start_block..end_block)` stay in their
    ///   existing slots with zero redundant SSD read or H2D upload.
    /// - Blocks resident outside `[start_block..end_block)` are cleanly evicted
    ///   (`bt_host[b] = -1`, `res_bits[b] = 0`).
    /// - Missing backed blocks inside `[start_block..end_block)` are satisfied from
    ///   `WriteBehind` in-flight RAM or ONE coalesced sequential [`ReadPool`] pass,
    ///   uploaded in ONE `write_kv_slots_batch`, and followed by ONE bulk
    ///   `write_full_meta_layer_ex` sync of `bt` + `res_bits`.
    pub fn load_contiguous_partition_for_layer(
        &mut self,
        layer: usize,
        start_block: u32,
        end_block: u32,
    ) -> Result<()> {
        self.check_health()?;
        self.validate_layer(
            layer,
            "NemoChonkSsdKvPool::load_contiguous_partition_for_layer",
        )?;
        let max_blocks = self.plan.max_logical_blocks();
        if start_block >= end_block || end_block > max_blocks {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool::load_contiguous_partition_for_layer: invalid range [{start_block}..{end_block}) (max_blocks={max_blocks})"
            )));
        }
        let part_len = (end_block - start_block) as usize;
        let hot_slots = self.plan.hot_slots_per_layer as usize;
        if part_len > hot_slots {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool::load_contiguous_partition_for_layer: partition len {part_len} exceeds hot_slots_per_layer {hot_slots}"
            )));
        }

        // Defensively ensure no dirty slot on `layer` can be dropped on eviction.
        if self.layers[layer].slot_dirty.iter().any(|&d| d) {
            self.flush_dirty_layer_to_swap(layer)?;
        }

        // Phase 1 (read-only on `self.layers`): fetch every missing backed block
        // in `[start_block..end_block)` BEFORE mutating host metadata for error atomicity.
        let rec_bytes = self.plan.kv_format.record_bytes();
        let mut inflight_records: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut disk_reqs: Vec<(usize, u32)> = Vec::new();

        for b in start_block..end_block {
            let state = &self.layers[layer];
            if state.bt_host[b as usize] < 0 && state.on_ssd[b as usize] {
                let mut buf = vec![0u8; rec_bytes];
                if self.writer.lookup_in_flight(layer, b, &mut buf)? {
                    self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                    inflight_records.push((b, buf));
                } else {
                    disk_reqs.push((layer, b));
                }
            }
        }

        // Verify every out-of-partition resident block is already backed on SSD.
        for (s_idx, block_opt) in self.layers[layer].slot_to_block.iter().enumerate() {
            if let Some(b) = *block_opt
                && (b < start_block || b >= end_block)
                && !self.layers[layer].on_ssd[b as usize]
            {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::load_contiguous_partition_for_layer: invariant violation (layer={layer}, slot={s_idx}, block={b} not backed on SSD)"
                )));
            }
        }

        let disk_results = if disk_reqs.is_empty() {
            Vec::new()
        } else {
            let runs = coalesce_read_runs(&disk_reqs);
            let run_count = runs.len() as u64;
            let results = self.reader.read_blocks_exact(&self.swap, runs)?;
            self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(run_count);
            results
        };

        // Phase 2: Mutate host metadata atomically.
        // Assign strictly increasing timestamps across `[start_block..end_block)`
        // so subsequent LRU evictions naturally evict the oldest blocks first.
        let base_step = self.step_counter.saturating_add(1);
        self.step_counter = base_step.saturating_add(u64::from(end_block - start_block));

        let mut evicted_any = false;
        {
            let state = &mut self.layers[layer];
            for s_idx in 0..hot_slots {
                if let Some(b) = state.slot_to_block[s_idx] {
                    if b >= start_block && b < end_block {
                        state.slot_last_use[s_idx] =
                            base_step.saturating_add(u64::from(b - start_block));
                        self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                    } else {
                        state.bt_host[b as usize] = -1;
                        state.clear_res_bit(b);
                        state.slot_to_block[s_idx] = None;
                        state.slot_dirty[s_idx] = false;
                        state.slot_last_use[s_idx] = 0;
                        state.cold_count += 1;
                        state.free_slots.push(s_idx as u32);
                        self.stats.evictions = self.stats.evictions.saturating_add(1);
                        evicted_any = true;
                    }
                }
            }
        }

        let total_fetch =
            inflight_records.len() + disk_results.iter().map(|r| r.count as usize).sum::<usize>();
        let mut kv_ops: Vec<(usize, u32, *const u8)> = Vec::with_capacity(total_fetch);

        {
            let state = &mut self.layers[layer];
            for (b, buf) in &inflight_records {
                let b = *b;
                let Some(slot) = state.free_slots.pop() else {
                    self.planes_corrupted = true;
                    return Err(Error::from_reason(format!(
                        "NemoChonkSsdKvPool::load_contiguous_partition_for_layer: no free slot on layer {layer} for in-flight block {b}"
                    )));
                };
                state.bt_host[b as usize] = slot as i32;
                state.set_res_bit(b);
                state.slot_to_block[slot as usize] = Some(b);
                state.slot_dirty[slot as usize] = false;
                state.slot_last_use[slot as usize] =
                    base_step.saturating_add(u64::from(b - start_block));
                state.cold_count = state.cold_count.saturating_sub(1);
                kv_ops.push((layer, slot, buf.as_ptr()));
            }
            for res in &disk_results {
                for i in 0..(res.count as usize) {
                    let b = res.start_block + i as u32;
                    let Some(slot) = state.free_slots.pop() else {
                        self.planes_corrupted = true;
                        return Err(Error::from_reason(format!(
                            "NemoChonkSsdKvPool::load_contiguous_partition_for_layer: no free slot on layer {layer} for disk block {b}"
                        )));
                    };
                    state.bt_host[b as usize] = slot as i32;
                    state.set_res_bit(b);
                    state.slot_to_block[slot as usize] = Some(b);
                    state.slot_dirty[slot as usize] = false;
                    state.slot_last_use[slot as usize] =
                        base_step.saturating_add(u64::from(b - start_block));
                    state.cold_count = state.cold_count.saturating_sub(1);
                    let off = i * rec_bytes;
                    // SAFETY: `off + rec_bytes <= res.data.len()`, and `disk_results`
                    // remains alive across the synchronized H2D upload below.
                    let ptr = unsafe { res.data.as_ptr().add(off) };
                    kv_ops.push((layer, slot, ptr));
                }
            }
        }

        if !kv_ops.is_empty() {
            // SAFETY: `inflight_records` and `disk_results` stay alive across this
            // synchronized H2D batch, and `sync_compute = true` waits for any prior
            // GPU reader of `layer` before overwriting slots.
            if let Err(err) = unsafe { self.planes.write_kv_slots_batch(&kv_ops, true) } {
                self.planes_corrupted = true;
                return Err(Error::from_reason(err));
            }
            self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
            let dev_res = self.device_res_bits_vec(layer);
            // SAFETY: Compute was just synchronized above; upload full `bt` + `res_bits`.
            if let Err(err) = unsafe {
                self.planes.write_full_meta_layer_ex(
                    layer,
                    &self.layers[layer].bt_host,
                    &dev_res,
                    false,
                )
            } {
                self.planes_corrupted = true;
                return Err(Error::from_reason(err));
            }
            let anchor = self.plan.anchor_of_layer[layer];
            if anchor != layer {
                let anchor_res = self.device_res_bits_vec(anchor);
                // SAFETY: Compute was already synchronized above; refresh anchor's
                // intersected `res_bits` bitmap so `sel_res` never selects blocks
                // missing from this `Shared` consumer.
                if let Err(err) = unsafe {
                    self.planes.write_full_meta_layer_ex(
                        anchor,
                        &self.layers[anchor].bt_host,
                        &anchor_res,
                        false,
                    )
                } {
                    self.planes_corrupted = true;
                    return Err(Error::from_reason(err));
                }
            }
        } else if evicted_any {
            let dev_res = self.device_res_bits_vec(layer);
            // SAFETY: Sync compute before clearing out-of-partition `bt` entries.
            if let Err(err) = unsafe {
                self.planes.write_full_meta_layer_ex(
                    layer,
                    &self.layers[layer].bt_host,
                    &dev_res,
                    true,
                )
            } {
                self.planes_corrupted = true;
                return Err(Error::from_reason(err));
            }
            self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
            let anchor = self.plan.anchor_of_layer[layer];
            if anchor != layer {
                let anchor_res = self.device_res_bits_vec(anchor);
                // SAFETY: Compute was just synchronized above; refresh anchor's
                // intersected `res_bits` bitmap.
                if let Err(err) = unsafe {
                    self.planes.write_full_meta_layer_ex(
                        anchor,
                        &self.layers[anchor].bt_host,
                        &anchor_res,
                        false,
                    )
                } {
                    self.planes_corrupted = true;
                    return Err(Error::from_reason(err));
                }
            }
        }

        drop(disk_results);
        drop(inflight_records);
        Ok(())
    }

    /// Effective quantized (`0.25`-step) residency bonus for `full_layer` to
    /// pass into `dsa_indexer_dual_topk_linear_cuda`. Returns `0.0` whenever
    /// `full_layer` (and all its `Shared` consumers) have no cold blocks or
    /// residency bonus is disabled.
    #[inline]
    pub fn effective_residency_bonus(&self, full_layer: usize) -> f32 {
        let has_cold = self
            .plan
            .consumers_of_anchor
            .get(full_layer)
            .filter(|c| !c.is_empty())
            .map_or_else(
                || self.has_cold_layer(full_layer),
                |consumers| consumers.iter().any(|&c| self.has_cold_layer(c)),
            );
        if !has_cold {
            return 0.0;
        }
        match self.residency_bonus_cfg {
            ResidencyBonusConfig::Disabled => 0.0,
            ResidencyBonusConfig::Adaptive { .. } => {
                self.bonus_quantized.get(full_layer).copied().unwrap_or(0.0)
            }
        }
    }

    /// Abort and join any active background `ReadWave`, discarding its buffered
    /// results without mutating `bt_host`/`res_bits_host` or performing an H2D
    /// upload.
    ///
    /// Used at terminal decode boundaries (`end_ssd_kv_decode`) where the final
    /// step's speculative 1-step-ahead prefetch will never be consumed.
    pub fn discard_pending_wave(&mut self) {
        if let Some(wave) = self.pending_wave.take()
            && let Some(job) = wave.job
        {
            let _ = self.reader.finish_wave(job, true);
        }
    }

    /// Join any active background `ReadWave`, evict LRU victims as needed
    /// (D2H-flushing dirty victims to [`WriteBehind`]), and upload all cold KV
    /// blocks + `bt`/`res_bits` delta patches across all layers in ONE
    /// `apply_h2d_kv_and_meta_batch` call.
    pub fn complete_pending_wave_and_patch(&mut self, already_synced_compute: bool) -> Result<()> {
        self.check_health()?;
        let Some(wave) = self.pending_wave.take() else {
            return Ok(());
        };
        let run_results = match wave.job {
            Some(job) => self.reader.finish_wave(job, false)?,
            None => Vec::new(),
        };
        if wave.num_runs > 0 {
            self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(wave.num_runs);
        }

        let rec_bytes = self.plan.kv_format.record_bytes();
        let mut records_by_layer: Vec<Vec<(u32, Vec<u8>)>> = vec![Vec::new(); self.layers.len()];

        for (layer, block, data) in wave.inflight_records {
            if layer < self.layers.len() && self.layers[layer].bt_host[block as usize] < 0 {
                records_by_layer[layer].push((block, data));
            }
        }
        for res in run_results {
            for i in 0..(res.count as usize) {
                let block = res.start_block + i as u32;
                if res.layer < self.layers.len()
                    && self.layers[res.layer].bt_host[block as usize] < 0
                {
                    let off = i * rec_bytes;
                    records_by_layer[res.layer]
                        .push((block, res.data[off..off + rec_bytes].to_vec()));
                }
            }
        }

        let mut pinned_per_layer: Vec<HashSet<u32>> = vec![HashSet::new(); self.layers.len()];
        let hot_slots = self.plan.hot_slots_per_layer as usize;
        for (l, recs) in records_by_layer.iter().enumerate() {
            if recs.is_empty() {
                continue;
            }
            // Count unique cold blocks to install on layer `l`.
            let mut cold_set: HashSet<u32> = HashSet::with_capacity(recs.len());
            for &(b, _) in recs {
                cold_set.insert(b);
                pinned_per_layer[l].insert(b);
            }
            // Reserve room for `cold_set.len()` newly installed cold blocks so
            // pinning resident blocks can never exhaust all victims when an
            // oversubscribed wave exceeds `hot_slots`, while pinning 100% of
            // `pinned_tail_blocks` + `predicted_blocks_per_layer[l]` whenever
            // the combined set fits in `hot_slots`.
            let max_pinned_resident = hot_slots.saturating_sub(cold_set.len());
            let mut pinned_resident = 0usize;
            let state = &self.layers[l];

            for &b in &wave.pinned_tail_blocks {
                if state.bt_host[b as usize] >= 0 {
                    if pinned_resident < max_pinned_resident && pinned_per_layer[l].insert(b) {
                        pinned_resident += 1;
                    }
                } else {
                    pinned_per_layer[l].insert(b);
                }
            }
            if let Some(predicted) = wave.predicted_blocks_per_layer.get(l) {
                for &b in predicted {
                    if state.bt_host[b as usize] >= 0 {
                        if pinned_resident < max_pinned_resident && pinned_per_layer[l].insert(b) {
                            pinned_resident += 1;
                        }
                    } else {
                        pinned_per_layer[l].insert(b);
                    }
                }
            }
        }

        self.install_cold_records_batched(
            records_by_layer,
            &pinned_per_layer,
            already_synced_compute,
        )?;

        // Refresh `slot_last_use` for ALL resident blocks in the wave's predicted
        // set (both already-hot hits and newly installed cold blocks) so the
        // immediately following `prepare_write_tokens` for the new token never
        // evicts any block from the next token's predicted set.
        let step = self.step_counter;
        for (l, predicted) in wave.predicted_blocks_per_layer.iter().enumerate() {
            if l >= self.layers.len() {
                break;
            }
            let state = &mut self.layers[l];
            for &b in predicted {
                let slot_i = state.bt_host[b as usize];
                if slot_i >= 0 {
                    state.slot_last_use[slot_i as usize] = step;
                }
            }
        }
        Ok(())
    }

    /// Submit a 1-step-ahead async `ReadWave` from evaluated (or lazy) Full
    /// anchor `sel_next` `[topk]` / `[1, topk]` Int32 arrays.
    ///
    /// 1. Reads ALL Full layers' `sel_next` arrays in ONE coalesced
    ///    `planes.read_i32_arrays_d2h_batch(..., true)` call (`gpu_syncs += 1`).
    /// 2. Deduplicates token IDs -> unique cold 8-token blocks per anchor and
    ///    propagates them to all consumer layers (`consumers_of_anchor[anchor]`).
    /// 3. Updates the per-anchor adaptive residency bonus EMA (quantized to
    ///    `0.25` steps).
    /// 4. Satisfies in-flight writes from RAM and launches async [`ReadPool`]
    ///    reads in background for on-disk cold blocks.
    pub fn submit_read_wave_from_sel_next(
        &mut self,
        anchor_sel_next: &[(usize, &MxArray)],
        pinned_tail_blocks: &[u32],
    ) -> Result<()> {
        self.check_health()?;
        // Abort any stale uncompleted wave before starting a fresh one.
        if let Some(stale) = self.pending_wave.take()
            && let Some(job) = stale.job
        {
            self.reader.finish_wave(job, true)?;
        }
        if anchor_sel_next.is_empty() {
            return Ok(());
        }

        // Validate handles and evaluate any lazy arrays before D2H readback.
        let mut uneval: Vec<&MxArray> = Vec::new();
        let mut lengths: Vec<usize> = Vec::with_capacity(anchor_sel_next.len());
        for &(anchor_layer, arr) in anchor_sel_next {
            self.validate_layer(
                anchor_layer,
                "NemoChonkSsdKvPool::submit_read_wave_from_sel_next",
            )?;
            if arr.dtype()? != DType::Int32 {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::submit_read_wave_from_sel_next: layer {anchor_layer} sel_next must be Int32"
                )));
            }
            let len = usize::try_from(arr.size()?).map_err(|_| {
                Error::from_reason("NemoChonkSsdKvPool: sel_next size overflows usize")
            })?;
            lengths.push(len);
            if !arr.is_available() {
                uneval.push(arr);
            }
        }
        if !uneval.is_empty() {
            MxArray::eval_arrays(&uneval)?;
        }

        // Single coalesced D2H batch across all Full anchor layers.
        let mut host_sels: Vec<Vec<i32>> = lengths.iter().map(|&n| vec![0i32; n]).collect();
        let d2h_entries: Vec<(*mut mlx_sys::mlx_array, *mut i32, usize)> = anchor_sel_next
            .iter()
            .zip(host_sels.iter_mut())
            .map(|(&(_, arr), dst)| (arr.as_raw_ptr(), dst.as_mut_ptr(), dst.len()))
            .collect();
        // SAFETY: All handles are validated evaluated Int32 arrays, host buffers
        // are disjoint and sized to exact element counts, and `sync_compute = true`.
        unsafe { self.planes.read_i32_arrays_d2h_batch(&d2h_entries, true) }
            .map_err(Error::from_reason)?;
        self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);

        self.step_counter = self.step_counter.saturating_add(1);
        let step = self.step_counter;

        let max_blocks = self.plan.max_logical_blocks();
        let rec_bytes = self.plan.kv_format.record_bytes();
        let mut inflight_records: Vec<(usize, u32, Vec<u8>)> = Vec::new();
        let mut disk_requests: Vec<(usize, u32)> = Vec::new();
        let mut predicted_blocks_per_layer: Vec<Vec<u32>> = vec![Vec::new(); self.layers.len()];
        let mut dedup_blocks: Vec<u32> = Vec::new();

        for (&(anchor_layer, _), sel_tokens) in anchor_sel_next.iter().zip(host_sels.iter()) {
            let anchor = self.plan.anchor_of_layer[anchor_layer];
            dedup_blocks.clear();
            for &tok in sel_tokens {
                if tok < 0 {
                    continue;
                }
                let b = (tok as u32) / (NEMOCHONK_SSD_KV_PAGE_TOKENS as u32);
                if b < max_blocks {
                    dedup_blocks.push(b);
                }
            }
            dedup_blocks.sort_unstable();
            dedup_blocks.dedup();

            // Measure anchor-group hit/miss ratio (requiring hot residency
            // across anchor + all Shared consumers) and update adaptive bonus.
            let consumers = self.plan.consumers_of_anchor[anchor].clone();
            let mut anchor_hits = 0usize;
            let mut anchor_misses = 0usize;
            for &b in &dedup_blocks {
                let all_hot = consumers
                    .iter()
                    .all(|&c| self.layers[c].bt_host[b as usize] >= 0);
                if all_hot {
                    anchor_hits += 1;
                } else if consumers.iter().any(|&c| {
                    self.layers[c].bt_host[b as usize] < 0 && self.layers[c].on_ssd[b as usize]
                }) {
                    anchor_misses += 1;
                }
            }
            self.update_anchor_residency_bonus(anchor, anchor_hits, anchor_misses);

            // Propagate full predicted block set (hot + cold) to anchor + ALL
            // its Shared consumers, touching LRU timestamps for hot hits.
            for l in consumers {
                predicted_blocks_per_layer[l].extend_from_slice(&dedup_blocks);
                for &b in &dedup_blocks {
                    let slot_i = self.layers[l].bt_host[b as usize];
                    if slot_i >= 0 {
                        self.layers[l].slot_last_use[slot_i as usize] = step;
                        self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                    } else if self.layers[l].on_ssd[b as usize] {
                        let mut buf = vec![0u8; rec_bytes];
                        if self.writer.lookup_in_flight(l, b, &mut buf)? {
                            self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                            inflight_records.push((l, b, buf));
                        } else {
                            disk_requests.push((l, b));
                        }
                    }
                }
            }
        }

        for predicted in &mut predicted_blocks_per_layer {
            predicted.sort_unstable();
            predicted.dedup();
        }

        if inflight_records.is_empty() && disk_requests.is_empty() {
            return Ok(());
        }

        disk_requests.sort_unstable();
        disk_requests.dedup();
        let runs = coalesce_read_runs(&disk_requests);
        let num_runs = runs.len() as u64;
        let job = if runs.is_empty() {
            None
        } else {
            Some(self.reader.start_wave(&self.swap, runs))
        };

        self.stats.read_waves = self.stats.read_waves.saturating_add(1);
        self.pending_wave = Some(PendingReadWave {
            job,
            inflight_records,
            predicted_blocks_per_layer,
            pinned_tail_blocks: pinned_tail_blocks.to_vec(),
            num_runs,
        });
        Ok(())
    }

    /// Migrate a live sequence (`seq_len` tokens across 32-token `page_ids`)
    /// from an in-VRAM [`mlx_paged_attn::LayerKVPool`] into this SSD-KV pool:
    /// - Splits each 32-token page into up to 4 × 8-token SSD-KV records
    ///   (`K[8,256] | V[8,256] | KS | VS`).
    /// - Keeps the most recent `hot_slots_per_layer` blocks hot in VRAM
    ///   (`slot_dirty = true`) and writes older blocks directly to [`SwapFile`].
    /// - Copies 32-token indexer rows directly into linear VRAM `index_k`
    ///   (+ `index_scales` for FP8) for `DsaMode::Full` layers ONLY.
    /// - Syncs `bt_host` and `res_bits_host` to GPU for every layer at completion.
    ///
    /// Callers should call [`Self::record_tokens`] afterward to populate
    /// `request_tokens` for warm multi-turn prefix matching.
    pub fn migrate_from_paged_pool<F: FnMut() -> Result<()>>(
        &mut self,
        source_pool: &mlx_paged_attn::LayerKVPool,
        page_ids: &[u32],
        seq_len: usize,
        mut check_cancel: F,
    ) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            let _ = (source_pool, page_ids, seq_len);
            check_cancel()?;
            Err(Error::from_reason(
                "NemoChonkSsdKvPool::migrate_from_paged_pool is only supported on CUDA backends",
            ))
        }
        #[cfg(not(target_os = "macos"))]
        {
            use mlx_paged_attn::metal::MetalDtype;
            use std::ffi::c_void;

            self.check_health()?;
            check_cancel()?;
            if seq_len > self.plan.virtual_window_tokens as usize {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: seq_len {seq_len} > virtual_window_tokens {}",
                    self.plan.virtual_window_tokens
                )));
            }
            if source_pool.num_layers() != self.plan.num_dsa_layers {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: source num_layers {} != {}",
                    source_pool.num_layers(),
                    self.plan.num_dsa_layers
                )));
            }
            if source_pool.block_size() != SOURCE_PAGE_TOKENS {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: expected source block_size={SOURCE_PAGE_TOKENS}, got {}",
                    source_pool.block_size()
                )));
            }
            let src_cfg = source_pool.config();
            let src_layout = source_pool.layout();
            if src_cfg.num_kv_heads != 1
                || src_cfg.head_size != 256
                || !src_layout.values_token_major
                || src_layout.index_rows != SOURCE_PAGE_TOKENS
                || src_layout.index_dimension != 128
            {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: incompatible source geometry (hkv={}, d={}, vt={}, idx={}x{})",
                    src_cfg.num_kv_heads,
                    src_cfg.head_size,
                    src_layout.values_token_major,
                    src_layout.index_rows,
                    src_layout.index_dimension
                )));
            }

            let expected_kv_dtype = match self.plan.kv_format {
                NemoChonkSsdKvFormat::Fp8 => MetalDtype::Fp8E4M3Ue8m0,
                NemoChonkSsdKvFormat::Int8 => MetalDtype::Int8,
                NemoChonkSsdKvFormat::Bf16 => MetalDtype::BFloat16,
            };
            if source_pool.cache_dtype() != expected_kv_dtype {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: source cache_dtype {:?} != expected {expected_kv_dtype:?}",
                    source_pool.cache_dtype()
                )));
            }
            let expected_idx_dtype = match self.plan.index_format {
                NemoChonkSsdIndexFormat::Fp8 => MetalDtype::Fp8E4M3Ue8m0,
                NemoChonkSsdIndexFormat::Bf16 => MetalDtype::BFloat16,
            };
            if source_pool.index_dtype() != expected_idx_dtype {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: source index_dtype {:?} != expected {expected_idx_dtype:?}",
                    source_pool.index_dtype()
                )));
            }

            let needed_pages = seq_len.div_ceil(SOURCE_PAGE_TOKENS as usize);
            if page_ids.len() < needed_pages {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: page_ids len {} < needed {needed_pages} for seq_len={seq_len}",
                    page_ids.len()
                )));
            }

            // Start from a clean, zeroed slate while honouring cancellation.
            self.reset_cancellable(&mut check_cancel)?;
            if seq_len == 0 {
                return Ok(());
            }

            let num_layers = self.plan.num_dsa_layers;
            let kv_fmt = self.plan.kv_format;
            let idx_fmt = self.plan.index_format;
            let k_slot_bytes = kv_fmt.k_slot_bytes();
            let v_slot_bytes = kv_fmt.v_slot_bytes();
            let scale_slot_bytes = kv_fmt.scale_slot_bytes();
            let rec_bytes = kv_fmt.record_bytes();
            let sub_blocks_per_page = (SOURCE_PAGE_TOKENS as usize) / NEMOCHONK_SSD_KV_PAGE_TOKENS;

            let k_32_bytes = sub_blocks_per_page * k_slot_bytes;
            let s_32_bytes = sub_blocks_per_page * scale_slot_bytes;
            let idx_k_row_bytes = idx_fmt.k_bytes_per_token();
            let idx_s_row_bytes = idx_fmt.scale_bytes_per_token();
            let idx_k_32_bytes = (SOURCE_PAGE_TOKENS as usize) * idx_k_row_bytes;
            let idx_s_32_bytes = (SOURCE_PAGE_TOKENS as usize) * idx_s_row_bytes;

            let key_blob = k_32_bytes + s_32_bytes;
            let value_blob = k_32_bytes + s_32_bytes + idx_k_32_bytes + idx_s_32_bytes;
            let (src_key_blob, src_val_blob) =
                source_pool.block_blob_bytes().map_err(Error::from_reason)?;
            if src_key_blob as usize != key_blob || src_val_blob as usize != value_blob {
                return Err(Error::from_reason(format!(
                    "NemoChonkSsdKvPool::migrate_from_paged_pool: blob size mismatch ({src_key_blob}/{src_val_blob} vs {key_blob}/{value_blob})"
                )));
            }

            let layer_stride = key_blob + value_blob;
            let mut page_blob = vec![0u8; num_layers * layer_stride];

            // Clone Full-layer index handles once with RAII guards for zero leaks.
            let mut full_index_handles: Vec<Option<OwnedIndexHandles>> =
                Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let h = self
                    .planes
                    .try_index_pool_handles(l)
                    .map_err(Error::from_reason)?
                    .map(OwnedIndexHandles);
                full_index_handles.push(h);
            }

            let total_blocks = seq_len.div_ceil(NEMOCHONK_SSD_KV_PAGE_TOKENS);
            let hot_keep = (self.plan.hot_slots_per_layer as usize).min(total_blocks);
            let hot_start_block = total_blocks - hot_keep;

            let mut cold_page_buf = vec![0u8; sub_blocks_per_page * rec_bytes];
            let mut hot_records: Vec<(usize, u32, Vec<u8>)> = Vec::new();
            let mut idx_dsts: Vec<*mut mlx_sys::mlx_array> = Vec::new();
            let mut idx_offs: Vec<usize> = Vec::new();
            let mut idx_srcs: Vec<*const c_void> = Vec::new();
            let mut idx_lens: Vec<usize> = Vec::new();

            for (p_idx, &page_id) in page_ids[..needed_pages].iter().enumerate() {
                if let Err(err) = check_cancel() {
                    if p_idx > 0 {
                        self.planes_corrupted = true;
                    }
                    return Err(err);
                }
                if let Err(err) = source_pool.read_block_all_layers_into(page_id, &mut page_blob) {
                    self.planes_corrupted = true;
                    return Err(Error::from_reason(err));
                }
                self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);

                let page_tok_start = p_idx * (SOURCE_PAGE_TOKENS as usize);
                let valid_tokens = (seq_len - page_tok_start).min(SOURCE_PAGE_TOKENS as usize);
                let base_block = p_idx * sub_blocks_per_page;

                hot_records.clear();
                idx_dsts.clear();
                idx_offs.clear();
                idx_srcs.clear();
                idx_lens.clear();

                for l in 0..num_layers {
                    let l_base = l * layer_stride;
                    let k_slice = &page_blob[l_base..l_base + k_32_bytes];
                    let ks_slice = &page_blob[l_base + k_32_bytes..l_base + key_blob];
                    let v_base = l_base + key_blob;
                    let v_slice = &page_blob[v_base..v_base + k_32_bytes];
                    let vs_slice =
                        &page_blob[v_base + k_32_bytes..v_base + k_32_bytes + s_32_bytes];
                    let idx_k_base = v_base + k_32_bytes + s_32_bytes;
                    let idx_k_slice = &page_blob[idx_k_base..idx_k_base + idx_k_32_bytes];
                    let idx_s_base = idx_k_base + idx_k_32_bytes;
                    let idx_s_slice = &page_blob[idx_s_base..idx_s_base + idx_s_32_bytes];

                    // Split into up to 4 x 8-token SSD-KV blocks.
                    let mut cold_run_start: Option<u32> = None;
                    let mut cold_run_count: usize = 0;

                    for sub in 0..sub_blocks_per_page {
                        let b = base_block + sub;
                        if b >= total_blocks {
                            break;
                        }
                        let mut rec = vec![0u8; rec_bytes];
                        let k_off = sub * k_slot_bytes;
                        let v_off = sub * v_slot_bytes;
                        rec[..k_slot_bytes].copy_from_slice(&k_slice[k_off..k_off + k_slot_bytes]);
                        let v_rec = kv_fmt.v_record_offset();
                        rec[v_rec..v_rec + v_slot_bytes]
                            .copy_from_slice(&v_slice[v_off..v_off + v_slot_bytes]);
                        if scale_slot_bytes > 0 {
                            let s_off = sub * scale_slot_bytes;
                            let ks_rec = kv_fmt.k_scale_record_offset();
                            let vs_rec = kv_fmt.v_scale_record_offset();
                            rec[ks_rec..ks_rec + scale_slot_bytes]
                                .copy_from_slice(&ks_slice[s_off..s_off + scale_slot_bytes]);
                            rec[vs_rec..vs_rec + scale_slot_bytes]
                                .copy_from_slice(&vs_slice[s_off..s_off + scale_slot_bytes]);
                        }

                        if b < hot_start_block {
                            if cold_run_start.is_none() {
                                cold_run_start = Some(b as u32);
                            }
                            let dst_off = cold_run_count * rec_bytes;
                            cold_page_buf[dst_off..dst_off + rec_bytes].copy_from_slice(&rec);
                            cold_run_count += 1;
                            let state = &mut self.layers[l];
                            state.on_ssd[b] = true;
                            state.cold_count += 1;
                        } else {
                            let state = &mut self.layers[l];
                            let Some(slot) = state.free_slots.pop() else {
                                self.planes_corrupted = true;
                                return Err(Error::from_reason(format!(
                                    "NemoChonkSsdKvPool::migrate_from_paged_pool: no free hot slot on layer {l}"
                                )));
                            };
                            self.step_counter = self.step_counter.saturating_add(1);
                            state.bt_host[b] = slot as i32;
                            state.set_res_bit(b as u32);
                            state.slot_to_block[slot as usize] = Some(b as u32);
                            state.slot_dirty[slot as usize] = true;
                            state.slot_last_use[slot as usize] = self.step_counter;
                            hot_records.push((l, slot, rec));
                        }
                    }

                    if let Some(start_b) = cold_run_start
                        && cold_run_count > 0
                    {
                        let file_off = self.swap.kv_offset(l, start_b);
                        let write_len = cold_run_count * rec_bytes;
                        if let Err(e) = self
                            .swap
                            .write_all_at(file_off, &cold_page_buf[..write_len])
                        {
                            self.planes_corrupted = true;
                            return Err(Error::from_reason(format!(
                                "NemoChonkSsdKvPool::migrate_from_paged_pool: swap write failed (layer={l}, block={start_b}): {e}"
                            )));
                        }
                        self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(1);
                    }

                    // Copy linear indexer rows for Full layers ONLY.
                    if let Some(ref idx_h) = full_index_handles[l] {
                        let k_bytes = valid_tokens * idx_k_row_bytes;
                        idx_dsts.push(idx_h.0.index_k);
                        idx_offs.push(page_tok_start * idx_k_row_bytes);
                        idx_srcs.push(idx_k_slice.as_ptr().cast::<c_void>());
                        idx_lens.push(k_bytes);

                        if let Some(idx_s_ptr) = idx_h.0.index_scales
                            && idx_s_row_bytes > 0
                        {
                            let s_bytes = valid_tokens * idx_s_row_bytes;
                            idx_dsts.push(idx_s_ptr);
                            idx_offs.push(page_tok_start * idx_s_row_bytes);
                            idx_srcs.push(idx_s_slice.as_ptr().cast::<c_void>());
                            idx_lens.push(s_bytes);
                        }
                    }
                }

                // Upload hot KV slots for this page in one coalesced batch.
                if !hot_records.is_empty() {
                    let kv_ops: Vec<(usize, u32, *const u8)> = hot_records
                        .iter()
                        .map(|(l, s, buf)| (*l, *s, buf.as_ptr()))
                        .collect();
                    // SAFETY: `hot_records` live across this synchronized call;
                    // `self.planes` is freshly zeroed and untouched by compute.
                    if let Err(err) = unsafe {
                        self.planes
                            .apply_h2d_kv_and_meta_batch(&kv_ops, &[], &[], false)
                    } {
                        self.planes_corrupted = true;
                        return Err(Error::from_reason(err));
                    }
                }

                // Upload Full-layer linear indexer rows for this page in one batch.
                if !idx_dsts.is_empty() {
                    // SAFETY: `page_blob` and `full_index_handles` stay alive across
                    // this synchronized H2D batch, and offsets/lengths are strictly
                    // within `valid_tokens <= seq_len <= max_tokens`.
                    let ok = unsafe {
                        mlx_sys::mlx_cuda_kv_copy_h2d_batch_no_compute_sync(
                            idx_dsts.as_ptr(),
                            idx_offs.as_ptr(),
                            idx_srcs.as_ptr(),
                            idx_lens.as_ptr(),
                            idx_dsts.len(),
                        )
                    };
                    if !ok {
                        self.planes_corrupted = true;
                        return Err(Error::from_reason(
                            "NemoChonkSsdKvPool::migrate_from_paged_pool: index H2D batch failed",
                        ));
                    }
                }
            }

            // Poll cancellation once more before committing the final GPU metadata sync.
            if let Err(err) = check_cancel() {
                self.planes_corrupted = true;
                return Err(err);
            }

            // Sync full `bt_host` and device `res_bits` (intersected across
            // anchor + Shared consumers for anchors) to GPU for every DSA layer.
            for l in 0..self.layers.len() {
                let dev_res = self.device_res_bits_vec(l);
                // SAFETY: `self.planes` is exclusively owned here and untouched by compute.
                if let Err(err) = unsafe {
                    self.planes.write_full_meta_layer_ex(
                        l,
                        &self.layers[l].bt_host,
                        &dev_res,
                        false,
                    )
                } {
                    self.planes_corrupted = true;
                    return Err(Error::from_reason(err));
                }
            }

            Ok(())
        }
    }

    // ------------------------------------------------------------------------
    // Internal Helpers
    // ------------------------------------------------------------------------

    /// Compute the device `res_bits` word to upload for `layer`.
    ///
    /// For a `DsaMode::Full` anchor with one or more `DsaMode::Shared`
    /// consumers (`consumers_of_anchor[layer].len() > 1`), this returns the
    /// bitwise intersection (`&`) of `res_bits_host[word]` across the anchor
    /// and ALL of its consumers so `dsa_indexer_dual_topk_linear_cuda` can
    /// never select a block in `sel_res` that is missing from any consumer.
    #[inline]
    fn device_res_bits_word(&self, layer: usize, word: usize) -> u32 {
        let consumers = &self.plan.consumers_of_anchor[layer];
        if consumers.len() > 1 {
            consumers
                .iter()
                .fold(u32::MAX, |acc, &c| acc & self.layers[c].res_bits_host[word])
        } else {
            self.layers[layer].res_bits_host[word]
        }
    }

    /// Compute the full device `res_bits` bitmap for `layer` (applying
    /// anchor-group intersection when `consumers_of_anchor[layer].len() > 1`).
    fn device_res_bits_vec(&self, layer: usize) -> Vec<u32> {
        let num_words = self.layers[layer].res_bits_host.len();
        let consumers = &self.plan.consumers_of_anchor[layer];
        if consumers.len() > 1 {
            let mut out = vec![u32::MAX; num_words];
            for &c in consumers {
                for (dst, &src) in out.iter_mut().zip(self.layers[c].res_bits_host.iter()) {
                    *dst &= src;
                }
            }
            out
        } else {
            self.layers[layer].res_bits_host.clone()
        }
    }

    /// Build deduplicated `(layer, word_idx, device_word)` H2D patches for all
    /// mutated `(layer, word_idx)` entries, automatically propagating any
    /// `DsaMode::Shared` consumer update to its anchor's intersected `res_bits`.
    fn build_device_res_patches(&self, mutated_words: &[(usize, u32)]) -> Vec<(usize, u32, u32)> {
        let mut expanded: Vec<(usize, u32)> = Vec::with_capacity(mutated_words.len() * 2);
        for &(l, w) in mutated_words {
            expanded.push((l, w));
            let anchor = self.plan.anchor_of_layer[l];
            if anchor != l {
                expanded.push((anchor, w));
            }
        }
        expanded.sort_unstable();
        expanded.dedup();
        expanded
            .into_iter()
            .map(|(l, w)| (l, w, self.device_res_bits_word(l, w as usize)))
            .collect()
    }

    fn validate_layer(&self, layer: usize, ctx: &str) -> Result<()> {
        if layer >= self.layers.len() {
            return Err(Error::from_reason(format!(
                "{ctx}: layer {layer} out of range (num_dsa_layers = {})",
                self.layers.len()
            )));
        }
        Ok(())
    }

    fn update_anchor_residency_bonus(&mut self, anchor: usize, hits: usize, misses: usize) {
        let ResidencyBonusConfig::Adaptive { base_scale } = self.residency_bonus_cfg else {
            return;
        };
        let total = hits + misses;
        if total == 0 {
            return;
        }
        // Integral/EMA controller: high miss ratio nudges bonus up, low miss ratio relaxes.
        let miss_ratio = misses as f32 / total as f32;
        let target_miss_ratio = 0.05f32;
        let delta = (miss_ratio - target_miss_ratio) * 0.5;
        let next_raw = (self.bonus_raw[anchor] + delta).clamp(0.0, 2.5);
        self.bonus_raw[anchor] = next_raw;
        self.bonus_quantized[anchor] = quantize_residency_bonus(base_scale + next_raw);
    }

    /// Core implementation shared by [`Self::prepare_write_tokens`] and
    /// [`Self::prepare_write_layer_tokens`].
    fn prepare_write_layers_inner(
        &mut self,
        target_layers: &[usize],
        start_pos: usize,
        num_tokens: usize,
        pinned_blocks_per_layer: Option<&[HashSet<u32>]>,
    ) -> Result<Vec<Vec<i32>>> {
        if num_tokens == 0 {
            return Ok(vec![Vec::new(); target_layers.len()]);
        }
        let end_pos = start_pos.checked_add(num_tokens).ok_or_else(|| {
            Error::from_reason("NemoChonkSsdKvPool::prepare_write_tokens: position overflow")
        })?;
        if end_pos > self.plan.virtual_window_tokens as usize {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool::prepare_write_tokens: end_pos {end_pos} exceeds virtual_window_tokens {}",
                self.plan.virtual_window_tokens
            )));
        }

        let first_block = (start_pos / NEMOCHONK_SSD_KV_PAGE_TOKENS) as u32;
        let last_block = ((end_pos - 1) / NEMOCHONK_SSD_KV_PAGE_TOKENS) as u32;
        let num_write_blocks = (last_block - first_block + 1) as usize;
        if num_write_blocks > self.plan.hot_slots_per_layer as usize {
            return Err(Error::from_reason(format!(
                "NemoChonkSsdKvPool::prepare_write_tokens: write span {num_write_blocks} blocks exceeds hot_slots_per_layer {}",
                self.plan.hot_slots_per_layer
            )));
        }

        self.step_counter = self.step_counter.saturating_add(1);
        let step = self.step_counter;
        let rec_bytes = self.plan.kv_format.record_bytes();

        // Phase 1: Identify missing blocks per layer, and read back any partial
        // cold block (`on_ssd[b] == true`) BEFORE evicting any slots.
        let mut missing_per_layer: Vec<(usize, Vec<u32>)> = Vec::with_capacity(target_layers.len());
        let mut cold_inflight: HashMap<(usize, u32), Vec<u8>> = HashMap::new();
        let mut cold_disk_reqs: Vec<(usize, u32)> = Vec::new();

        for &layer in target_layers {
            let mut missing = Vec::new();
            for b in first_block..=last_block {
                let state = &mut self.layers[layer];
                let slot_i = state.bt_host[b as usize];
                if slot_i >= 0 {
                    let s = slot_i as usize;
                    state.slot_dirty[s] = true;
                    state.slot_last_use[s] = step;
                } else {
                    missing.push(b);
                    if state.on_ssd[b as usize] {
                        let mut buf = vec![0u8; rec_bytes];
                        if self.writer.lookup_in_flight(layer, b, &mut buf)? {
                            self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                            cold_inflight.insert((layer, b), buf);
                        } else {
                            cold_disk_reqs.push((layer, b));
                        }
                    }
                }
            }
            if !missing.is_empty() {
                missing_per_layer.push((layer, missing));
            }
        }

        // Read any cold blocks from SSD before modifying slot assignments.
        if !cold_disk_reqs.is_empty() {
            cold_disk_reqs.sort_unstable();
            cold_disk_reqs.dedup();
            let runs = coalesce_read_runs(&cold_disk_reqs);
            let run_count = runs.len() as u64;
            let results = self.reader.read_blocks_exact(&self.swap, runs)?;
            self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(run_count);
            for res in results {
                for i in 0..(res.count as usize) {
                    let b = res.start_block + i as u32;
                    let off = i * rec_bytes;
                    cold_inflight.insert((res.layer, b), res.data[off..off + rec_bytes].to_vec());
                }
            }
        }

        // Phase 2: Plan slot allocations & evictions across all layers needing slots.
        if !missing_per_layer.is_empty() {
            struct PendingAssign {
                layer: usize,
                new_block: u32,
                slot: u32,
                evicted_block: Option<(u32, bool)>,
            }
            let mut assigns: Vec<PendingAssign> = Vec::new();
            let mut dirty_victims: Vec<(usize, u32, u32)> = Vec::new(); // (layer, slot, old_block)

            for (layer, missing) in &missing_per_layer {
                let l = *layer;
                let state = &self.layers[l];
                let mut pinned: HashSet<u32> = HashSet::with_capacity(num_write_blocks + 16);
                for b in first_block..=last_block {
                    pinned.insert(b);
                }
                if let Some(ext_pinned) = pinned_blocks_per_layer {
                    for &b in &ext_pinned[l] {
                        pinned.insert(b);
                    }
                }

                let mut free_cursor = state.free_slots.len();
                let mut chosen_evict_slots: Vec<u32> = Vec::new();
                for &new_b in missing {
                    if free_cursor > 0 {
                        free_cursor -= 1;
                        let slot = state.free_slots[free_cursor];
                        assigns.push(PendingAssign {
                            layer: l,
                            new_block: new_b,
                            slot,
                            evicted_block: None,
                        });
                    } else {
                        let Some((slot, old_b, dirty)) =
                            state.pick_lru_victim(&pinned, &chosen_evict_slots)
                        else {
                            return Err(Error::from_reason(format!(
                                "NemoChonkSsdKvPool::prepare_write_tokens: no unpinned victim slot available on layer {l} (hot_slots={}, pinned={})",
                                self.plan.hot_slots_per_layer,
                                pinned.len()
                            )));
                        };
                        chosen_evict_slots.push(slot);
                        if dirty {
                            dirty_victims.push((l, slot, old_b));
                        }
                        assigns.push(PendingAssign {
                            layer: l,
                            new_block: new_b,
                            slot,
                            evicted_block: Some((old_b, dirty)),
                        });
                    }
                }
            }

            // Phase 3: Flush all dirty victims D2H -> WriteBehind in <= 4 MiB sub-batches.
            let synced_by_d2h = self.flush_dirty_victims_batched(&dirty_victims, false)?;

            // Phase 4: Commit host metadata updates and collect H2D KV + bt/res_bits patches.
            let mut kv_ops: Vec<(usize, u32, *const u8)> = Vec::new();
            let mut bt_patches: Vec<(usize, u32, i32)> = Vec::new();
            let mut dirty_res_words: Vec<(usize, u32)> = Vec::new();

            for assign in &assigns {
                let state = &mut self.layers[assign.layer];
                if let Some((old_b, _dirty)) = assign.evicted_block {
                    state.bt_host[old_b as usize] = -1;
                    state.clear_res_bit(old_b);
                    state.on_ssd[old_b as usize] = true;
                    state.cold_count += 1;
                    self.stats.evictions = self.stats.evictions.saturating_add(1);
                    bt_patches.push((assign.layer, old_b, -1));
                    dirty_res_words.push((assign.layer, old_b >> 5));
                } else {
                    let popped = state.free_slots.pop();
                    debug_assert_eq!(popped, Some(assign.slot));
                }

                let was_cold = state.on_ssd[assign.new_block as usize];
                if was_cold {
                    state.cold_count = state.cold_count.saturating_sub(1);
                }
                state.bt_host[assign.new_block as usize] = assign.slot as i32;
                state.set_res_bit(assign.new_block);
                state.slot_to_block[assign.slot as usize] = Some(assign.new_block);
                state.slot_dirty[assign.slot as usize] = true;
                state.slot_last_use[assign.slot as usize] = step;
                bt_patches.push((assign.layer, assign.new_block, assign.slot as i32));
                dirty_res_words.push((assign.layer, assign.new_block >> 5));

                if let Some(buf) = cold_inflight.get(&(assign.layer, assign.new_block)) {
                    kv_ops.push((assign.layer, assign.slot, buf.as_ptr()));
                }
            }

            let res_patches = self.build_device_res_patches(&dirty_res_words);

            // Single coalesced H2D upload for any faulted partial blocks + bt/res_bits deltas.
            // SAFETY: `cold_inflight` stays alive through this synchronized call;
            // `sync_compute` is `true` unless `flush_dirty_victims_batched` already synced.
            if let Err(err) = unsafe {
                self.planes.apply_h2d_kv_and_meta_batch(
                    &kv_ops,
                    &bt_patches,
                    &res_patches,
                    !synced_by_d2h,
                )
            } {
                self.planes_corrupted = true;
                return Err(Error::from_reason(err));
            }
            if !synced_by_d2h {
                self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
            }
        }

        // Phase 5: Build per-layer `kv_slot_mapping` (`slot * 8 + tok_offset`).
        let mut out_maps = Vec::with_capacity(target_layers.len());
        for &layer in target_layers {
            let state = &self.layers[layer];
            let mut map = Vec::with_capacity(num_tokens);
            for i in 0..num_tokens {
                let pos = start_pos + i;
                let b = pos / NEMOCHONK_SSD_KV_PAGE_TOKENS;
                let off = pos % NEMOCHONK_SSD_KV_PAGE_TOKENS;
                let slot = state.bt_host[b];
                if slot < 0 {
                    return Err(Error::from_reason(format!(
                        "NemoChonkSsdKvPool::prepare_write_tokens: internal invariant violation (layer={layer}, block={b} not resident)"
                    )));
                }
                map.push(slot * (NEMOCHONK_SSD_KV_PAGE_TOKENS as i32) + (off as i32));
            }
            out_maps.push(map);
        }
        Ok(out_maps)
    }

    /// Exact-mode fault-in shared across one or more DSA layers.
    fn ensure_layers_tokens_resident_exact(
        &mut self,
        target_layers: &[usize],
        token_ids: &[i32],
        pinned_blocks: &[u32],
    ) -> Result<()> {
        if target_layers.is_empty() || token_ids.is_empty() {
            return Ok(());
        }
        let max_blocks = self.plan.max_logical_blocks();
        let mut req_blocks: Vec<u32> = Vec::new();
        for &tok in token_ids {
            if tok < 0 {
                continue;
            }
            let b = (tok as u32) / (NEMOCHONK_SSD_KV_PAGE_TOKENS as u32);
            if b < max_blocks {
                req_blocks.push(b);
            }
        }
        req_blocks.sort_unstable();
        req_blocks.dedup();
        if req_blocks.is_empty() {
            return Ok(());
        }

        self.step_counter = self.step_counter.saturating_add(1);
        let step = self.step_counter;
        let rec_bytes = self.plan.kv_format.record_bytes();

        let mut records_by_layer: Vec<Vec<(u32, Vec<u8>)>> = vec![Vec::new(); self.layers.len()];
        let mut disk_reqs: Vec<(usize, u32)> = Vec::new();

        for &layer in target_layers {
            for &b in &req_blocks {
                let slot_i = self.layers[layer].bt_host[b as usize];
                if slot_i >= 0 {
                    self.layers[layer].slot_last_use[slot_i as usize] = step;
                    self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
                } else if self.layers[layer].on_ssd[b as usize] {
                    let mut buf = vec![0u8; rec_bytes];
                    if self.writer.lookup_in_flight(layer, b, &mut buf)? {
                        self.stats.inflight_hits = self.stats.inflight_hits.saturating_add(1);
                        records_by_layer[layer].push((b, buf));
                    } else {
                        disk_reqs.push((layer, b));
                    }
                }
            }
        }

        if !disk_reqs.is_empty() {
            disk_reqs.sort_unstable();
            disk_reqs.dedup();
            let runs = coalesce_read_runs(&disk_reqs);
            let run_count = runs.len() as u64;
            let results = self.reader.read_blocks_exact(&self.swap, runs)?;
            self.stats.ssd_reads = self.stats.ssd_reads.saturating_add(run_count);
            for res in results {
                for i in 0..(res.count as usize) {
                    let b = res.start_block + i as u32;
                    let off = i * rec_bytes;
                    records_by_layer[res.layer].push((b, res.data[off..off + rec_bytes].to_vec()));
                }
            }
        }

        if records_by_layer.iter().all(Vec::is_empty) {
            return Ok(());
        }

        let mut pinned_per_layer: Vec<HashSet<u32>> = vec![HashSet::new(); self.layers.len()];
        for &layer in target_layers {
            if records_by_layer[layer].is_empty() {
                continue;
            }
            for &b in &req_blocks {
                pinned_per_layer[layer].insert(b);
            }
            for &b in pinned_blocks {
                pinned_per_layer[layer].insert(b);
            }
        }

        self.install_cold_records_batched(records_by_layer, &pinned_per_layer, false)
    }

    /// Install host-buffered cold KV records into hot VRAM slots across all
    /// layers, evicting LRU victims (flushing dirty victims D2H -> `WriteBehind`),
    /// and pushing KV + `bt` + `res_bits` delta patches in ONE coalesced H2D call.
    fn install_cold_records_batched(
        &mut self,
        mut records_by_layer: Vec<Vec<(u32, Vec<u8>)>>,
        pinned_per_layer: &[HashSet<u32>],
        already_synced_compute: bool,
    ) -> Result<()> {
        if records_by_layer.iter().all(Vec::is_empty) {
            return Ok(());
        }

        // Sort incoming cold records per layer by logical `block_id` so anchor
        // and `DsaMode::Shared` consumers install in identical deterministic
        // order and keep identical LRU timestamps/eviction decisions.
        for recs in &mut records_by_layer {
            recs.sort_unstable_by_key(|&(block, _)| block);
        }

        self.step_counter = self.step_counter.saturating_add(1);
        let step = self.step_counter;

        struct ColdInstall {
            layer: usize,
            rec_idx: usize,
            block: u32,
            slot: u32,
            evicted_block: Option<u32>,
        }

        let mut installs: Vec<ColdInstall> = Vec::new();
        let mut dirty_victims: Vec<(usize, u32, u32)> = Vec::new();

        for (layer, recs) in records_by_layer.iter().enumerate() {
            if recs.is_empty() {
                continue;
            }
            let state = &self.layers[layer];
            let pinned = &pinned_per_layer[layer];
            let mut free_cursor = state.free_slots.len();
            let mut chosen_evict_slots: Vec<u32> = Vec::new();
            let mut seen_blocks: HashSet<u32> = HashSet::with_capacity(recs.len());

            for (rec_idx, &(block, _)) in recs.iter().enumerate() {
                if state.bt_host[block as usize] >= 0 || !seen_blocks.insert(block) {
                    continue;
                }
                if free_cursor > 0 {
                    free_cursor -= 1;
                    let slot = state.free_slots[free_cursor];
                    installs.push(ColdInstall {
                        layer,
                        rec_idx,
                        block,
                        slot,
                        evicted_block: None,
                    });
                } else {
                    let Some((slot, old_b, dirty)) =
                        state.pick_lru_victim(pinned, &chosen_evict_slots)
                    else {
                        return Err(Error::from_reason(format!(
                            "NemoChonkSsdKvPool: no unpinned victim slot available on layer {layer} (hot_slots={}, pinned={})",
                            self.plan.hot_slots_per_layer,
                            pinned.len()
                        )));
                    };
                    chosen_evict_slots.push(slot);
                    if dirty {
                        dirty_victims.push((layer, slot, old_b));
                    }
                    installs.push(ColdInstall {
                        layer,
                        rec_idx,
                        block,
                        slot,
                        evicted_block: Some(old_b),
                    });
                }
            }
        }

        if installs.is_empty() {
            return Ok(());
        }

        let synced_by_d2h =
            self.flush_dirty_victims_batched(&dirty_victims, already_synced_compute)?;
        let need_h2d_sync = !already_synced_compute && !synced_by_d2h;

        let mut kv_ops: Vec<(usize, u32, *const u8)> = Vec::with_capacity(installs.len());
        let mut bt_patches: Vec<(usize, u32, i32)> = Vec::with_capacity(installs.len() * 2);
        let mut dirty_res_words: Vec<(usize, u32)> = Vec::with_capacity(installs.len() * 2);

        for inst in &installs {
            let state = &mut self.layers[inst.layer];
            if let Some(old_b) = inst.evicted_block {
                state.bt_host[old_b as usize] = -1;
                state.clear_res_bit(old_b);
                state.on_ssd[old_b as usize] = true;
                state.cold_count += 1;
                self.stats.evictions = self.stats.evictions.saturating_add(1);
                bt_patches.push((inst.layer, old_b, -1));
                dirty_res_words.push((inst.layer, old_b >> 5));
            } else {
                let popped = state.free_slots.pop();
                debug_assert_eq!(popped, Some(inst.slot));
            }

            state.bt_host[inst.block as usize] = inst.slot as i32;
            state.set_res_bit(inst.block);
            state.slot_to_block[inst.slot as usize] = Some(inst.block);
            state.slot_dirty[inst.slot as usize] = false;
            state.slot_last_use[inst.slot as usize] = step;
            state.cold_count = state.cold_count.saturating_sub(1);

            bt_patches.push((inst.layer, inst.block, inst.slot as i32));
            dirty_res_words.push((inst.layer, inst.block >> 5));
            kv_ops.push((
                inst.layer,
                inst.slot,
                records_by_layer[inst.layer][inst.rec_idx].1.as_ptr(),
            ));
        }

        let res_patches = self.build_device_res_patches(&dirty_res_words);

        // SAFETY: `records_by_layer` stays alive across this synchronized H2D batch.
        if let Err(err) = unsafe {
            self.planes.apply_h2d_kv_and_meta_batch(
                &kv_ops,
                &bt_patches,
                &res_patches,
                need_h2d_sync,
            )
        } {
            self.planes_corrupted = true;
            return Err(Error::from_reason(err));
        }
        if need_h2d_sync {
            self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
        }
        Ok(())
    }

    /// D2H-read all `dirty_victims` (`(layer, slot, logical_block)`) in
    /// staging-budgeted (`<= 4 MiB`) sub-batches and submit them to
    /// [`WriteBehind`]. Returns `true` if at least one `sync_compute = true`
    /// D2H transfer ran (so subsequent H2D writes need not re-sync compute).
    fn flush_dirty_victims_batched(
        &mut self,
        dirty_victims: &[(usize, u32, u32)],
        already_synced_compute: bool,
    ) -> Result<bool> {
        if dirty_victims.is_empty() {
            return Ok(false);
        }

        // Sort ascending by `(layer, logical_block)` so WriteBehind coalesces
        // contiguous blocks into large sequential writes.
        let mut sorted: Vec<(usize, u32, u32)> = dirty_victims.to_vec();
        sorted.sort_unstable_by_key(|&(l, _s, b)| (l, b));

        let rec_bytes = self.plan.kv_format.record_bytes();
        let max_batch = max_write_batch_blocks(self.plan.kv_format);
        let mut synced_compute = already_synced_compute;

        for chunk in sorted.chunks(max_batch) {
            let chunk_bytes = chunk.len().checked_mul(rec_bytes).ok_or_else(|| {
                Error::from_reason("NemoChonkSsdKvPool: dirty victim batch byte size overflow")
            })?;
            let lease = self.writer.reserve_staging(chunk_bytes as u64)?;
            let mut data = vec![0u8; chunk_bytes];

            let mut d2h_ops: Vec<(usize, u32, *mut u8)> = Vec::with_capacity(chunk.len());
            let mut blocks: Vec<(usize, u32)> = Vec::with_capacity(chunk.len());
            let mut runs: Vec<WriteRun> = Vec::new();

            let base_ptr = data.as_mut_ptr();
            for (i, &(layer, slot, block)) in chunk.iter().enumerate() {
                let off = i * rec_bytes;
                // SAFETY: `off + rec_bytes <= data.len()` and disjoint per `i`.
                let dst_ptr = unsafe { base_ptr.add(off) };
                d2h_ops.push((layer, slot, dst_ptr));
                blocks.push((layer, block));

                if let Some(last) = runs.last_mut()
                    && last.layer == layer
                    && last.start_block.checked_add(last.count) == Some(block)
                    && (last.count as usize) < MAX_COALESCE_BLOCKS
                {
                    last.count += 1;
                } else {
                    runs.push(WriteRun {
                        layer,
                        start_block: block,
                        count: 1,
                        data_offset: off,
                    });
                }
            }

            let do_sync = !synced_compute;
            // SAFETY: `data` owns disjoint writable slices sized to `rec_bytes` each.
            unsafe { self.planes.read_kv_slots_batch(&d2h_ops, do_sync) }
                .map_err(Error::from_reason)?;
            if do_sync {
                synced_compute = true;
                self.stats.gpu_syncs = self.stats.gpu_syncs.saturating_add(1);
            }

            self.writer
                .submit_with_lease(lease, StagedWriteBatch { data, runs, blocks })?;

            // Immediately mark flushed slots clean & backed on SSD (in-flight).
            for &(layer, slot, block) in chunk {
                self.layers[layer].slot_dirty[slot as usize] = false;
                self.layers[layer].on_ssd[block as usize] = true;
            }
            self.stats.ssd_writes = self.stats.ssd_writes.saturating_add(1);
        }

        Ok(synced_compute && !already_synced_compute)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::nemochonk::config::{DsaConfig, GdpConfig, GdpDecayConfig, ResidualConfig};

    fn make_test_nemochonk_config(pattern: &str, sharing: &str, topk: usize) -> NemoChonkConfig {
        let mut cfg = NemoChonkConfig {
            dim: 4096,
            n_layers: pattern.len(),
            head_dim: 256,
            hidden_dim: 8192,
            n_heads: 32,
            n_kv_heads: 1,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            vocab_size: 131_072,
            tied_embeddings: false,
            max_position_embeddings: 262_144,
            nope: Some("nope".to_string()),
            hybrid_layer_pattern: pattern.to_string(),
            layer_naming_convention: "megatron".to_string(),
            ffn_type: "squared_relu".to_string(),
            squared_relu_tanh_clamp_scale: 16.0,
            unemb_logits_in_fp32: true,
            residual_in_fp32: false,
            dsa: Some(DsaConfig {
                topk,
                n_heads: 4,
                head_dim: 128,
                rope_head_dim: 0,
                match_nope: true,
                ssmax_scaling: false,
                norm_eps: 1e-6,
                sharing: Some(sharing.to_string()),
                fp8_indexer: true,
                fp8_kv_cache: true,
            }),
            moe: None,
            gdp: GdpConfig {
                n_qk_heads: 32,
                n_v_heads: 32,
                qk_head_dim: 128,
                v_head_dim: 64,
                conv_kernel_size: 4,
                output_gate: "mamba2".to_string(),
                decay: GdpDecayConfig::default(),
                num_householder: 3,
            },
            residual: ResidualConfig::default(),
            vision_encoder: None,
            mtp: None,
            quantization: None,
            converted: None,
            blocks: Vec::new(),
        };
        cfg.finalize_and_validate().expect("valid test config");
        cfg
    }

    #[test]
    fn nemochonk_ssd_kv_plan_resolve_stays_none_by_default_and_activates_under_cap() {
        // 4 DSA layers: L0 Full, L1 Shared->0, L2 Full, L3 Shared->2.
        let cfg = make_test_nemochonk_config("*M*M*M*", "F,D,S,D,F,D,S", 2048);
        assert_eq!(cfg.num_dsa_layers(), 4);

        let budget_4gb = 4u64 << 30;
        let trained = 262_144u32;

        // 1. Default: physical >= virtual => None (zero default overhead).
        assert!(
            NemoChonkSsdKvPlan::resolve_with_overrides(
                &cfg,
                NemoChonkSsdKvFormat::Fp8,
                NemoChonkSsdIndexFormat::Fp8,
                trained,
                trained,
                budget_4gb,
                None,
                false,
                true,
                false,
                false,
                None,
            )
            .is_none()
        );

        // 2. Unsupported backend / force_serial / disabled => None.
        for (supported, force_serial, disabled) in [
            (false, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            assert!(
                NemoChonkSsdKvPlan::resolve_with_overrides(
                    &cfg,
                    NemoChonkSsdKvFormat::Fp8,
                    NemoChonkSsdIndexFormat::Fp8,
                    32_768,
                    trained,
                    budget_4gb,
                    None,
                    force_serial,
                    supported,
                    disabled,
                    true,
                    None,
                )
                .is_none()
            );
        }

        // 3. Activates when physical < virtual with exact Full-only index_bytes & anchors.
        let plan = NemoChonkSsdKvPlan::resolve_with_overrides(
            &cfg,
            NemoChonkSsdKvFormat::Fp8,
            NemoChonkSsdIndexFormat::Fp8,
            32_768,
            trained,
            512u64 << 20,
            None,
            false,
            true,
            false,
            false,
            None,
        )
        .expect("should activate when physical < virtual");

        assert_eq!(plan.num_dsa_layers, 4);
        assert_eq!(plan.has_indexer, vec![true, false, true, false]);
        assert_eq!(plan.anchor_of_layer, vec![0, 0, 2, 2]);
        assert_eq!(
            plan.consumers_of_anchor,
            vec![vec![0, 1], vec![], vec![2, 3], vec![]]
        );
        // Only 2 Full layers allocate linear indexer bytes: 2 * 262_144 * 129 B.
        assert_eq!(plan.index_bytes, 2 * u64::from(trained) * 129);
        assert!(plan.hot_slots_per_layer >= 2048 + 64);
        assert!(plan.budget_bytes <= (512u64 << 20));

        // 4. MAX_HOT_MB cap clamps hot slots down (never below min_hot_slots = topk + 64).
        let capped = NemoChonkSsdKvPlan::resolve_with_overrides(
            &cfg,
            NemoChonkSsdKvFormat::Fp8,
            NemoChonkSsdIndexFormat::Fp8,
            trained,
            trained,
            budget_4gb,
            None,
            false,
            true,
            false,
            true,     // FORCE=1 activates even when physical >= virtual!
            Some(64), // 64 MiB cap
        )
        .expect("FORCE + MAX_HOT_MB should activate");
        let expected_64mb_slots = ((64u64 << 20) / (4 * 4128)) as u32;
        assert_eq!(capped.hot_slots_per_layer, expected_64mb_slots);
        assert!(capped.physical_window_tokens < capped.virtual_window_tokens);

        // Tiny MAX_HOT_MB clamps up to min_hot_slots floor (2048 + 64 = 2112).
        let floor_clamped = NemoChonkSsdKvPlan::resolve_with_overrides(
            &cfg,
            NemoChonkSsdKvFormat::Fp8,
            NemoChonkSsdIndexFormat::Fp8,
            trained,
            trained,
            budget_4gb,
            None,
            false,
            true,
            false,
            true,
            Some(1), // 1 MiB < floor -> clamped to min_hot_slots
        )
        .expect("tiny MAX_HOT_MB clamps to min_hot_slots when budget allows");
        assert_eq!(floor_clamped.hot_slots_per_layer, 2048 + 64);

        // 5. Budget too small to fit indexers + staging + min_hot_slots => None.
        assert!(
            NemoChonkSsdKvPlan::resolve_with_overrides(
                &cfg,
                NemoChonkSsdKvFormat::Fp8,
                NemoChonkSsdIndexFormat::Fp8,
                32_768,
                trained,
                64u64 << 20, // < 67.6 MiB index + 16 MiB staging + 34.8 MiB min hot
                None,
                false,
                true,
                false,
                false,
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn residency_bonus_quantizes_to_quarter_steps() {
        assert_eq!(
            ResidencyBonusConfig::parse(None),
            ResidencyBonusConfig::Adaptive { base_scale: 0.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("auto")),
            ResidencyBonusConfig::Adaptive { base_scale: 0.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("0")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("0.0")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("off")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("false")),
            ResidencyBonusConfig::Disabled
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("1.0")),
            ResidencyBonusConfig::Adaptive { base_scale: 1.0 }
        );
        assert_eq!(
            ResidencyBonusConfig::parse(Some("0.75")),
            ResidencyBonusConfig::Adaptive { base_scale: 0.75 }
        );

        assert_eq!(quantize_residency_bonus(-1.0), 0.0);
        assert_eq!(quantize_residency_bonus(0.0), 0.0);
        assert_eq!(quantize_residency_bonus(f32::NAN), 0.0);
        assert_eq!(quantize_residency_bonus(f32::INFINITY), 0.0);
        assert_eq!(quantize_residency_bonus(0.10), 0.0);
        assert_eq!(quantize_residency_bonus(0.13), 0.25);
        assert_eq!(quantize_residency_bonus(0.37), 0.25);
        assert_eq!(quantize_residency_bonus(0.38), 0.50);
        assert_eq!(quantize_residency_bonus(0.63), 0.75);
        assert_eq!(quantize_residency_bonus(0.88), 1.00);
        assert_eq!(quantize_residency_bonus(1.12), 1.00);
        assert_eq!(quantize_residency_bonus(9.99), 4.00);
    }

    #[test]
    fn pick_lru_victim_tie_breaks_by_logical_block_id_regardless_of_slot() {
        let mut s_a = LayerState::new(4, 16, 1);
        let mut s_b = LayerState::new(4, 16, 1);

        // Same logical blocks {10, 3, 7, 5} placed in reversed physical slots
        // with identical `(last_use = 42, dirty = false)`.
        for (slot, &blk) in [10u32, 3, 7, 5].iter().enumerate() {
            s_a.slot_to_block[slot] = Some(blk);
            s_a.slot_last_use[slot] = 42;
            s_a.slot_dirty[slot] = false;
        }
        for (slot, &blk) in [5u32, 7, 3, 10].iter().enumerate() {
            s_b.slot_to_block[slot] = Some(blk);
            s_b.slot_last_use[slot] = 42;
            s_b.slot_dirty[slot] = false;
        }

        let pinned = HashSet::new();
        let (_, blk_a, _) = s_a.pick_lru_victim(&pinned, &[]).expect("victim a");
        let (_, blk_b, _) = s_b.pick_lru_victim(&pinned, &[]).expect("victim b");
        assert_eq!(blk_a, 3, "must pick lowest logical block_id on tie");
        assert_eq!(
            blk_b, 3,
            "must pick identical logical block_id despite slot permutation"
        );

        // Clean slot still beats dirty slot at equal timestamp even with higher block_id.
        s_a.slot_dirty[1] = true; // block 3 is now dirty
        let (_, blk_clean, dirty) = s_a.pick_lru_victim(&pinned, &[]).expect("clean victim");
        assert_eq!(blk_clean, 5);
        assert!(!dirty);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_nemochonk_ssd_kv_pool_evict_read_and_readwave_all_formats() {
        if !NemoChonkSsdKvPlanes::is_supported() {
            eprintln!(
                "skipping cuda_nemochonk_ssd_kv_pool_evict_read_and_readwave_all_formats: CUDA unavailable"
            );
            return;
        }

        for (kv_format, index_format) in [
            (NemoChonkSsdKvFormat::Fp8, NemoChonkSsdIndexFormat::Fp8),
            (NemoChonkSsdKvFormat::Int8, NemoChonkSsdIndexFormat::Fp8),
            (NemoChonkSsdKvFormat::Bf16, NemoChonkSsdIndexFormat::Bf16),
        ] {
            let plan = NemoChonkSsdKvPlan {
                kv_format,
                index_format,
                virtual_window_tokens: 128, // 16 x 8-token logical blocks
                physical_window_tokens: 32,
                num_dsa_layers: 4,
                has_indexer: vec![true, false, true, false],
                anchor_of_layer: vec![0, 0, 2, 2],
                consumers_of_anchor: vec![vec![0, 1], vec![], vec![2, 3], vec![]],
                hot_slots_per_layer: 4,
                index_bytes: 2 * 128 * (index_format.bytes_per_token() as u64),
                budget_bytes: 0,
            };
            let mut pool = NemoChonkSsdKvPool::new(plan).expect("pool new");
            pool.check_health().expect("healthy");
            assert!(!pool.has_cold_any());
            let idx0 = pool
                .index_handles(0)
                .unwrap()
                .expect("Full layer 0 indexer");
            unsafe { idx0.delete_all() };
            assert!(pool.index_handles(1).unwrap().is_none());
            let idx2 = pool
                .index_handles(2)
                .unwrap()
                .expect("Full layer 2 indexer");
            unsafe { idx2.delete_all() };
            assert!(pool.index_handles(3).unwrap().is_none());

            let rec_bytes = kv_format.record_bytes();
            let make_rec = |layer: usize, block: u32| -> Vec<u8> {
                (0..rec_bytes)
                    .map(|i| ((layer * 41 + (block as usize) * 89 + i * 17 + 3) % 251) as u8)
                    .collect()
            };

            // Write 12 logical blocks (96 tokens) into 4 hot slots/layer -> 8 evictions/layer.
            for b in 0..12u32 {
                let start_pos = (b as usize) * NEMOCHONK_SSD_KV_PAGE_TOKENS;
                let (kv_maps, idx_map) = pool
                    .prepare_write_tokens(start_pos, NEMOCHONK_SSD_KV_PAGE_TOKENS, None)
                    .expect("prepare_write_tokens");
                assert_eq!(kv_maps.len(), 4);
                assert_eq!(idx_map.len(), NEMOCHONK_SSD_KV_PAGE_TOKENS);
                for (l, map) in kv_maps.iter().enumerate() {
                    let slot = (map[0] / (NEMOCHONK_SSD_KV_PAGE_TOKENS as i32)) as u32;
                    let rec = make_rec(l, b);
                    unsafe { pool.planes.write_kv_slot_slice(l, slot, &rec).unwrap() };
                }
                pool.record_tokens(&[b; NEMOCHONK_SSD_KV_PAGE_TOKENS])
                    .unwrap();
            }

            assert!(pool.has_cold_any());
            assert!(pool.stats().evictions >= 32);
            assert!(pool.stats().ssd_writes > 0);
            assert_eq!(pool.request_tokens().len(), 96);

            // Exact fault-in of evicted blocks 0 and 1 across anchor 0 + shared consumer 1.
            let tok_ids_exact = [0i32, 1, 8, 9, -1];
            pool.ensure_anchor_group_tokens_resident_exact(0, &tok_ids_exact, &[11])
                .expect("exact anchor group fault-in");
            for l in [0usize, 1usize] {
                for b in [0u32, 1u32] {
                    let slot = pool.layers[l].bt_host[b as usize];
                    assert!(slot >= 0, "block {b} must be hot on layer {l}");
                    let mut got = vec![0u8; rec_bytes];
                    unsafe {
                        pool.planes
                            .read_kv_slot_slice(l, slot as u32, &mut got)
                            .unwrap();
                    }
                    assert_eq!(
                        got,
                        make_rec(l, b),
                        "bit-exact KV mismatch after exact cold fault (fmt={kv_format:?}, l={l}, b={b})"
                    );
                }
            }

            // ReadWave async prefetch of evicted blocks 2 & 3 on anchor 0 (propagating to L1)
            // and blocks 4 & 5 on anchor 2 (propagating to L3).
            let sel0 = MxArray::from_int32(&[16, 24, -1, -1], &[1, 4]).unwrap();
            let sel2 = MxArray::from_int32(&[32, 40, -1, -1], &[1, 4]).unwrap();
            pool.submit_read_wave_from_sel_next(&[(0, &sel0), (2, &sel2)], &[11])
                .expect("submit_read_wave");
            assert_eq!(pool.stats().read_waves, 1);
            let bonus0 = pool.effective_residency_bonus(0);
            assert_eq!(
                (bonus0 * 4.0).round() * 0.25,
                bonus0,
                "effective_residency_bonus must be 0.25-quantized"
            );

            pool.complete_pending_wave_and_patch(false)
                .expect("complete_pending_wave_and_patch");

            for (l, blocks) in [(0usize, [2u32, 3]), (1, [2, 3]), (2, [4, 5]), (3, [4, 5])] {
                for b in blocks {
                    let slot = pool.layers[l].bt_host[b as usize];
                    assert!(slot >= 0, "ReadWave block {b} must be hot on layer {l}");
                    let mut got = vec![0u8; rec_bytes];
                    unsafe {
                        pool.planes
                            .read_kv_slot_slice(l, slot as u32, &mut got)
                            .unwrap();
                    }
                    assert_eq!(
                        got,
                        make_rec(l, b),
                        "bit-exact KV mismatch after ReadWave (fmt={kv_format:?}, l={l}, b={b})"
                    );
                }
            }

            // Cancelled reset must preserve intact state.
            assert!(
                pool.reset_cancellable(|| Err(Error::from_reason("cancelled")))
                    .is_err()
            );
            assert_eq!(pool.request_tokens().len(), 96);
            assert!(pool.has_cold_any());

            // Full reset clears device planes, host metadata, and request_tokens.
            pool.reset_cancellable(|| Ok(())).expect("reset ok");
            assert!(!pool.has_cold_any());
            assert!(pool.request_tokens().is_empty());
            for l in 0..4 {
                let mut bt = vec![0i32; 16];
                let mut res = vec![0xFFFF_FFFFu32; 1];
                unsafe {
                    pool.planes
                        .read_full_meta_layer(l, &mut bt, &mut res)
                        .unwrap();
                }
                assert!(bt.iter().all(|&v| v == -1));
                assert!(res.iter().all(|&w| w == 0));
            }

            // Fail-closed zero_all failure latches planes_corrupted = true.
            TEST_INJECT_ZERO_ALL_FAILURE.store(true, Ordering::Release);
            assert!(pool.reset_cancellable(|| Ok(())).is_err());
            assert!(pool.planes_corrupted);
            assert!(pool.check_health().is_err());
            assert!(pool.kv_handles(0).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_nemochonk_swap_file_dacl_sparse_and_parallel_reads() {
        use mlx_paged_attn::win_security::{
            current_user_sid_string, file_allocated_bytes, inspect_object_security,
        };

        let swap = Arc::new(
            SwapFile::create(4, 2048, NemoChonkSsdKvFormat::Fp8).expect("SwapFile::create"),
        );
        let path = swap.path.clone();

        // 1. Verify private protected DACL owned by current user.
        let sec = inspect_object_security(&path).expect("inspect_object_security");
        let me = current_user_sid_string().expect("current_user_sid_string");
        assert!(sec.dacl_protected, "swap file DACL must be protected");
        assert!(
            sec.owner_sid.eq_ignore_ascii_case(&me)
                || sec.owner_sid.eq_ignore_ascii_case("S-1-5-32-544"),
            "unexpected swap file owner SID: {}",
            sec.owner_sid
        );
        for sid in &sec.ace_sids {
            assert!(
                sid.eq_ignore_ascii_case("S-1-5-18")
                    || sid.eq_ignore_ascii_case("S-1-5-32-544")
                    || sid.eq_ignore_ascii_case(&me),
                "unexpected ACE trustee SID on private swap file: {sid}"
            );
        }

        // 2. Write records at high sparse offsets and verify NTFS sparse hole savings.
        let rec_bytes = NemoChonkSsdKvFormat::Fp8.record_bytes();
        let coords = [(0usize, 1u32), (1, 512), (2, 1024), (3, 2047)];
        for &(layer, block) in &coords {
            let rec: Vec<u8> = (0..rec_bytes)
                .map(|i| ((layer * 31 + (block as usize) * 19 + i * 7) & 0xFF) as u8)
                .collect();
            let off = swap.kv_offset(layer, block);
            swap.write_all_at(off, &rec).expect("sparse write_all_at");
        }
        let max_off = swap.kv_offset(3, 2047) + rec_bytes as u64;
        let alloc_bytes = file_allocated_bytes(&path).expect("file_allocated_bytes");
        assert!(
            alloc_bytes < max_off / 4,
            "expected NTFS sparse allocation ({alloc_bytes} B) << logical extent ({max_off} B)"
        );

        // 3. Parallel ReadPool reads via independent ReOpenFile handles.
        let mut reader = ReadPool::new().expect("ReadPool::new");
        let runs: Vec<ReadRun> = coords
            .iter()
            .map(|&(layer, block)| ReadRun {
                layer,
                start_block: block,
                count: 1,
            })
            .collect();
        let results = reader
            .read_blocks_exact(&swap, runs)
            .expect("parallel read_blocks_exact");
        assert_eq!(results.len(), coords.len());
        for (res, &(layer, block)) in results.iter().zip(coords.iter()) {
            let expected: Vec<u8> = (0..rec_bytes)
                .map(|i| ((layer * 31 + (block as usize) * 19 + i * 7) & 0xFF) as u8)
                .collect();
            assert_eq!(res.layer, layer);
            assert_eq!(res.start_block, block);
            assert_eq!(res.data, expected);
        }

        // 4. Dropping reader + swap deletes file automatically via FILE_FLAG_DELETE_ON_CLOSE.
        drop(reader);
        drop(swap);
        assert!(
            !path.exists(),
            "swap file {} must be deleted on close",
            path.display()
        );
    }
}
