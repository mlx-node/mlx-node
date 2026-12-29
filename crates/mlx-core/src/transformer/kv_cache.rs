use std::sync::atomic::{AtomicBool, Ordering};

use crate::array::{DType, MxArray};
use napi::bindgen_prelude::*;

/// Element format of the full-attention K/V rows a paged pool stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvFormat {
    /// Rows stored as produced (BF16 for the Qwen3.5 family).
    #[default]
    Bf16,
    /// Per-(token, head) symmetric int8 rows with one fp32 scale each
    /// (Splash's target KV format); see `crate::array::kv_int8`.
    Int8,
    /// Native CUDA NVFP4 KV cache: packed 4-bit E2M1 nibbles (`D/2` bytes/row)
    /// with per-16 UE4M3 scales (`D/16` bytes/row) and FP8 E4M3 index plane.
    Nvfp4,
    /// Native CUDA per-128 power-of-two FP8 E4M3FN KV cache (`D` bytes data +
    /// `D/128` UE8M0 scale bytes per row).
    Fp8,
}

impl KvFormat {
    /// `"fp8"` / `"nvfp4"` / `"int8"` / `"bf16"` (case-insensitive); `None` is BF16.
    pub fn parse(value: Option<&str>) -> std::result::Result<Self, String> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("bf16") => Ok(Self::Bf16),
            Some("int8") => Ok(Self::Int8),
            Some("nvfp4") => Ok(Self::Nvfp4),
            Some("fp8") => Ok(Self::Fp8),
            Some(other) => Err(format!(
                "unknown kv_format {other:?}: expected \"fp8\", \"nvfp4\", \"int8\", or \"bf16\""
            )),
        }
    }

    /// The format a cache takes when none is requested: int8 (Splash
    /// `RuntimeResourcesConfig::kvFormat`) where the int8 kernels serve the
    /// model — a GPU device (Metal or CUDA), BF16 `compute` (the kernels take
    /// BF16 queries; Splash is BF16-only), a 256-wide head and whole GQA
    /// groups (a paged read maps query head h to KV head h / gqa at any gqa)
    /// — and BF16 everywhere else.
    pub fn default_for_geometry(
        head_dim: i64,
        q_heads: i64,
        kv_heads: i64,
        compute: DType,
    ) -> Self {
        let gpu = (unsafe { mlx_sys::mlx_metal_is_available() }
            || unsafe { mlx_sys::mlx_cuda_is_available() })
            && unsafe { mlx_sys::mlx_default_device() } == 1;
        let whole_groups = kv_heads > 0 && q_heads % kv_heads == 0;
        if gpu && compute == DType::BFloat16 && head_dim == 256 && whole_groups {
            Self::Int8
        } else {
            Self::Bf16
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Nvfp4 => "nvfp4",
            Self::Fp8 => "fp8",
        }
    }

    /// Bytes one (token, head) row of `head_dim` costs in one K or V tensor,
    /// including the quantized scale bytes.
    pub fn row_bytes(self, head_dim: i64, activation_bytes: u64) -> u64 {
        let d = head_dim.max(0) as u64;
        match self {
            Self::Bf16 => d * activation_bytes,
            Self::Int8 => d + 4,
            Self::Nvfp4 => d / 2 + d / 16,
            Self::Fp8 => d + d / 128,
        }
    }
}

/// Whether a load rounds activations to int8 where that is faster (Splash
/// `--activations`, `ops::Int8Activations`). That is paged attention
/// over INT8 pages on Apple10+ (M5): with `Auto`, a query row at KV index
/// `p` scores INT8 query codes against the INT8 keys iff `p` is at or past
/// `prefill_plan::int8_query_from` (7,168), in every pass alike (prefill,
/// verify, AR decode, batched and ragged lanes, portable chunks), so a row
/// scores the same whatever launch holds it. `Bf16` keeps every query
/// bf16. A load that names none takes its family's default
/// (`crate::models::qwen3_5::load_plan::default_activations`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activations {
    Auto,
    Bf16,
}

impl Activations {
    /// `"auto"` / `"bf16"` (case-insensitive); `None` or empty is `absent`.
    pub fn parse(value: Option<&str>, absent: Self) -> std::result::Result<Self, String> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") => Ok(absent),
            Some("auto") => Ok(Self::Auto),
            Some("bf16") => Ok(Self::Bf16),
            Some(other) => Err(format!(
                "unknown activations {other:?}: expected \"auto\" or \"bf16\""
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
        }
    }
}

mod kv_block {
    use crate::array::MxArray;

    /// One layer's block of new rows, for [`super::KVCache::store_block`].
    pub enum KvBlock {
        /// BF16 `[B, H, T, D]` rows (any strides).
        Bf16 { keys: MxArray, values: MxArray },
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use kv_block::KvBlock;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use kv_block::KvBlock;

/// One cache's share of a fused row store: the (cache, block) handle pairs
/// and the row the block lands on.
struct StorePlan {
    dst: Vec<*mut mlx_sys::mlx_array>,
    src: Vec<*mut mlx_sys::mlx_array>,
    offset: i32,
    seq_len: i32,
}

/// Result of fetching KV cache contents for attention.
pub(crate) enum KvFetch {
    /// Standard contiguous `[B, Hkv, K_len, D]` K/V tensors.
    Contiguous { keys: MxArray, values: MxArray },
    /// Zero-copy shared prefix `[1, Hkv, P, D]` + per-sequence suffix `[B, Hkv, S, D]`.
    Split {
        prefix_k: MxArray,
        prefix_v: MxArray,
        suffix_k: MxArray,
        suffix_v: MxArray,
    },
}

impl KvFetch {
    /// Total logical key/value sequence length (`K_len` or `P + S`).
    pub(crate) fn kv_len(&self) -> Result<i64> {
        match self {
            Self::Contiguous { keys, .. } => keys.shape_at(2),
            Self::Split {
                prefix_k, suffix_k, ..
            } => Ok(prefix_k.shape_at(2)? + suffix_k.shape_at(2)?),
        }
    }

    /// Materialize into contiguous `[B, Hkv, K_total, D]` tensors for fallback paths
    /// that do not natively accept split prefix + suffix KV buffers.
    pub(crate) fn into_contiguous(self, batch: i64) -> Result<(MxArray, MxArray)> {
        match self {
            Self::Contiguous { keys, values } => Ok((keys, values)),
            Self::Split {
                prefix_k,
                prefix_v,
                suffix_k,
                suffix_v,
            } => {
                let batch_i32 = i32::try_from(batch)
                    .ok()
                    .filter(|&b| b >= 1)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "KvFetch::into_contiguous: invalid batch {batch}"
                        ))
                    })?;
                let pk = if batch_i32 == 1 {
                    prefix_k
                } else {
                    MxArray::tile(&prefix_k, &[batch_i32, 1, 1, 1])?
                };
                let pv = if batch_i32 == 1 {
                    prefix_v
                } else {
                    MxArray::tile(&prefix_v, &[batch_i32, 1, 1, 1])?
                };
                Ok((
                    MxArray::concatenate(&pk, &suffix_k, 2)?,
                    MxArray::concatenate(&pv, &suffix_v, 2)?,
                ))
            }
        }
    }
}

/// Key-Value cache for efficient transformer inference.
///
/// Uses pre-allocated buffers with in-place assignment to avoid O(N²) concatenation overhead.
/// Defaults to 256-token allocation chunks. Short, bounded sequences can use a
/// smaller growth step without changing the logical cache or reset semantics.
///
/// Optionally holds an immutable batch-1 shared prefix (`prefix_keys`/`prefix_values`,
/// `[1, Hkv, prefix_len, D]`) created via [`Self::share_prefix`] so batched decoding
/// avoids tiling the prefix `B` times; new tokens append only to the compact suffix
/// buffers (`keys`/`values`, `[B, Hkv, cap_S, D]`).
pub struct KVCache {
    prefix_keys: Option<MxArray>,
    prefix_values: Option<MxArray>,
    prefix_len: i32,
    keys: Option<MxArray>,
    values: Option<MxArray>,
    offset: i32,
    step: i32,
    /// Rows the first allocation must hold (set by [`Self::reserve`] while
    /// the cache is still empty); 0 when nothing is reserved.
    pending_rows: i64,
    /// Set to `true` when [`Self::share_prefix`] hands out shallow views into
    /// `self.keys`/`self.values`. Any subsequent in-place mutation detaches
    /// via copy-on-write before writing so shared prefixes stay immutable.
    shared_prefix_out: AtomicBool,
}

impl Default for KVCache {
    fn default() -> Self {
        Self::new()
    }
}

impl KVCache {
    /// Creates a new empty KV cache.
    pub fn new() -> Self {
        Self {
            prefix_keys: None,
            prefix_values: None,
            prefix_len: 0,
            keys: None,
            values: None,
            offset: 0,
            step: 256, // Pre-allocate 256 tokens at a time (matching MLX-LM)
            pending_rows: 0,
            shared_prefix_out: AtomicBool::new(false),
        }
    }

    /// Detach owned `keys`/`values` buffers before any in-place mutation if
    /// [`Self::share_prefix`] has previously handed out shallow views into them.
    /// Evaluates the detached copies so CUDA in-place KV store primitives see
    /// populated strides and distinct backing buffers.
    fn detach_shared_buffers_if_needed(&mut self) -> Result<()> {
        if !self.shared_prefix_out.load(Ordering::Acquire) {
            return Ok(());
        }
        let new_k = self.keys.as_ref().map(MxArray::deep_copy).transpose()?;
        let new_v = self.values.as_ref().map(MxArray::deep_copy).transpose()?;
        match (&new_k, &new_v) {
            (Some(k), Some(v)) => MxArray::eval_arrays(&[k, v])?,
            (Some(k), None) => MxArray::eval_arrays(&[k])?,
            (None, Some(v)) => MxArray::eval_arrays(&[v])?,
            (None, None) => {}
        }
        self.keys = new_k;
        self.values = new_v;
        self.shared_prefix_out.store(false, Ordering::Release);
        Ok(())
    }

    /// Choose allocation granularity for a workload with a known sequence bound.
    /// This controls spare capacity, not how many tokens attention can observe.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn with_growth_step(rows: usize) -> Result<Self> {
        Self::with_growth_step_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn with_growth_step(rows: usize) -> Result<Self> {
        Self::with_growth_step_inner(rows)
    }

    fn with_growth_step_inner(rows: usize) -> Result<Self> {
        let step = i32::try_from(rows)
            .ok()
            .filter(|&rows| rows > 0)
            .ok_or_else(|| {
                Error::from_reason("KV cache growth step must be within 1..=i32::MAX")
            })?;
        Ok(Self {
            step,
            ..Self::new()
        })
    }

    /// Stage buffer growth for rows `[prev, prev + seq_len)` without mutating
    /// `self`. Returns `Ok(None)` when existing buffers already have enough
    /// capacity, or `Ok(Some((grown_keys, grown_values)))` with freshly
    /// allocated/concatenated buffers.
    #[allow(clippy::too_many_arguments)]
    fn stage_grown_rows(
        &self,
        batch_size: i64,
        n_kv_heads: i64,
        seq_len: i32,
        k_head_dim: i64,
        v_head_dim: i64,
        k_dtype: DType,
        v_dtype: DType,
    ) -> Result<Option<(MxArray, MxArray)>> {
        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;
        let needs_grow = match &self.keys {
            Some(cached_keys) => i64::from(next) > cached_keys.shape_at(2)?,
            None => true,
        };
        if !needs_grow {
            return Ok(None);
        }
        // Calculate how many steps we need to allocate
        let step = i64::from(self.step);
        let step_rows = (step + i64::from(seq_len) - 1) / step * step;
        let new_rows = if self.keys.is_some() {
            step_rows
        } else {
            step_rows.max(self.pending_rows)
        };
        let keep_rows = if prev % self.step != 0 {
            Some(i64::from(prev))
        } else {
            None
        };
        let retained = keep_rows.unwrap_or(self.suffix_capacity()?);
        if i64::from(self.prefix_len) + retained + new_rows > i64::from(i32::MAX) {
            return Err(Error::from_reason("KV cache allocation is too large"));
        }
        let k_shape = [batch_size, n_kv_heads, new_rows, k_head_dim];
        let v_shape = [batch_size, n_kv_heads, new_rows, v_head_dim];

        // Pre-allocate new buffer filled with zeros
        let new_k = MxArray::zeros(&k_shape, Some(k_dtype))?;
        let new_v = MxArray::zeros(&v_shape, Some(v_dtype))?;

        // Align to step boundary if needed; only concatenate when growing
        // the buffer (rare!)
        let (grown_k, grown_v) = self.build_appended_rows(keep_rows, new_k, new_v)?;
        Ok(Some((grown_k, grown_v)))
    }

    /// Grow the buffers so rows `[prev, prev + seq_len)` exist; `k_dtype` /
    /// `v_dtype` and the head dims describe the row buffers.
    #[allow(clippy::too_many_arguments)]
    fn ensure_rows(
        &mut self,
        batch_size: i64,
        n_kv_heads: i64,
        seq_len: i32,
        k_head_dim: i64,
        v_head_dim: i64,
        k_dtype: DType,
        v_dtype: DType,
    ) -> Result<()> {
        if let Some((new_k, new_v)) = self.stage_grown_rows(
            batch_size, n_kv_heads, seq_len, k_head_dim, v_head_dim, k_dtype, v_dtype,
        )? {
            self.keys = Some(new_k);
            self.values = Some(new_v);
            self.pending_rows = 0;
            self.shared_prefix_out.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// Stage allocation/growth and copy-on-write detachment into owned local
    /// `(keys, values)` handles without mutating `self`.
    ///
    /// Returns `(next_keys, next_values, grew, clear_shared)` where both
    /// handles are independent C++ `mlx::core::array` descriptors safe for
    /// staged `slice_assign_axis_inplace` writes without mutating `self` on
    /// partial failure.
    #[allow(clippy::too_many_arguments)]
    fn stage_rows_for_write(
        &self,
        batch_size: i64,
        n_kv_heads: i64,
        seq_len: i32,
        k_head_dim: i64,
        v_head_dim: i64,
        k_dtype: DType,
        v_dtype: DType,
    ) -> Result<(MxArray, MxArray, bool, bool)> {
        if let Some((grown_k, grown_v)) = self.stage_grown_rows(
            batch_size, n_kv_heads, seq_len, k_head_dim, v_head_dim, k_dtype, v_dtype,
        )? {
            return Ok((grown_k, grown_v, true, true));
        }
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason(
                "KV cache buffers missing before slice update",
            ));
        };
        if self.shared_prefix_out.load(Ordering::Acquire) {
            let detached_k = cached_keys.deep_copy()?;
            let detached_v = cached_values.deep_copy()?;
            MxArray::eval_arrays(&[&detached_k, &detached_v])?;
            return Ok((detached_k, detached_v, false, true));
        }
        let cloned_k = MxArray::from_handle(
            unsafe { mlx_sys::mlx_array_clone_handle(cached_keys.as_raw_ptr()) },
            "kv_cache_slice_assign_clone_k",
        )?;
        let cloned_v = MxArray::from_handle(
            unsafe { mlx_sys::mlx_array_clone_handle(cached_values.as_raw_ptr()) },
            "kv_cache_slice_assign_clone_v",
        )?;
        Ok((cloned_k, cloned_v, false, false))
    }

    /// Updates the cache with new keys and values, returning either contiguous
    /// K/V tensors or a zero-copy `(prefix, suffix)` split when this cache was
    /// initialized via [`Self::share_prefix`].
    pub(crate) fn update_and_fetch_split(
        &mut self,
        keys: &MxArray,
        values: &MxArray,
    ) -> Result<KvFetch> {
        // Extract dimensions without copying entire shape vectors
        let batch_size = keys.shape_at(0)?;
        let n_kv_heads = keys.shape_at(1)?;
        let seq_len = i32::try_from(keys.shape_at(2)?)
            .map_err(|_| Error::from_reason("KV cache input sequence is too large"))?;
        let k_head_dim = keys.shape_at(3)?;
        let v_head_dim = values.shape_at(3)?;

        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;

        // Stage allocation/growth and copy-on-write detachment into local
        // handles without mutating `self`. If either K or V write fails
        // (including on an empty cache), `self.keys`, `self.values`,
        // `self.offset`, `self.pending_rows`, and `self.shared_prefix_out`
        // remain untouched.
        let (mut next_k, mut next_v, grew, clear_shared) = self.stage_rows_for_write(
            batch_size,
            n_kv_heads,
            seq_len,
            k_head_dim,
            v_head_dim,
            keys.dtype()?,
            values.dtype()?,
        )?;

        // On CUDA, MLX's slice_update copies the whole pre-allocated cache buffer
        // on every step; kernels::kv::store_kv_pair writes only the new rows in place.
        let mut stored_in_place = false;
        if crate::accelerator::cuda_ops_available()
            && values.ndim()? == 4
            && values.shape_at(0)? == batch_size
            && values.shape_at(1)? == n_kv_heads
            && values.shape_at(2)? == i64::from(seq_len)
            && let Some((new_k, new_v)) =
                crate::kernels::kv::store_kv_pair(&next_k, &next_v, keys, values, prev)?
        {
            next_k = new_k;
            next_v = new_v;
            stored_in_place = true;
        }
        if !stored_in_place {
            next_k.slice_assign_axis_inplace(2, prev as i64, next as i64, keys)?;
            next_v.slice_assign_axis_inplace(2, prev as i64, next as i64, values)?;
        }

        // Return slice of buffer containing valid data [0:next]
        // This creates new arrays only for the return value
        let result_keys = next_k.slice_axis(2, 0, next as i64)?;
        let result_values = next_v.slice_axis(2, 0, next as i64)?;
        let fetch = if self.prefix_len > 0 {
            let (Some(pk), Some(pv)) = (&self.prefix_keys, &self.prefix_values) else {
                return Err(Error::from_reason(
                    "KV cache shared prefix buffers missing while prefix_len > 0",
                ));
            };
            KvFetch::Split {
                prefix_k: pk.clone(),
                prefix_v: pv.clone(),
                suffix_k: result_keys,
                suffix_v: result_values,
            }
        } else {
            KvFetch::Contiguous {
                keys: result_keys,
                values: result_values,
            }
        };

        // Publish updated buffers, offset, and metadata ONLY after BOTH K and V
        // writes (and view construction) have succeeded.
        self.keys = Some(next_k);
        self.values = Some(next_v);
        self.offset = next;
        if grew {
            self.pending_rows = 0;
        }
        if clear_shared {
            self.shared_prefix_out.store(false, Ordering::Release);
        }

        Ok(fetch)
    }

    /// Updates the cache with new keys and values, and returns all cached keys/values.
    ///
    /// # Arguments
    /// * `keys` - New keys to add, shape: (batch, n_kv_heads, seq_len, head_dim)
    /// * `values` - New values to add, shape: (batch, n_kv_heads, seq_len, head_dim)
    ///
    /// # Returns
    /// Array containing [cached_keys, cached_values] including the new entries
    pub fn update_and_fetch(
        &mut self,
        keys: &MxArray,
        values: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let batch_size = keys.shape_at(0)?;
        self.update_and_fetch_split(keys, values)?
            .into_contiguous(batch_size)
    }

    /// Fused CUDA QK-Norm + non-traditional partial RoPE + in-place KV store.
    ///
    /// Expects `q_in` `[B, T, Hq, D]` and `k_in` / `v_in` `[B, T, Hkv, D]` in BF16.
    /// When the fused CUDA kernel accepts the contract, returns
    /// `Ok(Some((q_sdpa, cached_keys, cached_values)))` where `q_sdpa` is
    /// `[B, Hq, T, D]` and `cached_keys`/`cached_values` are `[B, Hkv, 0..offset+T, D]`.
    /// Returns `Ok(None)` without advancing `self.offset` on contract miss so the
    /// caller can run the unfused QK-norm + RoPE + `update_and_fetch` path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qk_norm_rope_update_and_fetch(
        &mut self,
        q_in: &MxArray,
        k_in: &MxArray,
        v_in: &MxArray,
        q_norm_w: &MxArray,
        k_norm_w: &MxArray,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if self.prefix_len > 0
            || !crate::accelerator::cuda_ops_available()
            || q_in.dtype()? != DType::BFloat16
            || k_in.dtype()? != DType::BFloat16
            || v_in.dtype()? != DType::BFloat16
            || q_norm_w.dtype()? != DType::BFloat16
            || k_norm_w.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let batch_size = k_in.shape_at(0)?;
        let seq_len = i32::try_from(k_in.shape_at(1)?)
            .map_err(|_| Error::from_reason("KV cache input sequence is too large"))?;
        let n_kv_heads = k_in.shape_at(2)?;
        let k_head_dim = k_in.shape_at(3)?;
        let v_head_dim = v_in.shape_at(3)?;
        if k_head_dim != v_head_dim {
            return Ok(None);
        }

        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;
        self.ensure_rows(
            batch_size,
            n_kv_heads,
            seq_len,
            k_head_dim,
            v_head_dim,
            DType::BFloat16,
            DType::BFloat16,
        )?;
        self.detach_shared_buffers_if_needed()?;
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        let Some((q_out, new_k, new_v)) = crate::kernels::kv::qk_norm_rope_kv_store(
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            cached_keys,
            cached_values,
            eps,
            rope_dims,
            rope_base,
            rope_scale,
            prev,
        )?
        else {
            return Ok(None);
        };
        self.keys = Some(new_k);
        self.values = Some(new_v);
        self.offset = next;

        let result_keys = self
            .keys
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache keys missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        let result_values = self
            .values
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache values missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        Ok(Some((q_out, result_keys, result_values)))
    }

    /// Generalized fused CUDA QK-Norm (optional) + RoPE (traditional or split-half) +
    /// in-place KV cache store.
    ///
    /// Supports both BF16 and F32 (`q_bthd`, `k_bthd`, `v_bthd`, and cache buffers
    /// sharing the same dtype), optional Q/K RMSNorm weights, decoupled `rope_offset`
    /// vs `self.offset` (for sliding-window KV caches after `retain_recent`), and
    /// optional `[B, T, Hq, D]` output layout (`q_out_bthd = true`) vs `[B, Hq, T, D]`.
    ///
    /// Returns `Ok(None)` without advancing `self.offset` on contract miss so the
    /// caller can fall back cleanly to the unfused path.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_update_and_fetch_ext(
        &mut self,
        q_bthd: &MxArray,
        k_bthd: &MxArray,
        v_bthd: &MxArray,
        q_norm_w: Option<&MxArray>,
        k_norm_w: Option<&MxArray>,
        rope_offset: i32,
        eps: f32,
        rope_base: f32,
        rope_scale: f32,
        rope_dims: i32,
        traditional: bool,
        q_out_bthd: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if self.prefix_len > 0
            || !crate::accelerator::cuda_ops_available()
            || q_norm_w.is_some() != k_norm_w.is_some()
        {
            return Ok(None);
        }
        let dt = q_bthd.dtype()?;
        if !matches!(dt, DType::BFloat16 | DType::Float32)
            || k_bthd.dtype()? != dt
            || v_bthd.dtype()? != dt
        {
            return Ok(None);
        }
        if let Some(cached_keys) = &self.keys
            && cached_keys.dtype()? != dt
        {
            return Ok(None);
        }
        if let Some(cached_values) = &self.values
            && cached_values.dtype()? != dt
        {
            return Ok(None);
        }
        if q_bthd.ndim()? != 4 || k_bthd.ndim()? != 4 || v_bthd.ndim()? != 4 {
            return Ok(None);
        }
        let batch_size = k_bthd.shape_at(0)?;
        let seq_len = i32::try_from(k_bthd.shape_at(1)?)
            .map_err(|_| Error::from_reason("KV cache input sequence is too large"))?;
        if batch_size <= 0 || seq_len <= 0 {
            return Ok(None);
        }
        let n_kv_heads = k_bthd.shape_at(2)?;
        let k_head_dim = k_bthd.shape_at(3)?;
        let v_head_dim = v_bthd.shape_at(3)?;
        if k_head_dim != v_head_dim
            || q_bthd.shape_at(0)? != batch_size
            || q_bthd.shape_at(1)? != i64::from(seq_len)
            || q_bthd.shape_at(3)? != k_head_dim
            || v_bthd.shape_at(0)? != batch_size
            || v_bthd.shape_at(1)? != i64::from(seq_len)
            || v_bthd.shape_at(2)? != n_kv_heads
        {
            return Ok(None);
        }

        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;
        self.ensure_rows(
            batch_size, n_kv_heads, seq_len, k_head_dim, v_head_dim, dt, dt,
        )?;
        self.detach_shared_buffers_if_needed()?;
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        if cached_keys.dtype()? != dt || cached_values.dtype()? != dt {
            return Ok(None);
        }

        let apply_norm = q_norm_w.is_some();
        let mut out_q = std::ptr::null_mut();
        let mut out_k_cache = std::ptr::null_mut();
        let mut out_v_cache = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_qk_norm_rope_kv_store_ext_cuda(
                q_bthd.as_raw_ptr(),
                k_bthd.as_raw_ptr(),
                v_bthd.as_raw_ptr(),
                q_norm_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                k_norm_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                cached_keys.as_raw_ptr(),
                cached_values.as_raw_ptr(),
                prev,
                rope_offset,
                eps,
                rope_base,
                rope_scale,
                rope_dims,
                traditional,
                apply_norm,
                q_out_bthd,
                &mut out_q,
                &mut out_k_cache,
                &mut out_v_cache,
            )
        };
        if !ok || out_q.is_null() || out_k_cache.is_null() || out_v_cache.is_null() {
            if !out_q.is_null() {
                unsafe { mlx_sys::mlx_array_delete(out_q) };
            }
            if !out_k_cache.is_null() {
                unsafe { mlx_sys::mlx_array_delete(out_k_cache) };
            }
            if !out_v_cache.is_null() {
                unsafe { mlx_sys::mlx_array_delete(out_v_cache) };
            }
            return Ok(None);
        }
        let q_out = MxArray::from_handle(out_q, "qk_norm_rope_kv_store_ext:q")?;
        let new_k = MxArray::from_handle(out_k_cache, "qk_norm_rope_kv_store_ext:k_cache")?;
        let new_v = MxArray::from_handle(out_v_cache, "qk_norm_rope_kv_store_ext:v_cache")?;
        self.keys = Some(new_k);
        self.values = Some(new_v);
        self.offset = next;

        let result_keys = self
            .keys
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache keys missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        let result_values = self
            .values
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache values missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        Ok(Some((q_out, result_keys, result_values)))
    }

    /// Tree-RoPE variant of [`Self::qk_norm_rope_update_and_fetch`]: applies
    /// QK-Norm + non-traditional partial RoPE at position `offset + depths[t]`
    /// while storing K/V at slot `offset + t`.
    ///
    /// Returns `Ok(None)` without advancing `self.offset` if the CUDA kernel
    /// is unavailable or declines the shape/dtype contract.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn qk_norm_rope_update_and_fetch_tree(
        &mut self,
        q: &MxArray,
        k: &MxArray,
        v: &MxArray,
        q_norm_weight: &MxArray,
        k_norm_weight: &MxArray,
        depths: &MxArray,
        norm_eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        rope_traditional: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.qk_norm_rope_update_and_fetch_tree_inner(
            q,
            k,
            v,
            q_norm_weight,
            k_norm_weight,
            depths,
            norm_eps,
            rope_dims,
            rope_base,
            rope_scale,
            rope_traditional,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_update_and_fetch_tree(
        &mut self,
        q: &MxArray,
        k: &MxArray,
        v: &MxArray,
        q_norm_weight: &MxArray,
        k_norm_weight: &MxArray,
        depths: &MxArray,
        norm_eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        rope_traditional: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.qk_norm_rope_update_and_fetch_tree_inner(
            q,
            k,
            v,
            q_norm_weight,
            k_norm_weight,
            depths,
            norm_eps,
            rope_dims,
            rope_base,
            rope_scale,
            rope_traditional,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_update_and_fetch_tree_inner(
        &mut self,
        q: &MxArray,
        k: &MxArray,
        v: &MxArray,
        q_norm_weight: &MxArray,
        k_norm_weight: &MxArray,
        depths: &MxArray,
        norm_eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        rope_traditional: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if self.prefix_len > 0
            || rope_traditional
            || !crate::accelerator::cuda_ops_available()
            || q.dtype()? != DType::BFloat16
            || k.dtype()? != DType::BFloat16
            || v.dtype()? != DType::BFloat16
            || q_norm_weight.dtype()? != DType::BFloat16
            || k_norm_weight.dtype()? != DType::BFloat16
            || depths.dtype()? != DType::Int32
            || depths.ndim()? != 1
        {
            return Ok(None);
        }
        let batch_size = k.shape_at(0)?;
        let seq_len = i32::try_from(k.shape_at(1)?)
            .map_err(|_| Error::from_reason("KV cache input sequence is too large"))?;
        let n_kv_heads = k.shape_at(2)?;
        let k_head_dim = k.shape_at(3)?;
        let v_head_dim = v.shape_at(3)?;
        if k_head_dim != v_head_dim || depths.shape_at(0)? != i64::from(seq_len) {
            return Ok(None);
        }

        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;
        self.ensure_rows(
            batch_size,
            n_kv_heads,
            seq_len,
            k_head_dim,
            v_head_dim,
            DType::BFloat16,
            DType::BFloat16,
        )?;
        self.detach_shared_buffers_if_needed()?;
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        let Some((q_out, new_k, new_v)) = crate::kernels::kv::qk_norm_rope_kv_store_tree(
            q,
            k,
            v,
            q_norm_weight,
            k_norm_weight,
            cached_keys,
            cached_values,
            depths,
            norm_eps,
            rope_dims,
            rope_base,
            rope_scale,
            prev,
        )?
        else {
            return Ok(None);
        };
        self.keys = Some(new_k);
        self.values = Some(new_v);
        self.offset = next;

        let result_keys = self
            .keys
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache keys missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        let result_values = self
            .values
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache values missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        Ok(Some((q_out, result_keys, result_values)))
    }

    /// Explicit-positions variant of [`Self::qk_norm_rope_update_and_fetch`]:
    /// applies QK-Norm (optionally in `PreciseF32` with FP32 weights) +
    /// non-traditional partial RoPE at per-token `positions[b, t]` (`int32[B, T]`)
    /// while storing K/V in place at suffix slot `self.offset + t`.
    ///
    /// When `self.prefix_len > 0`, returns `KvFetch::Split { prefix_k, prefix_v, suffix_k, suffix_v }`
    /// with zero prefix copy; otherwise returns `KvFetch::Contiguous`.
    /// Returns `Ok(None)` without advancing `self.offset` if the CUDA kernel
    /// is unavailable or declines the shape/dtype contract.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qk_norm_rope_update_and_fetch_positions_split(
        &mut self,
        q_in: &MxArray,
        k_in: &MxArray,
        v_in: &MxArray,
        q_norm_w: &MxArray,
        k_norm_w: &MxArray,
        positions: &MxArray,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        precise_f32: bool,
    ) -> Result<Option<(MxArray, KvFetch)>> {
        let expected_w_dt = if precise_f32 {
            DType::Float32
        } else {
            DType::BFloat16
        };
        if !crate::accelerator::cuda_ops_available()
            || q_in.dtype()? != DType::BFloat16
            || k_in.dtype()? != DType::BFloat16
            || v_in.dtype()? != DType::BFloat16
            || q_norm_w.dtype()? != expected_w_dt
            || k_norm_w.dtype()? != expected_w_dt
            || positions.dtype()? != DType::Int32
            || positions.ndim()? != 2
        {
            return Ok(None);
        }
        let batch_size = k_in.shape_at(0)?;
        let seq_len = i32::try_from(k_in.shape_at(1)?)
            .map_err(|_| Error::from_reason("KV cache input sequence is too large"))?;
        let n_kv_heads = k_in.shape_at(2)?;
        let k_head_dim = k_in.shape_at(3)?;
        let v_head_dim = v_in.shape_at(3)?;
        if batch_size <= 0
            || seq_len <= 0
            || k_head_dim != v_head_dim
            || positions.shape_at(0)? != batch_size
            || positions.shape_at(1)? != i64::from(seq_len)
        {
            return Ok(None);
        }

        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;
        self.ensure_rows(
            batch_size,
            n_kv_heads,
            seq_len,
            k_head_dim,
            v_head_dim,
            DType::BFloat16,
            DType::BFloat16,
        )?;
        self.detach_shared_buffers_if_needed()?;
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        let Some((q_out, new_k, new_v)) = crate::kernels::kv::qk_norm_rope_kv_store_positions(
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            cached_keys,
            cached_values,
            positions,
            prev,
            eps,
            rope_dims,
            rope_base,
            rope_scale,
            precise_f32,
        )?
        else {
            return Ok(None);
        };
        self.keys = Some(new_k);
        self.values = Some(new_v);
        self.offset = next;

        let result_keys = self
            .keys
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache keys missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        let result_values = self
            .values
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache values missing after buffer update"))?
            .slice_axis(2, 0, self.offset as i64)?;
        if self.prefix_len > 0 {
            let (Some(pk), Some(pv)) = (&self.prefix_keys, &self.prefix_values) else {
                return Err(Error::from_reason(
                    "KV cache shared prefix buffers missing while prefix_len > 0",
                ));
            };
            Ok(Some((
                q_out,
                KvFetch::Split {
                    prefix_k: pk.clone(),
                    prefix_v: pv.clone(),
                    suffix_k: result_keys,
                    suffix_v: result_values,
                },
            )))
        } else {
            Ok(Some((
                q_out,
                KvFetch::Contiguous {
                    keys: result_keys,
                    values: result_values,
                },
            )))
        }
    }

    /// Contiguous wrapper over [`Self::qk_norm_rope_update_and_fetch_positions_split`].
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn qk_norm_rope_update_and_fetch_positions(
        &mut self,
        q_in: &MxArray,
        k_in: &MxArray,
        v_in: &MxArray,
        q_norm_w: &MxArray,
        k_norm_w: &MxArray,
        positions: &MxArray,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        precise_f32: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.qk_norm_rope_update_and_fetch_positions_inner(
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            positions,
            eps,
            rope_dims,
            rope_base,
            rope_scale,
            precise_f32,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_update_and_fetch_positions(
        &mut self,
        q_in: &MxArray,
        k_in: &MxArray,
        v_in: &MxArray,
        q_norm_w: &MxArray,
        k_norm_w: &MxArray,
        positions: &MxArray,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        precise_f32: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        self.qk_norm_rope_update_and_fetch_positions_inner(
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            positions,
            eps,
            rope_dims,
            rope_base,
            rope_scale,
            precise_f32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_update_and_fetch_positions_inner(
        &mut self,
        q_in: &MxArray,
        k_in: &MxArray,
        v_in: &MxArray,
        q_norm_w: &MxArray,
        k_norm_w: &MxArray,
        positions: &MxArray,
        eps: f32,
        rope_dims: i32,
        rope_base: f32,
        rope_scale: f32,
        precise_f32: bool,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        let batch_size = k_in.shape_at(0)?;
        let Some((q_out, fetch)) = self.qk_norm_rope_update_and_fetch_positions_split(
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            positions,
            eps,
            rope_dims,
            rope_base,
            rope_scale,
            precise_f32,
        )?
        else {
            return Ok(None);
        };
        let (keys, values) = fetch.into_contiguous(batch_size)?;
        Ok(Some((q_out, keys, values)))
    }

    /// Append a block of K and V rows with ONE store dispatch for the whole
    /// layer, in place into the cache buffers. The bytes equal the
    /// slice_update path ([`Self::update_and_fetch`]), which stays the
    /// fallback when the fused store declines (no Metal, a geometry it does
    /// not serve).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn store_block(&mut self, block: &KvBlock) -> Result<()> {
        self.store_block_inner(block)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn store_block(&mut self, block: &KvBlock) -> Result<()> {
        self.store_block_inner(block)
    }

    fn store_block_inner(&mut self, block: &KvBlock) -> Result<()> {
        let plan = self.plan_store(block)?;
        let mut out: [*mut mlx_sys::mlx_array; 2] = [std::ptr::null_mut(); 2];
        let offsets = [plan.offset; 2];
        // SAFETY: every pointer is a live array handle for the call; `out`
        // receives owned handles (same buffers as `dst`) or stays null.
        let ok = unsafe {
            mlx_sys::mlx_kv_store_rows(
                plan.dst.len() as i32,
                plan.dst.as_ptr(),
                plan.src.as_ptr(),
                offsets.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if !ok {
            return self.store_block_unfused(block);
        }
        self.adopt_store(&out[..plan.dst.len()], plan.seq_len)
    }

    /// Grow for `block` and gather the store's (cache, rows) handle pairs:
    /// K and V. The pointers stay valid while the cache and block are
    /// untouched.
    fn plan_store(&mut self, block: &KvBlock) -> Result<StorePlan> {
        let KvBlock::Bf16 { keys, values } = block;
        let seq_len = i32::try_from(keys.shape_at(2)?)
            .map_err(|_| Error::from_reason("KV cache input sequence is too large"))?;
        let offset = self.offset;
        self.ensure_rows(
            keys.shape_at(0)?,
            keys.shape_at(1)?,
            seq_len,
            keys.shape_at(3)?,
            values.shape_at(3)?,
            keys.dtype()?,
            values.dtype()?,
        )?;
        self.detach_shared_buffers_if_needed()?;
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason(
                "KV cache buffers missing after buffer update",
            ));
        };
        Ok(StorePlan {
            dst: vec![cached_keys.as_raw_ptr(), cached_values.as_raw_ptr()],
            src: vec![keys.as_raw_ptr(), values.as_raw_ptr()],
            offset,
            seq_len,
        })
    }

    /// Replace the buffer handles with the store primitive's outputs (same
    /// buffers) and advance the offset.
    fn adopt_store(&mut self, out: &[*mut mlx_sys::mlx_array], seq_len: i32) -> Result<()> {
        self.keys = Some(MxArray::from_handle(out[0], "kv_store_rows:keys")?);
        self.values = Some(MxArray::from_handle(out[1], "kv_store_rows:values")?);
        self.offset += seq_len;
        Ok(())
    }

    fn store_block_unfused(&mut self, block: &KvBlock) -> Result<()> {
        let KvBlock::Bf16 { keys, values } = block;
        self.update_and_fetch(keys, values).map(|_| ())
    }

    /// Resets the cache, clearing all stored keys and values.
    pub fn reset(&mut self) {
        self.prefix_keys = None;
        self.prefix_values = None;
        self.prefix_len = 0;
        self.keys = None;
        self.values = None;
        self.offset = 0;
        self.pending_rows = 0;
        self.shared_prefix_out.store(false, Ordering::Release);
    }

    /// Reset the logical sequence while retaining the allocated buffers.
    /// No value beyond the new offset is observable by update_and_fetch.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reset_keep_capacity(&mut self) {
        self.prefix_keys = None;
        self.prefix_values = None;
        self.prefix_len = 0;
        self.offset = 0;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reset_keep_capacity(&mut self) {
        self.prefix_keys = None;
        self.prefix_values = None;
        self.prefix_len = 0;
        self.offset = 0;
    }

    /// Fork a reusable prefix into an independently writable cache. Cloning an
    /// MxArray handle would alias the buffers modified by update_and_fetch.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fork(&self) -> Result<Self> {
        self.fork_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fork(&self) -> Result<Self> {
        self.fork_inner()
    }

    fn fork_inner(&self) -> Result<Self> {
        Ok(Self {
            prefix_keys: self.prefix_keys.clone(),
            prefix_values: self.prefix_values.clone(),
            prefix_len: self.prefix_len,
            keys: self.keys.as_ref().map(MxArray::deep_copy).transpose()?,
            values: self.values.as_ref().map(MxArray::deep_copy).transpose()?,
            offset: self.offset,
            step: self.step,
            pending_rows: self.pending_rows,
            shared_prefix_out: AtomicBool::new(false),
        })
    }

    /// Fork a reusable prefix into an independently writable cache with
    /// `extra_rows` of trailing zero capacity beyond `offset` allocated in one
    /// pass (avoiding a deep-copy followed by a growth copy on the first append).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fork_with_extra_capacity(&self, extra_rows: usize) -> Result<Self> {
        self.fork_with_extra_capacity_inner(extra_rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fork_with_extra_capacity(&self, extra_rows: usize) -> Result<Self> {
        self.fork_with_extra_capacity_inner(extra_rows)
    }

    fn fork_with_extra_capacity_inner(&self, extra_rows: usize) -> Result<Self> {
        if extra_rows == 0 {
            return self.fork();
        }
        let extra = i64::try_from(extra_rows)
            .ok()
            .filter(|&r| {
                i64::from(self.offset)
                    .checked_add(r)
                    .is_some_and(|cap| cap <= i64::from(i32::MAX))
            })
            .ok_or_else(|| Error::from_reason("KV cache fork capacity overflow"))?;
        match (&self.keys, &self.values) {
            (None, None) => Ok(Self {
                prefix_keys: self.prefix_keys.clone(),
                prefix_values: self.prefix_values.clone(),
                prefix_len: self.prefix_len,
                keys: None,
                values: None,
                offset: self.offset,
                step: self.step,
                pending_rows: self.pending_rows.max(extra),
                shared_prefix_out: AtomicBool::new(false),
            }),
            (Some(keys), Some(values)) => {
                if self.offset <= 0 {
                    return Ok(Self {
                        prefix_keys: self.prefix_keys.clone(),
                        prefix_values: self.prefix_values.clone(),
                        prefix_len: self.prefix_len,
                        keys: None,
                        values: None,
                        offset: 0,
                        step: self.step,
                        pending_rows: self.pending_rows.max(extra),
                        shared_prefix_out: AtomicBool::new(false),
                    });
                }
                let offset = i64::from(self.offset);
                let live_plus_pad = |buf: &MxArray| -> Result<MxArray> {
                    let live = if buf.shape_at(2)? == offset {
                        buf.clone()
                    } else {
                        buf.slice_axis(2, 0, offset)?
                    };
                    let pad = MxArray::zeros(
                        &[buf.shape_at(0)?, buf.shape_at(1)?, extra, buf.shape_at(3)?],
                        Some(buf.dtype()?),
                    )?;
                    MxArray::concatenate(&live, &pad, 2)
                };
                Ok(Self {
                    prefix_keys: self.prefix_keys.clone(),
                    prefix_values: self.prefix_values.clone(),
                    prefix_len: self.prefix_len,
                    keys: Some(live_plus_pad(keys)?),
                    values: Some(live_plus_pad(values)?),
                    offset: self.offset,
                    step: self.step,
                    pending_rows: 0,
                    shared_prefix_out: AtomicBool::new(false),
                })
            }
            _ => Err(Error::from_reason(
                "KVCache::fork_with_extra_capacity found mismatched keys/values state",
            )),
        }
    }

    /// Shrink allocated KV buffers to hold only the live `[0..offset]` rows in
    /// freshly allocated owned storage so long-lived snapshots (such as
    /// prepared voice prefixes) do not retain trailing zero padding or pin
    /// oversized parent allocations.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn compact(&mut self) -> Result<()> {
        self.compact_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn compact(&mut self) -> Result<()> {
        self.compact_inner()
    }

    fn compact_inner(&mut self) -> Result<()> {
        if self.offset <= 0 {
            self.keys = None;
            self.values = None;
            self.offset = 0;
            self.shared_prefix_out.store(false, Ordering::Release);
            return Ok(());
        }
        let offset = i64::from(self.offset);
        match (&mut self.keys, &mut self.values) {
            (None, None) => Ok(()),
            (Some(keys), Some(values)) => {
                let mut detached_k = false;
                let mut detached_v = false;
                if keys.shape_at(2)? > offset {
                    *keys = keys.slice_axis(2, 0, offset)?.deep_copy()?;
                    detached_k = true;
                }
                if values.shape_at(2)? > offset {
                    *values = values.slice_axis(2, 0, offset)?.deep_copy()?;
                    detached_v = true;
                }
                if detached_k && detached_v {
                    self.shared_prefix_out.store(false, Ordering::Release);
                }
                Ok(())
            }
            _ => Err(Error::from_reason(
                "KVCache::compact found mismatched keys/values state",
            )),
        }
    }

    /// Configured allocation granularity (rows added per growth step).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn growth_step(&self) -> usize {
        self.step as usize
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn growth_step(&self) -> usize {
        self.step as usize
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_step_for_test(&mut self, step: i32) {
        self.step = step;
    }

    /// Zero-copy shared-prefix view of a batch-1 prefix cache `[1, Hkv, P, D]`
    /// for batched decoding across `batch` sequences.
    ///
    /// Keeps the immutable prefix `[1, Hkv, P, D]` uncopied in `prefix_keys` /
    /// `prefix_values` and allocates only compact suffix buffers (`step = 64`)
    /// on subsequent appends. Marks `self` for copy-on-write detachment so any
    /// later in-place mutation of `self` cannot overwrite the shared prefix.
    pub fn share_prefix(&self, batch: i64) -> Result<Self> {
        let _batch_i32 = i32::try_from(batch)
            .ok()
            .filter(|&b| b >= 1)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "KVCache::share_prefix requires batch in 1..=i32::MAX, got {batch}"
                ))
            })?;
        if self.prefix_len > 0 {
            let (Some(pk), Some(pv)) = (&self.prefix_keys, &self.prefix_values) else {
                return Err(Error::from_reason(
                    "KVCache::share_prefix found missing prefix buffers while prefix_len > 0",
                ));
            };
            if self.offset <= 0 {
                return Ok(Self {
                    prefix_keys: Some(pk.clone()),
                    prefix_values: Some(pv.clone()),
                    prefix_len: self.prefix_len,
                    keys: None,
                    values: None,
                    offset: 0,
                    step: 64,
                    pending_rows: 0,
                    shared_prefix_out: AtomicBool::new(false),
                });
            }
            let (Some(keys), Some(values)) = (&self.keys, &self.values) else {
                return Err(Error::from_reason(
                    "KVCache::share_prefix found missing suffix buffers while offset > 0",
                ));
            };
            let k_batch = keys.shape_at(0)?;
            let v_batch = values.shape_at(0)?;
            if k_batch != 1 || v_batch != 1 {
                return Err(Error::from_reason(format!(
                    "KVCache::share_prefix requires batch=1, got keys={k_batch}, values={v_batch}"
                )));
            }
            let total = self
                .prefix_len
                .checked_add(self.offset)
                .ok_or_else(|| Error::from_reason("KVCache::share_prefix length overflow"))?;
            let k_suf = keys.slice_axis(2, 0, i64::from(self.offset))?;
            let v_suf = values.slice_axis(2, 0, i64::from(self.offset))?;
            let merged_k = MxArray::concatenate(pk, &k_suf, 2)?;
            let merged_v = MxArray::concatenate(pv, &v_suf, 2)?;
            // `merged_k`/`merged_v` are lazy views over `self.keys`/`self.values`;
            // force copy-on-write if `self` is later mutated in place.
            self.shared_prefix_out.store(true, Ordering::Release);
            return Ok(Self {
                prefix_keys: Some(merged_k),
                prefix_values: Some(merged_v),
                prefix_len: total,
                keys: None,
                values: None,
                offset: 0,
                step: 64,
                pending_rows: 0,
                shared_prefix_out: AtomicBool::new(false),
            });
        }

        match (&self.keys, &self.values) {
            (None, None) => Ok(Self {
                prefix_keys: None,
                prefix_values: None,
                prefix_len: 0,
                keys: None,
                values: None,
                offset: 0,
                step: 64,
                pending_rows: 0,
                shared_prefix_out: AtomicBool::new(false),
            }),
            (Some(keys), Some(values)) => {
                let k_batch = keys.shape_at(0)?;
                let v_batch = values.shape_at(0)?;
                if k_batch != 1 || v_batch != 1 {
                    return Err(Error::from_reason(format!(
                        "KVCache::share_prefix requires batch=1, got keys={k_batch}, values={v_batch}"
                    )));
                }
                if self.offset <= 0 {
                    return Ok(Self {
                        prefix_keys: None,
                        prefix_values: None,
                        prefix_len: 0,
                        keys: None,
                        values: None,
                        offset: 0,
                        step: 64,
                        pending_rows: 0,
                        shared_prefix_out: AtomicBool::new(false),
                    });
                }
                let p = i64::from(self.offset);
                let pk = if keys.shape_at(2)? == p {
                    keys.clone()
                } else {
                    keys.slice_axis(2, 0, p)?
                };
                let pv = if values.shape_at(2)? == p {
                    values.clone()
                } else {
                    values.slice_axis(2, 0, p)?
                };
                self.shared_prefix_out.store(true, Ordering::Release);
                Ok(Self {
                    prefix_keys: Some(pk),
                    prefix_values: Some(pv),
                    prefix_len: self.offset,
                    keys: None,
                    values: None,
                    offset: 0,
                    step: 64,
                    pending_rows: 0,
                    shared_prefix_out: AtomicBool::new(false),
                })
            }
            _ => Err(Error::from_reason(
                "KVCache::share_prefix found mismatched keys/values state",
            )),
        }
    }

    /// Broadcast a batch-1 prefix cache `[1, Hkv, offset, D]` to `[batch, Hkv, offset, D]`.
    ///
    /// Returns an error if `batch < 1`, if only one of `keys`/`values` is populated,
    /// or if the current cached batch dimension is not 1.
    pub fn broadcast_batch(&self, batch: i64) -> Result<Self> {
        let batch_i32 = i32::try_from(batch)
            .ok()
            .filter(|&b| b >= 1)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "KVCache::broadcast_batch requires batch in 1..=i32::MAX, got {batch}"
                ))
            })?;
        if self.prefix_len > 0 {
            let (Some(pk), Some(pv)) = (&self.prefix_keys, &self.prefix_values) else {
                return Err(Error::from_reason(
                    "KVCache::broadcast_batch found missing prefix buffers while prefix_len > 0",
                ));
            };
            let tile_or_copy = |buf: &MxArray| -> Result<MxArray> {
                if batch == 1 {
                    buf.deep_copy()
                } else {
                    MxArray::tile(buf, &[batch_i32, 1, 1, 1])
                }
            };
            let pk_b = tile_or_copy(pk)?;
            let pv_b = tile_or_copy(pv)?;
            if self.offset <= 0 {
                return Ok(Self {
                    prefix_keys: None,
                    prefix_values: None,
                    prefix_len: 0,
                    keys: Some(pk_b),
                    values: Some(pv_b),
                    offset: self.prefix_len,
                    step: self.step,
                    pending_rows: self.pending_rows,
                    shared_prefix_out: AtomicBool::new(false),
                });
            }
            let (Some(keys), Some(values)) = (&self.keys, &self.values) else {
                return Err(Error::from_reason(
                    "KVCache::broadcast_batch found missing suffix buffers while offset > 0",
                ));
            };
            let k_batch = keys.shape_at(0)?;
            let v_batch = values.shape_at(0)?;
            if k_batch != 1 || v_batch != 1 {
                return Err(Error::from_reason(format!(
                    "KVCache::broadcast_batch requires batch=1, got keys={k_batch}, values={v_batch}"
                )));
            }
            let total = self
                .prefix_len
                .checked_add(self.offset)
                .ok_or_else(|| Error::from_reason("KVCache::broadcast_batch length overflow"))?;
            let ks_b = tile_or_copy(&keys.slice_axis(2, 0, i64::from(self.offset))?)?;
            let vs_b = tile_or_copy(&values.slice_axis(2, 0, i64::from(self.offset))?)?;
            return Ok(Self {
                prefix_keys: None,
                prefix_values: None,
                prefix_len: 0,
                keys: Some(MxArray::concatenate(&pk_b, &ks_b, 2)?),
                values: Some(MxArray::concatenate(&pv_b, &vs_b, 2)?),
                offset: total,
                step: self.step,
                pending_rows: self.pending_rows,
                shared_prefix_out: AtomicBool::new(false),
            });
        }
        match (&self.keys, &self.values) {
            (None, None) => Ok(Self {
                prefix_keys: None,
                prefix_values: None,
                prefix_len: 0,
                keys: None,
                values: None,
                offset: self.offset,
                step: self.step,
                pending_rows: self.pending_rows,
                shared_prefix_out: AtomicBool::new(false),
            }),
            (Some(keys), Some(values)) => {
                let k_batch = keys.shape_at(0)?;
                let v_batch = values.shape_at(0)?;
                if k_batch != 1 || v_batch != 1 {
                    return Err(Error::from_reason(format!(
                        "KVCache::broadcast_batch requires batch=1, got keys={k_batch}, values={v_batch}"
                    )));
                }
                if self.offset <= 0 {
                    return Ok(Self {
                        prefix_keys: None,
                        prefix_values: None,
                        prefix_len: 0,
                        keys: None,
                        values: None,
                        offset: 0,
                        step: self.step,
                        pending_rows: self.pending_rows,
                        shared_prefix_out: AtomicBool::new(false),
                    });
                }
                let offset = i64::from(self.offset);
                let k_valid = keys.slice_axis(2, 0, offset)?;
                let v_valid = values.slice_axis(2, 0, offset)?;
                let (new_k, new_v) = if batch == 1 {
                    (k_valid.deep_copy()?, v_valid.deep_copy()?)
                } else {
                    (
                        MxArray::tile(&k_valid, &[batch_i32, 1, 1, 1])?,
                        MxArray::tile(&v_valid, &[batch_i32, 1, 1, 1])?,
                    )
                };
                Ok(Self {
                    prefix_keys: None,
                    prefix_values: None,
                    prefix_len: 0,
                    keys: Some(new_k),
                    values: Some(new_v),
                    offset: self.offset,
                    step: self.step,
                    pending_rows: self.pending_rows,
                    shared_prefix_out: AtomicBool::new(false),
                })
            }
            _ => Err(Error::from_reason(
                "KVCache::broadcast_batch found mismatched keys/values state",
            )),
        }
    }

    /// Compact the batch dimension (axis 0) in place by selecting rows at `indices`.
    ///
    /// Takes across the full `[0..capacity]` buffers so existing sequence
    /// capacity is preserved and the resulting arrays are fresh, contiguous,
    /// unaliased buffers safe for subsequent in-place KV stores. Leaves
    /// `offset`, `step`, and `pending_rows` unchanged.
    pub fn select_batch_rows(&mut self, indices: &MxArray) -> Result<()> {
        if indices.ndim()? != 1 || indices.shape_at(0)? < 1 {
            return Err(Error::from_reason(
                "KVCache::select_batch_rows requires a non-empty 1D index array",
            ));
        }
        match (&self.keys, &self.values) {
            (None, None) => Ok(()),
            (Some(keys), Some(values)) => {
                let new_k = keys.take(indices, 0)?;
                let new_v = values.take(indices, 0)?;
                self.keys = Some(new_k);
                self.values = Some(new_v);
                self.shared_prefix_out.store(false, Ordering::Release);
                Ok(())
            }
            _ => Err(Error::from_reason(
                "KVCache::select_batch_rows found mismatched keys/values state",
            )),
        }
    }

    /// Retain a bounded suffix. Position encodings must use a separate absolute
    /// cursor: this cache's offset counts resident rows only.
    ///
    /// Keeps capacity at `rows + self.step` inside a freshly allocated buffer so
    /// subsequent appends up to `self.step` rows never trigger a growth copy,
    /// while never mutating any previously held or forked buffer in place.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn retain_recent(&mut self, rows: usize) -> Result<()> {
        self.retain_recent_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn retain_recent(&mut self, rows: usize) -> Result<()> {
        self.retain_recent_inner(rows)
    }

    fn retain_recent_inner(&mut self, rows: usize) -> Result<()> {
        let total = self.prefix_len.saturating_add(self.offset);
        if rows >= total as usize {
            return Ok(());
        }
        if self.prefix_len > 0 {
            if rows <= self.offset as usize {
                self.prefix_keys = None;
                self.prefix_values = None;
                self.prefix_len = 0;
            } else {
                let keep_prefix = (rows - self.offset as usize) as i64;
                let start = i64::from(self.prefix_len) - keep_prefix;
                let end = i64::from(self.prefix_len);
                if let Some(pk) = &mut self.prefix_keys {
                    *pk = pk.slice_axis(2, start, end)?;
                }
                if let Some(pv) = &mut self.prefix_values {
                    *pv = pv.slice_axis(2, start, end)?;
                }
                self.prefix_len = keep_prefix as i32;
                return Ok(());
            }
        }
        if rows >= self.offset as usize {
            return Ok(());
        }
        let keep = i64::try_from(rows)
            .ok()
            .filter(|&k| k <= i64::from(i32::MAX))
            .ok_or_else(|| Error::from_reason("KV cache retain_recent rows overflow"))?;
        let step = i64::from(self.step);
        let target_cap = keep
            .checked_add(step)
            .filter(|&cap| cap <= i64::from(i32::MAX))
            .ok_or_else(|| Error::from_reason("KV cache retain_recent capacity overflow"))?;
        let end = i64::from(self.offset);
        let start = end - keep;
        for buffer in [&mut self.keys, &mut self.values] {
            let Some(existing) = buffer.as_ref() else {
                continue;
            };
            let batch = existing.shape_at(0)?;
            let heads = existing.shape_at(1)?;
            let dim = existing.shape_at(3)?;
            let dtype = existing.dtype()?;
            let new_buf = if keep == 0 {
                MxArray::zeros(&[batch, heads, target_cap, dim], Some(dtype))?
            } else {
                let suffix = existing.slice_axis(2, start, end)?;
                let pad = MxArray::zeros(&[batch, heads, step, dim], Some(dtype))?;
                MxArray::concatenate(&suffix, &pad, 2)?
            };
            *buffer = Some(new_buf);
        }
        self.offset = keep as i32;
        self.shared_prefix_out.store(false, Ordering::Release);
        Ok(())
    }

    /// Make the buffer hold at least `rows` rows (rounded up to the step), so
    /// appends up to that frontier never grow it. An empty cache only records
    /// the size for its first allocation; a live cache copies `[0:offset]`
    /// into the larger buffer once. Rows past `offset` are never read.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reserve(&mut self, rows: i64) -> Result<()> {
        self.reserve_inner(rows)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reserve(&mut self, rows: i64) -> Result<()> {
        self.reserve_inner(rows)
    }

    fn reserve_inner(&mut self, rows: i64) -> Result<()> {
        let rows = rows - i64::from(self.prefix_len);
        if rows <= 0 {
            return Ok(());
        }
        let step = self.step as i64;
        let target = rows
            .checked_add(step - 1)
            .map(|rows| rows / step * step)
            .filter(|&target| target <= i32::MAX as i64)
            .ok_or_else(|| {
                Error::from_reason(format!("KV cache reservation of {rows} rows is too large"))
            })?;
        let Some(keys) = &self.keys else {
            self.pending_rows = self.pending_rows.max(target);
            return Ok(());
        };
        if self.suffix_capacity()? >= rows {
            return Ok(());
        }
        let values = self
            .values
            .as_ref()
            .ok_or_else(|| Error::from_reason("KV cache values missing while keys are present"))?;
        let extra = target - self.offset as i64;
        let zeros_like = |cached: &MxArray| -> Result<MxArray> {
            MxArray::zeros(
                &[
                    cached.shape_at(0)?,
                    cached.shape_at(1)?,
                    extra,
                    cached.shape_at(3)?,
                ],
                Some(cached.dtype()?),
            )
        };
        let new_k = zeros_like(keys)?;
        let new_v = zeros_like(values)?;
        self.append_rows(Some(self.offset as i64), new_k, new_v)
    }

    fn suffix_capacity(&self) -> Result<i64> {
        self.keys.as_ref().map_or(Ok(0), |keys| keys.shape_at(2))
    }

    /// Rows the key buffer can hold without growing (0 before the first
    /// allocation).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn capacity(&self) -> Result<i64> {
        Ok(i64::from(self.prefix_len) + self.suffix_capacity()?)
    }

    /// Pending row reservation recorded by [`Self::reserve`] before the first
    /// allocation (0 once allocated or if never reserved).
    pub(crate) fn pending_rows(&self) -> i64 {
        self.pending_rows
    }

    /// Build `buffer[0:keep_rows]` (the whole buffer when `None`) followed by
    /// `new_k` / `new_v`, or return `(new_k, new_v)` directly before the first
    /// allocation or when no row is kept, without mutating `self`.
    fn build_appended_rows(
        &self,
        keep_rows: Option<i64>,
        new_k: MxArray,
        new_v: MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            if self.keys.is_some() {
                return Err(Error::from_reason(
                    "KV cache values missing while keys are present",
                ));
            }
            return Ok((new_k, new_v));
        };
        if keep_rows == Some(0) {
            return Ok((new_k, new_v));
        }
        let keep = |cached: &MxArray| -> Result<MxArray> {
            match keep_rows {
                Some(rows) => cached.slice_axis(2, 0, rows),
                None => Ok(cached.clone()),
            }
        };
        let (kept_keys, kept_values) = (keep(cached_keys)?, keep(cached_values)?);
        let new_keys = MxArray::concatenate(&kept_keys, &new_k, 2)?;
        let new_values = MxArray::concatenate(&kept_values, &new_v, 2)?;
        Ok((new_keys, new_values))
    }

    /// Replace the buffers with `buffer[0:keep_rows]` (the whole buffer when
    /// `None`) followed by `new_k` / `new_v`, or with the new buffers alone
    /// before the first allocation or when no row is kept.
    fn append_rows(
        &mut self,
        keep_rows: Option<i64>,
        new_k: MxArray,
        new_v: MxArray,
    ) -> Result<()> {
        let (new_keys, new_values) = self.build_appended_rows(keep_rows, new_k, new_v)?;
        self.keys = Some(new_keys);
        self.values = Some(new_values);
        self.shared_prefix_out.store(false, Ordering::Release);
        Ok(())
    }

    /// Returns the current offset (total logical number of cached tokens,
    /// including any shared prefix).
    pub fn get_offset(&self) -> i32 {
        self.prefix_len + self.offset
    }

    /// Whether this cache holds an immutable shared prefix (`prefix_len > 0`).
    pub(crate) fn has_shared_prefix(&self) -> bool {
        self.prefix_len > 0
    }

    /// Number of tokens in the immutable shared prefix (0 when contiguous).
    #[allow(dead_code)]
    pub fn prefix_len(&self) -> i32 {
        self.prefix_len
    }

    /// Get a reference to the immutable shared prefix keys, if any.
    pub fn prefix_keys_ref(&self) -> Option<&MxArray> {
        self.prefix_keys.as_ref()
    }

    /// Get a reference to the immutable shared prefix values, if any.
    pub fn prefix_values_ref(&self) -> Option<&MxArray> {
        self.prefix_values.as_ref()
    }

    /// Get a reference to the cached keys (suffix buffer when shared-prefix is active).
    pub fn keys_ref(&self) -> Option<&MxArray> {
        self.keys.as_ref()
    }

    /// Get a reference to the cached values (suffix buffer when shared-prefix is active).
    pub fn values_ref(&self) -> Option<&MxArray> {
        self.values.as_ref()
    }

    /// Consume the cache and transfer its backing arrays to a different
    /// decoder implementation without cloning their reference-counted
    /// handles. This is used when a dense prefill hands ownership to a fused
    /// token-step kernel.
    pub(crate) fn into_parts(self) -> (Option<MxArray>, Option<MxArray>, i32) {
        (self.keys, self.values, self.offset)
    }

    /// Set the cached keys directly (used by fused forward pass).
    pub fn set_keys(&mut self, keys: MxArray) {
        self.keys = Some(keys);
        self.pending_rows = 0;
    }

    /// Set the cached values directly (used by fused forward pass).
    pub fn set_values(&mut self, values: MxArray) {
        self.values = Some(values);
    }

    /// Set the cache offset directly (used by fused forward pass).
    pub fn set_offset(&mut self, offset: i32) {
        self.offset = offset;
    }

    /// Trim the cache to keep only the first `new_len` tokens.
    ///
    /// This is used in speculative decoding to rewind the cache when draft tokens
    /// are rejected. After trimming, subsequent calls to `update_and_fetch` will
    /// overwrite the trimmed portion.
    ///
    /// # Arguments
    /// * `new_len` - New length of the cache (must be <= current offset)
    ///
    /// # Note
    /// This doesn't actually deallocate memory - it just updates the offset.
    /// The next `update_and_fetch` call will overwrite the trimmed data in-place.
    pub fn trim(&mut self, new_len: i32) {
        if new_len <= 0 {
            self.prefix_keys = None;
            self.prefix_values = None;
            self.prefix_len = 0;
            self.offset = 0;
        } else if self.prefix_len > 0 {
            if new_len < self.prefix_len {
                if let Some(pk) = &mut self.prefix_keys
                    && let Ok(sliced) = pk.slice_axis(2, 0, i64::from(new_len))
                {
                    *pk = sliced;
                }
                if let Some(pv) = &mut self.prefix_values
                    && let Ok(sliced) = pv.slice_axis(2, 0, i64::from(new_len))
                {
                    *pv = sliced;
                }
                self.prefix_len = new_len;
                self.offset = 0;
            } else if new_len < self.prefix_len + self.offset {
                self.offset = new_len - self.prefix_len;
            }
        } else if new_len < self.offset {
            self.offset = new_len;
        }
        // If new_len >= total offset, do nothing (can't grow via trim)
    }

    /// Compact accepted speculative tree rows from `base_offset + accepted_nodes[r]`
    /// into contiguous slots `base_offset + r` and rewind `self.offset` to
    /// `base_offset + accepted_nodes.len()`.
    ///
    /// When `is_contiguous_prefix` is true (`accepted_nodes == [0, 1, ..., K-1]`),
    /// performs a zero-copy `trim(base_offset + K)`.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) fn compact_tree_rows(
        &mut self,
        base_offset: i32,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<()> {
        self.compact_tree_rows_with_indices(base_offset, accepted_nodes, is_contiguous_prefix, None)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn compact_tree_rows(
        &mut self,
        base_offset: i32,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
    ) -> Result<()> {
        self.compact_tree_rows_with_indices(base_offset, accepted_nodes, is_contiguous_prefix, None)
    }

    /// Like [`Self::compact_tree_rows`], reusing a caller-uploaded
    /// `accepted_i32` (`int32[K]`) across all FullAttention layers in one commit.
    pub(crate) fn compact_tree_rows_with_indices(
        &mut self,
        base_offset: i32,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
        accepted_i32: Option<&MxArray>,
    ) -> Result<()> {
        let total_offset = self.prefix_len + self.offset;
        if base_offset < self.prefix_len {
            return Err(Error::from_reason(format!(
                "KVCache::compact_tree_rows: base_offset {base_offset} < prefix_len {}",
                self.prefix_len
            )));
        }
        if accepted_nodes.len() > 16 {
            return Err(Error::from_reason(format!(
                "KVCache::compact_tree_rows: accepted node count {} exceeds 16",
                accepted_nodes.len()
            )));
        }
        let keep = accepted_nodes.len() as i32;
        let target = base_offset
            .checked_add(keep)
            .ok_or_else(|| Error::from_reason("KVCache::compact_tree_rows: frontier overflow"))?;
        if target > total_offset {
            return Err(Error::from_reason(format!(
                "KVCache::compact_tree_rows: frontier {target} exceeds cache offset {total_offset}",
            )));
        }
        for (idx, &node) in accepted_nodes.iter().enumerate() {
            if node >= 16 {
                return Err(Error::from_reason(format!(
                    "KVCache::compact_tree_rows: node index {node} outside 0..16"
                )));
            }
            if is_contiguous_prefix && node != idx {
                return Err(Error::from_reason(format!(
                    "KVCache::compact_tree_rows: is_contiguous_prefix set but accepted_nodes[{idx}] == {node}"
                )));
            }
            let src = base_offset
                .checked_add(node as i32)
                .ok_or_else(|| Error::from_reason("KVCache::compact_tree_rows: row overflow"))?;
            if src >= total_offset {
                return Err(Error::from_reason(format!(
                    "KVCache::compact_tree_rows: source row {src} >= cache offset {total_offset}",
                )));
            }
        }
        if is_contiguous_prefix || accepted_nodes.is_empty() {
            self.trim(target);
            return Ok(());
        }

        self.detach_shared_buffers_if_needed()?;
        let local_base = base_offset - self.prefix_len;
        let local_target = target - self.prefix_len;
        let (Some(k_cache), Some(v_cache)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason(
                "KVCache::compact_tree_rows: cache buffers missing",
            ));
        };
        let owned_idx;
        let idx_ref = match accepted_i32 {
            Some(arr) => arr,
            None => {
                let nodes: Vec<i32> = accepted_nodes.iter().map(|&n| n as i32).collect();
                owned_idx = MxArray::from_int32(&nodes, &[nodes.len() as i64])?;
                &owned_idx
            }
        };
        if let Some((new_k, new_v)) =
            crate::kernels::kv::kv_compact_rows(k_cache, v_cache, local_base, idx_ref)?
        {
            self.keys = Some(new_k);
            self.values = Some(new_v);
            self.offset = local_target;
            return Ok(());
        }

        // Non-CUDA fallback: gather all accepted rows first (avoiding any
        // overlap hazard), then write them into `local_base..local_target`.
        let abs_indices: Vec<i32> = accepted_nodes
            .iter()
            .map(|&n| local_base + n as i32)
            .collect();
        let abs_arr = MxArray::from_int32(&abs_indices, &[abs_indices.len() as i64])?;
        let gathered_k = k_cache.take(&abs_arr, 2)?;
        let gathered_v = v_cache.take(&abs_arr, 2)?;
        let mut next_k = MxArray::from_handle(
            unsafe { mlx_sys::mlx_array_clone_handle(k_cache.as_raw_ptr()) },
            "kv_cache_compact_clone_k",
        )?;
        let mut next_v = MxArray::from_handle(
            unsafe { mlx_sys::mlx_array_clone_handle(v_cache.as_raw_ptr()) },
            "kv_cache_compact_clone_v",
        )?;
        next_k.slice_assign_axis_inplace(
            2,
            i64::from(local_base),
            i64::from(local_target),
            &gathered_k,
        )?;
        next_v.slice_assign_axis_inplace(
            2,
            i64::from(local_base),
            i64::from(local_target),
            &gathered_v,
        )?;
        self.keys = Some(next_k);
        self.values = Some(next_v);
        self.offset = local_target;
        Ok(())
    }
}
