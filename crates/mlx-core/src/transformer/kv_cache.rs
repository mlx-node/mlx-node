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
}

impl KvFormat {
    /// `"int8"` / `"bf16"` (case-insensitive); `None` is BF16.
    pub fn parse(value: Option<&str>) -> std::result::Result<Self, String> {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("bf16") => Ok(Self::Bf16),
            Some("int8") => Ok(Self::Int8),
            Some(other) => Err(format!(
                "unknown kv_format {other:?}: expected \"int8\" or \"bf16\""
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
        }
    }

    /// Bytes one (token, head) row of `head_dim` costs in one K or V tensor,
    /// including the int8 row's fp32 scale.
    pub fn row_bytes(self, head_dim: i64, activation_bytes: u64) -> u64 {
        match self {
            Self::Bf16 => head_dim.max(0) as u64 * activation_bytes,
            Self::Int8 => head_dim.max(0) as u64 + 4,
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

/// One layer's block of new rows, for [`KVCache::store_block`].
pub(crate) enum KvBlock {
    /// BF16 `[B, H, T, D]` rows (any strides).
    Bf16 { keys: MxArray, values: MxArray },
}

/// One cache's share of a fused row store: the (cache, block) handle pairs
/// and the row the block lands on.
struct StorePlan {
    dst: Vec<*mut mlx_sys::mlx_array>,
    src: Vec<*mut mlx_sys::mlx_array>,
    offset: i32,
    seq_len: i32,
}

/// Key-Value cache for efficient transformer inference.
///
/// Uses pre-allocated buffers with in-place assignment to avoid O(N²) concatenation overhead.
/// Defaults to 256-token allocation chunks. Short, bounded sequences can use a
/// smaller growth step without changing the logical cache or reset semantics.
pub struct KVCache {
    keys: Option<MxArray>,
    values: Option<MxArray>,
    offset: i32,
    step: i32,
    /// Rows the first allocation must hold (set by [`Self::reserve`] while
    /// the cache is still empty); 0 when nothing is reserved.
    pending_rows: i64,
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
            keys: None,
            values: None,
            offset: 0,
            step: 256, // Pre-allocate 256 tokens at a time (matching MLX-LM)
            pending_rows: 0,
        }
    }

    /// Choose allocation granularity for a workload with a known sequence bound.
    /// This controls spare capacity, not how many tokens attention can observe.
    pub(crate) fn with_growth_step(rows: usize) -> Result<Self> {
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

    /// Grow the buffers so rows `[prev, prev + seq_len)` exist; `k_dtype` /
    /// `v_dtype` and the head dims describe the row buffers.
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
        let prev = self.offset;
        let next = prev
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("KV cache sequence is too large"))?;
        let needs_grow = match &self.keys {
            Some(cached_keys) => i64::from(next) > cached_keys.shape_at(2)?,
            None => true,
        };
        if !needs_grow {
            return Ok(());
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
        let retained = keep_rows.unwrap_or(self.capacity()?);
        if retained + new_rows > i64::from(i32::MAX) {
            return Err(Error::from_reason("KV cache allocation is too large"));
        }
        let k_shape = [batch_size, n_kv_heads, new_rows, k_head_dim];
        let v_shape = [batch_size, n_kv_heads, new_rows, v_head_dim];

        // Pre-allocate new buffer filled with zeros
        let new_k = MxArray::zeros(&k_shape, Some(k_dtype))?;
        let new_v = MxArray::zeros(&v_shape, Some(v_dtype))?;

        // Align to step boundary if needed; only concatenate when growing
        // the buffer (rare!)
        self.append_rows(keep_rows, new_k, new_v)?;
        self.pending_rows = 0;
        Ok(())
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
        self.ensure_rows(
            batch_size,
            n_kv_heads,
            seq_len,
            k_head_dim,
            v_head_dim,
            keys.dtype()?,
            values.dtype()?,
        )?;

        // In-place assignment: write new keys/values to pre-allocated buffer
        // This is O(N) instead of O(N²) concatenation!
        self.offset = next;

        // On CUDA, MLX's slice_update copies the whole pre-allocated cache buffer
        // on every step; kernels::kv::store_kv_pair writes only the new rows in place.
        let mut stored_in_place = false;
        if crate::accelerator::cuda_ops_available()
            && let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values)
            && let Some((new_k, new_v)) =
                crate::kernels::kv::store_kv_pair(cached_keys, cached_values, keys, values, prev)?
        {
            self.keys = Some(new_k);
            self.values = Some(new_v);
            stored_in_place = true;
        }
        if !stored_in_place {
            // Get mutable references and perform TRUE in-place updates
            // This modifies the pre-allocated buffers directly without creating new arrays!
            if let Some(cached_keys) = self.keys.as_mut() {
                cached_keys.slice_assign_axis_inplace(2, prev as i64, self.offset as i64, keys)?;
            }
            if let Some(cached_values) = self.values.as_mut() {
                cached_values.slice_assign_axis_inplace(
                    2,
                    prev as i64,
                    self.offset as i64,
                    values,
                )?;
            }
        }

        // Return slice of buffer containing valid data [0:offset]
        // This creates new arrays only for the return value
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

        Ok((result_keys, result_values))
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
        if !crate::accelerator::cuda_ops_available()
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

    /// Tree-RoPE variant of [`Self::qk_norm_rope_update_and_fetch`]: applies
    /// QK-Norm + non-traditional partial RoPE at position `offset + depths[t]`
    /// while storing K/V at slot `offset + t`.
    ///
    /// Returns `Ok(None)` without advancing `self.offset` if the CUDA kernel
    /// is unavailable or declines the shape/dtype contract.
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
        if rope_traditional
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
    /// while storing K/V in place at slot `offset + t`.
    ///
    /// Returns `Ok(None)` without advancing `self.offset` if the CUDA kernel
    /// is unavailable or declines the shape/dtype contract.
    #[allow(clippy::too_many_arguments)]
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
        Ok(Some((q_out, result_keys, result_values)))
    }

    /// Append a block of K and V rows with ONE store dispatch for the whole
    /// layer, in place into the cache buffers. The bytes equal the
    /// slice_update path ([`Self::update_and_fetch`]), which stays the
    /// fallback when the fused store declines (no Metal, a geometry it does
    /// not serve).
    pub(crate) fn store_block(&mut self, block: &KvBlock) -> Result<()> {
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
        self.keys = None;
        self.values = None;
        self.offset = 0;
        self.pending_rows = 0;
    }

    /// Reset the logical sequence while retaining the allocated buffers.
    /// No value beyond the new offset is observable by update_and_fetch.
    pub(crate) fn reset_keep_capacity(&mut self) {
        self.offset = 0;
    }

    /// Fork a reusable prefix into an independently writable cache. Cloning an
    /// MxArray handle would alias the buffers modified by update_and_fetch.
    pub(crate) fn fork(&self) -> Result<Self> {
        Ok(Self {
            keys: self.keys.as_ref().map(MxArray::deep_copy).transpose()?,
            values: self.values.as_ref().map(MxArray::deep_copy).transpose()?,
            offset: self.offset,
            step: self.step,
            pending_rows: self.pending_rows,
        })
    }

    /// Fork a reusable prefix into an independently writable cache with
    /// `extra_rows` of trailing zero capacity beyond `offset` allocated in one
    /// pass (avoiding a deep-copy followed by a growth copy on the first append).
    pub(crate) fn fork_with_extra_capacity(&self, extra_rows: usize) -> Result<Self> {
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
                keys: None,
                values: None,
                offset: self.offset,
                step: self.step,
                pending_rows: self.pending_rows.max(extra),
            }),
            (Some(keys), Some(values)) => {
                if self.offset <= 0 {
                    return Ok(Self {
                        keys: None,
                        values: None,
                        offset: 0,
                        step: self.step,
                        pending_rows: self.pending_rows.max(extra),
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
                    keys: Some(live_plus_pad(keys)?),
                    values: Some(live_plus_pad(values)?),
                    offset: self.offset,
                    step: self.step,
                    pending_rows: 0,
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
    pub(crate) fn compact(&mut self) -> Result<()> {
        if self.offset <= 0 {
            self.keys = None;
            self.values = None;
            self.offset = 0;
            return Ok(());
        }
        let offset = i64::from(self.offset);
        match (&mut self.keys, &mut self.values) {
            (None, None) => Ok(()),
            (Some(keys), Some(values)) => {
                if keys.shape_at(2)? > offset {
                    *keys = keys.slice_axis(2, 0, offset)?.deep_copy()?;
                }
                if values.shape_at(2)? > offset {
                    *values = values.slice_axis(2, 0, offset)?.deep_copy()?;
                }
                Ok(())
            }
            _ => Err(Error::from_reason(
                "KVCache::compact found mismatched keys/values state",
            )),
        }
    }

    /// Configured allocation granularity (rows added per growth step).
    pub(crate) fn growth_step(&self) -> usize {
        self.step as usize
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
        match (&self.keys, &self.values) {
            (None, None) => Ok(Self {
                keys: None,
                values: None,
                offset: self.offset,
                step: self.step,
                pending_rows: self.pending_rows,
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
                        keys: None,
                        values: None,
                        offset: 0,
                        step: self.step,
                        pending_rows: self.pending_rows,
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
                    keys: Some(new_k),
                    values: Some(new_v),
                    offset: self.offset,
                    step: self.step,
                    pending_rows: self.pending_rows,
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
    pub(crate) fn retain_recent(&mut self, rows: usize) -> Result<()> {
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
        Ok(())
    }

    /// Make the buffer hold at least `rows` rows (rounded up to the step), so
    /// appends up to that frontier never grow it. An empty cache only records
    /// the size for its first allocation; a live cache copies `[0:offset]`
    /// into the larger buffer once. Rows past `offset` are never read.
    pub(crate) fn reserve(&mut self, rows: i64) -> Result<()> {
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
        if self.capacity()? >= rows {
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

    /// Rows the key buffer can hold without growing (0 before the first
    /// allocation).
    pub(crate) fn capacity(&self) -> Result<i64> {
        self.keys.as_ref().map_or(Ok(0), |keys| keys.shape_at(2))
    }

    /// Pending row reservation recorded by [`Self::reserve`] before the first
    /// allocation (0 once allocated or if never reserved).
    pub(crate) fn pending_rows(&self) -> i64 {
        self.pending_rows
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
        let (Some(cached_keys), Some(cached_values)) = (&self.keys, &self.values) else {
            if self.keys.is_some() {
                return Err(Error::from_reason(
                    "KV cache values missing while keys are present",
                ));
            }
            self.keys = Some(new_k);
            self.values = Some(new_v);
            return Ok(());
        };
        if keep_rows == Some(0) {
            self.keys = Some(new_k);
            self.values = Some(new_v);
            return Ok(());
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
        self.keys = Some(new_keys);
        self.values = Some(new_values);
        Ok(())
    }

    /// Returns the current offset (number of cached tokens).
    pub fn get_offset(&self) -> i32 {
        self.offset
    }

    /// Get a reference to the cached keys.
    pub fn keys_ref(&self) -> Option<&MxArray> {
        self.keys.as_ref()
    }

    /// Get a reference to the cached values.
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
        if new_len < 0 {
            self.offset = 0;
        } else if new_len < self.offset {
            self.offset = new_len;
        }
        // If new_len >= offset, do nothing (can't grow via trim)
    }

    /// Compact accepted speculative tree rows from `base_offset + accepted_nodes[r]`
    /// into contiguous slots `base_offset + r` and rewind `self.offset` to
    /// `base_offset + accepted_nodes.len()`.
    ///
    /// When `is_contiguous_prefix` is true (`accepted_nodes == [0, 1, ..., K-1]`),
    /// performs a zero-copy `trim(base_offset + K)`.
    #[allow(dead_code)]
    pub(crate) fn compact_tree_rows(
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
        if base_offset < 0 {
            return Err(Error::from_reason(format!(
                "KVCache::compact_tree_rows: negative base_offset {base_offset}"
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
        if target > self.offset {
            return Err(Error::from_reason(format!(
                "KVCache::compact_tree_rows: frontier {target} exceeds cache offset {}",
                self.offset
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
            if src >= self.offset {
                return Err(Error::from_reason(format!(
                    "KVCache::compact_tree_rows: source row {src} >= cache offset {}",
                    self.offset
                )));
            }
        }
        if is_contiguous_prefix || accepted_nodes.is_empty() {
            self.trim(target);
            return Ok(());
        }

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
            crate::kernels::kv::kv_compact_rows(k_cache, v_cache, base_offset, idx_ref)?
        {
            self.keys = Some(new_k);
            self.values = Some(new_v);
            self.offset = target;
            return Ok(());
        }

        // Non-CUDA fallback: gather all accepted rows first (avoiding any
        // overlap hazard), then write them into `base_offset..target`.
        let abs_indices: Vec<i32> = accepted_nodes
            .iter()
            .map(|&n| base_offset + n as i32)
            .collect();
        let abs_arr = MxArray::from_int32(&abs_indices, &[abs_indices.len() as i64])?;
        let gathered_k = k_cache.take(&abs_arr, 2)?;
        let gathered_v = v_cache.take(&abs_arr, 2)?;
        if let Some(cached_keys) = self.keys.as_mut() {
            cached_keys.slice_assign_axis_inplace(
                2,
                i64::from(base_offset),
                i64::from(target),
                &gathered_k,
            )?;
        }
        if let Some(cached_values) = self.values.as_mut() {
            cached_values.slice_assign_axis_inplace(
                2,
                i64::from(base_offset),
                i64::from(target),
                &gathered_v,
            )?;
        }
        self.offset = target;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::kv_int8::Int8KvRows;

    /// Gate: the geometry default is int8 wherever the int8 kernels read the
    /// model: D256 with whole GQA groups at BF16 compute, the 122B's 32 / 2
    /// included; a non-divisible split, zero KV heads, D128 and f16 / f32
    /// compute stay BF16.
    /// Mutation D1: `default_for_geometry` keeps a `gqa <= 8` clause → red
    /// at "122B".
    #[test]
    fn kv_format_default_is_int8_wherever_the_pool_reads_it() {
        let gpu = (unsafe { mlx_sys::mlx_metal_is_available() }
            || unsafe { mlx_sys::mlx_cuda_is_available() })
            && unsafe { mlx_sys::mlx_default_device() } == 1;
        let int8 = if gpu { KvFormat::Int8 } else { KvFormat::Bf16 };
        let bf16 = DType::BFloat16;
        assert_eq!(
            KvFormat::default_for_geometry(256, 24, 4, bf16),
            int8,
            "27B"
        );
        assert_eq!(
            KvFormat::default_for_geometry(256, 16, 2, bf16),
            int8,
            "35B"
        );
        assert_eq!(
            KvFormat::default_for_geometry(256, 32, 2, bf16),
            int8,
            "122B"
        );
        assert_eq!(
            KvFormat::default_for_geometry(256, 24, 5, bf16),
            KvFormat::Bf16
        );
        assert_eq!(
            KvFormat::default_for_geometry(256, 24, 0, bf16),
            KvFormat::Bf16
        );
        assert_eq!(
            KvFormat::default_for_geometry(128, 24, 4, bf16),
            KvFormat::Bf16
        );
        for compute in [DType::Float16, DType::Float32] {
            assert_eq!(
                KvFormat::default_for_geometry(256, 16, 2, compute),
                KvFormat::Bf16,
                "35B at {compute:?} compute"
            );
            assert_eq!(
                KvFormat::default_for_geometry(256, 24, 4, compute),
                KvFormat::Bf16,
                "27B at {compute:?} compute"
            );
        }
    }

    fn assert_shape(arr: &MxArray, expected: &[i64]) {
        let shape = arr.shape().unwrap();
        assert_eq!(shape.len(), expected.len(), "Shape dimension mismatch");
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(shape[i], exp, "Shape mismatch at dimension {}", i);
        }
    }

    #[test]
    fn test_cache_creation() {
        let cache = KVCache::new();
        assert_eq!(cache.get_offset(), 0);
    }

    fn rand_bf16(shape: &[i64]) -> MxArray {
        MxArray::random_normal(shape, 0.0, 1.0, Some(DType::Float32))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn bits_equal(a: &MxArray, b: &MxArray) -> bool {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        a.shape().unwrap().as_ref() == b.shape().unwrap().as_ref()
            && af
                .as_ref()
                .iter()
                .zip(bf.as_ref().iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// The fused store must leave the cache buffers byte-identical to the
    /// slice_update path, with the transposed `values` view a verify emits,
    /// across a prefill, two verify blocks and a trim in between.
    #[test]
    #[cfg(target_os = "macos")]
    fn store_block_matches_slice_update_path() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        let (b, h, d) = (1i64, 4i64, 256i64);
        let mut reference = KVCache::new();
        let mut fused = KVCache::new();
        // Verify-shaped blocks: `values` is a [B, T, H, D] -> [B, H, T, D]
        // transpose view, keys contiguous.
        let make = |t: i64| {
            let keys = rand_bf16(&[b, h, t, d]);
            let values = rand_bf16(&[b, t, h, d])
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap();
            (keys, values)
        };
        let steps: [(i64, Option<i32>); 4] =
            [(300, None), (8, Some(303)), (8, Some(306)), (8, None)];
        for (t, trim_to) in steps {
            let (keys, values) = make(t);
            reference.update_and_fetch(&keys, &values).unwrap();
            fused
                .store_block(&KvBlock::Bf16 {
                    keys: keys.clone(),
                    values: values.clone(),
                })
                .unwrap();
            if let Some(to) = trim_to {
                reference.trim(to);
                fused.trim(to);
            }
            assert_eq!(reference.get_offset(), fused.get_offset());
        }
        for (i, (r, f)) in [
            (reference.keys_ref(), fused.keys_ref()),
            (reference.values_ref(), fused.values_ref()),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(bits_equal(r.unwrap(), f.unwrap()), "buffer {i} differs");
        }
    }

    /// One store dispatch per block, writing in place (the cache handle keeps
    /// its buffer).
    #[test]
    #[cfg(target_os = "macos")]
    fn store_block_is_one_in_place_dispatch() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        let mut cache = KVCache::new();
        cache
            .store_block(&KvBlock::Bf16 {
                keys: rand_bf16(&[1, 2, 20, 256]),
                values: rand_bf16(&[1, 2, 20, 256]),
            })
            .unwrap();
        let before = cache.keys_ref().unwrap().clone();
        before.eval();
        let (keys, values) = (rand_bf16(&[1, 2, 8, 256]), rand_bf16(&[1, 2, 8, 256]));
        MxArray::eval_arrays(&[&keys, &values]).unwrap();
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        cache
            .store_block(&KvBlock::Bf16 {
                keys: keys.clone(),
                values,
            })
            .unwrap();
        let after = cache.keys_ref().unwrap().clone();
        after.eval();
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(stores, 1, "one KvStoreRows evaluation for the block");
        // In place: the pre-store handle sees the new rows too.
        assert!(
            bits_equal(&before, &after),
            "store must write into the same buffer"
        );
        assert!(bits_equal(&after.slice_axis(2, 20, 28).unwrap(), &keys));
    }

    #[test]
    fn test_growth_step_validation() {
        assert!(KVCache::with_growth_step(0).is_err());
        assert!(KVCache::with_growth_step(i32::MAX as usize + 1).is_err());
        assert!(KVCache::with_growth_step(i32::MAX as usize).is_ok());
    }

    #[test]
    fn test_growth_overflow_is_rejected_before_allocation_or_mutation() {
        let row = MxArray::from_float32(&[1.], &[1, 1, 1, 1]).unwrap();
        let mut cache = KVCache::new();
        cache.update_and_fetch(&row, &row).unwrap();
        cache.step = i32::MAX;
        cache.offset = 256;
        // One retained buffer plus one huge step exceeds the index range.
        assert!(cache.update_and_fetch(&row, &row).is_err());
        assert_eq!(cache.offset, 256);
        assert_eq!(cache.capacity().unwrap(), 256);
        cache.offset = i32::MAX;
        assert!(cache.update_and_fetch(&row, &row).is_err());
        assert_eq!(cache.offset, i32::MAX);
        assert_eq!(cache.capacity().unwrap(), 256);
    }

    #[test]
    fn test_small_growth_steps_preserve_values_reset_reservation_and_forks() {
        for step in [1, 3, 16, 256] {
            let mut cache = KVCache::with_growth_step(step).unwrap();
            let mut expected = Vec::new();
            for count in [2, 1, 5, 17] {
                let input: Vec<f32> = (expected.len()..expected.len() + count)
                    .map(|i| i as f32)
                    .collect();
                let values = MxArray::from_float32(&input, &[1, 1, count as i64, 1]).unwrap();
                let (keys, vals) = cache.update_and_fetch(&values, &values).unwrap();
                expected.extend(input);
                assert_eq!(keys.to_float32().unwrap().as_ref(), expected.as_slice());
                assert_eq!(vals.to_float32().unwrap().as_ref(), expected.as_slice());
                assert!(cache.capacity().unwrap() < (expected.len() + step) as i64);
            }
            cache.reserve(cache.capacity().unwrap() + 40).unwrap();
            let capacity = cache.capacity().unwrap();
            assert_eq!(capacity % step as i64, 0);
            let mut fork = cache.fork().unwrap();
            assert_eq!(fork.step, step as i32);
            fork.reset_keep_capacity();
            let replacement = MxArray::from_float32(&[91., 92.], &[1, 1, 2, 1]).unwrap();
            let (keys, _) = fork.update_and_fetch(&replacement, &replacement).unwrap();
            assert_eq!(keys.to_float32().unwrap().as_ref(), &[91., 92.]);
            assert_eq!(fork.capacity().unwrap(), capacity);
            assert_eq!(cache.get_offset(), expected.len() as i32);
            assert_eq!(
                cache
                    .keys_ref()
                    .unwrap()
                    .slice_axis(2, 0, expected.len() as i64)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .as_ref(),
                expected.as_slice()
            );
            cache.reset();
            cache.reserve(5).unwrap();
            cache.update_and_fetch(&replacement, &replacement).unwrap();
            assert_eq!(
                cache.capacity().unwrap(),
                5usize.div_ceil(step) as i64 * step as i64
            );
        }
    }

    #[test]
    fn test_reuse_capacity_and_bounded_suffix_do_not_expose_old_rows() {
        let mut cache = KVCache::new();
        let old = MxArray::from_float32(&[1., 2., 3., 4.], &[1, 1, 4, 1]).unwrap();
        cache.update_and_fetch(&old, &old).unwrap();
        let capacity = cache.capacity().unwrap();
        cache.reset_keep_capacity();
        assert_eq!(cache.capacity().unwrap(), capacity);
        let next = MxArray::from_float32(&[7., 8., 9.], &[1, 1, 3, 1]).unwrap();
        let (keys, _) = cache.update_and_fetch(&next, &next).unwrap();
        assert_eq!(keys.to_float32().unwrap().as_ref(), &[7., 8., 9.]);
        cache.retain_recent(2).unwrap();
        let last = MxArray::from_float32(&[10.], &[1, 1, 1, 1]).unwrap();
        let (keys, _) = cache.update_and_fetch(&last, &last).unwrap();
        assert_eq!(keys.to_float32().unwrap().as_ref(), &[8., 9., 10.]);
    }

    #[test]
    fn test_retain_recent_keeps_capacity_and_isolates_fork() {
        let step = 8usize;
        let mut cache = KVCache::with_growth_step(step).unwrap();
        let initial = MxArray::from_float32(
            &(0..10).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 1, 10, 1],
        )
        .unwrap();
        let (k0, _) = cache.update_and_fetch(&initial, &initial).unwrap();
        k0.eval();

        // Fork BEFORE retain_recent to guarantee forked snapshot is never mutated.
        let mut forked = cache.fork().unwrap();
        let forked_before = forked
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, i64::from(forked.get_offset()))
            .unwrap()
            .to_float32_vec()
            .unwrap();

        // Retain 4 recent rows -> capacity must stay >= 4 + step (12).
        cache.retain_recent(4).unwrap();
        assert_eq!(cache.get_offset(), 4);
        let cap_after_retain = cache.capacity().unwrap();
        assert!(
            cap_after_retain >= (4 + step) as i64,
            "capacity shrunk to {cap_after_retain}, expected >= {}",
            4 + step
        );

        // Next append of `step` rows must fit without growing capacity.
        let more = MxArray::from_float32(
            &(100..100 + step).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 1, step as i64, 1],
        )
        .unwrap();
        let (k_after, _) = cache.update_and_fetch(&more, &more).unwrap();
        assert_eq!(cache.capacity().unwrap(), cap_after_retain);
        let mut expected: Vec<f32> = (6..10).map(|i| i as f32).collect();
        expected.extend((100..100 + step).map(|i| i as f32));
        assert_eq!(k_after.to_float32_vec().unwrap(), expected);

        // Forked snapshot must be completely untouched.
        let forked_after = forked
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, i64::from(forked.get_offset()))
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(forked_after, forked_before);
        let extra = MxArray::from_float32(&[999.0], &[1, 1, 1, 1]).unwrap();
        let (fk, _) = forked.update_and_fetch(&extra, &extra).unwrap();
        assert_eq!(fk.to_float32_vec().unwrap().last().copied(), Some(999.0));

        // retain_recent(0) keeps capacity >= step.
        cache.retain_recent(0).unwrap();
        assert_eq!(cache.get_offset(), 0);
        assert!(cache.capacity().unwrap() >= step as i64);
    }

    #[test]
    fn test_cache_default() {
        let cache = KVCache::default();
        assert_eq!(cache.get_offset(), 0);
    }

    #[test]
    fn test_fork_isolates_in_place_writes_and_keeps_capacity() {
        let mut prefix = KVCache::new();
        let input = MxArray::from_float32(&[1., 2., 3.], &[1, 1, 3, 1]).unwrap();
        let (keys, _) = prefix.update_and_fetch(&input, &input).unwrap();
        keys.eval();
        let mut fork = prefix.fork().unwrap();
        assert_eq!(fork.capacity().unwrap(), prefix.capacity().unwrap());
        fork.trim(1);
        let replacement = MxArray::from_float32(&[9., 8.], &[1, 1, 2, 1]).unwrap();
        let (keys, _) = fork.update_and_fetch(&replacement, &replacement).unwrap();
        assert_eq!(keys.to_float32().unwrap().as_ref(), &[1., 9., 8.]);
        let suffix = MxArray::from_float32(&[4.], &[1, 1, 1, 1]).unwrap();
        let (keys, _) = prefix.update_and_fetch(&suffix, &suffix).unwrap();
        assert_eq!(keys.to_float32().unwrap().as_ref(), &[1., 2., 3., 4.]);
        assert_eq!(fork.get_offset(), 3);
    }

    #[test]
    fn test_single_update() {
        let mut cache = KVCache::new();
        let keys = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();
        let values = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();

        let (result_k, result_v) = cache.update_and_fetch(&keys, &values).unwrap();

        assert_eq!(cache.get_offset(), 4);
        assert_shape(&result_k, &[1, 2, 4, 8]);
        assert_shape(&result_v, &[1, 2, 4, 8]);
    }

    #[test]
    fn test_multiple_updates() {
        let mut cache = KVCache::new();

        // First update: 4 tokens
        let keys1 = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();
        let values1 = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();
        cache.update_and_fetch(&keys1, &values1).unwrap();
        assert_eq!(cache.get_offset(), 4);

        // Second update: 3 more tokens
        let keys2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
        let values2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
        let (result_k, result_v) = cache.update_and_fetch(&keys2, &values2).unwrap();

        assert_eq!(cache.get_offset(), 7);
        assert_shape(&result_k, &[1, 2, 7, 8]);
        assert_shape(&result_v, &[1, 2, 7, 8]);
    }

    #[test]
    fn test_single_token_updates() {
        let mut cache = KVCache::new();

        // Initial prefill
        let keys1 = MxArray::zeros(&[1, 4, 5, 16], None).unwrap();
        let values1 = MxArray::zeros(&[1, 4, 5, 16], None).unwrap();
        cache.update_and_fetch(&keys1, &values1).unwrap();
        assert_eq!(cache.get_offset(), 5);

        // Single token updates (generation)
        for i in 0..3 {
            let key_token = MxArray::zeros(&[1, 4, 1, 16], None).unwrap();
            let value_token = MxArray::zeros(&[1, 4, 1, 16], None).unwrap();
            let (result_k, _) = cache.update_and_fetch(&key_token, &value_token).unwrap();

            assert_eq!(cache.get_offset(), 5 + i + 1);
            assert_shape(&result_k, &[1, 4, 5 + i as i64 + 1, 16]);
        }
    }

    #[test]
    fn test_reset() {
        let mut cache = KVCache::new();

        let keys = MxArray::zeros(&[2, 8, 6, 32], None).unwrap();
        let values = MxArray::zeros(&[2, 8, 6, 32], None).unwrap();
        cache.update_and_fetch(&keys, &values).unwrap();
        assert_eq!(cache.get_offset(), 6);

        cache.reset();
        assert_eq!(cache.get_offset(), 0);

        // After reset, can add new data
        let keys2 = MxArray::zeros(&[2, 8, 5, 32], None).unwrap();
        let values2 = MxArray::zeros(&[2, 8, 5, 32], None).unwrap();
        let (result_k, _) = cache.update_and_fetch(&keys2, &values2).unwrap();

        assert_eq!(cache.get_offset(), 5);
        assert_shape(&result_k, &[2, 8, 5, 32]);
    }

    #[test]
    fn test_trim() {
        let mut cache = KVCache::new();

        let keys = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
        let values = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
        cache.update_and_fetch(&keys, &values).unwrap();
        assert_eq!(cache.get_offset(), 10);

        // Trim to 5
        cache.trim(5);
        assert_eq!(cache.get_offset(), 5);

        // Add more tokens after trim
        let keys2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
        let values2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
        let (result_k, _) = cache.update_and_fetch(&keys2, &values2).unwrap();

        assert_eq!(cache.get_offset(), 8);
        assert_shape(&result_k, &[1, 2, 8, 8]);
    }

    #[test]
    fn test_trim_negative() {
        let mut cache = KVCache::new();

        let keys = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
        let values = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
        cache.update_and_fetch(&keys, &values).unwrap();

        // Trim with negative value should reset to 0
        cache.trim(-5);
        assert_eq!(cache.get_offset(), 0);
    }

    #[test]
    fn test_trim_larger_than_offset() {
        let mut cache = KVCache::new();

        let keys = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
        let values = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
        cache.update_and_fetch(&keys, &values).unwrap();

        // Trim to larger than offset should do nothing
        cache.trim(100);
        assert_eq!(cache.get_offset(), 10);
    }

    #[test]
    fn test_data_integrity() {
        let mut cache = KVCache::new();

        let keys1 = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]).unwrap();
        let values1 = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 4, 1]).unwrap();

        let (result_k, result_v) = cache.update_and_fetch(&keys1, &values1).unwrap();
        result_k.eval();
        result_v.eval();
        let keys1_data = result_k.to_float32().unwrap().to_vec();
        let values1_data = result_v.to_float32().unwrap().to_vec();

        assert_eq!(keys1_data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(values1_data, vec![10.0, 20.0, 30.0, 40.0]);

        let keys2 = MxArray::from_float32(&[5.0, 6.0], &[1, 1, 2, 1]).unwrap();
        let values2 = MxArray::from_float32(&[50.0, 60.0], &[1, 1, 2, 1]).unwrap();

        let (result_k2, result_v2) = cache.update_and_fetch(&keys2, &values2).unwrap();
        result_k2.eval();
        result_v2.eval();
        let keys2_data = result_k2.to_float32().unwrap().to_vec();
        let values2_data = result_v2.to_float32().unwrap().to_vec();

        assert_eq!(keys2_data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(values2_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    }

    #[test]
    fn test_batch_size_greater_than_one() {
        let mut cache = KVCache::new();

        let keys = MxArray::zeros(&[4, 2, 8, 16], None).unwrap();
        let values = MxArray::zeros(&[4, 2, 8, 16], None).unwrap();
        let (result_k, result_v) = cache.update_and_fetch(&keys, &values).unwrap();

        assert_eq!(cache.get_offset(), 8);
        assert_shape(&result_k, &[4, 2, 8, 16]);
        assert_shape(&result_v, &[4, 2, 8, 16]);
    }

    fn rows(n: i64, seed: f64) -> (MxArray, MxArray) {
        let k = MxArray::random_normal(&[1, 2, n, 8], seed, 1.0, None).unwrap();
        let v = MxArray::random_normal(&[1, 2, n, 8], -seed, 1.0, None).unwrap();
        (k, v)
    }

    fn bits(arr: &MxArray) -> (Vec<i64>, Vec<u32>) {
        arr.eval();
        (
            arr.shape().unwrap().to_vec(),
            arr.to_float32()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect(),
        )
    }

    #[test]
    fn reserve_before_first_append_allocates_reserved_rows_once() {
        let mut cache = KVCache::new();
        cache.reserve(600).unwrap();
        assert_eq!(
            cache.capacity().unwrap(),
            0,
            "reserve on an empty cache is lazy"
        );
        let (k, v) = rows(4, 0.5);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(cache.capacity().unwrap(), 768);
        assert_eq!(cache.get_offset(), 4);
        while cache.get_offset() < 600 {
            let (k, v) = rows(8, 0.25);
            cache.update_and_fetch(&k, &v).unwrap();
            assert_eq!(cache.capacity().unwrap(), 768);
        }
    }

    #[test]
    fn reserve_after_append_copies_prefix_once_and_is_bit_identical() {
        let mut plain = KVCache::new();
        let mut reserved = KVCache::new();
        let (k, v) = rows(300, 1.0);
        plain.update_and_fetch(&k, &v).unwrap();
        reserved.update_and_fetch(&k, &v).unwrap();
        reserved.reserve(2000).unwrap();
        assert_eq!(reserved.capacity().unwrap(), 2048);
        assert_eq!(reserved.get_offset(), 300);

        let mut plain_capacities = vec![plain.capacity().unwrap()];
        for (cycle, keep) in [8, 1, 5, 8, 3, 8, 2, 7]
            .iter()
            .cycle()
            .take(200)
            .enumerate()
        {
            let (k, v) = rows(8, cycle as f64 * 0.01);
            let base = plain.get_offset();
            let (pk, pv) = plain.update_and_fetch(&k, &v).unwrap();
            let (rk, rv) = reserved.update_and_fetch(&k, &v).unwrap();
            assert_eq!(bits(&pk), bits(&rk), "keys cycle={cycle}");
            assert_eq!(bits(&pv), bits(&rv), "values cycle={cycle}");
            plain.trim(base + keep);
            reserved.trim(base + keep);
            assert_eq!(reserved.capacity().unwrap(), 2048, "cycle={cycle}");
            plain_capacities.push(plain.capacity().unwrap());
        }
        assert!(
            reserved.get_offset() > 300 + 4 * 256,
            "the trace must cross four 256-row boundaries"
        );
        plain_capacities.dedup();
        assert!(
            plain_capacities.len() >= 5,
            "the unreserved twin must grow at every boundary: {plain_capacities:?}"
        );
    }

    #[test]
    fn reserve_is_noop_when_capacity_suffices() {
        let mut cache = KVCache::new();
        let (k, v) = rows(300, 1.0);
        cache.update_and_fetch(&k, &v).unwrap();
        let before = cache.keys_ref().unwrap().clone();
        cache.reserve(512).unwrap();
        cache.reserve(400).unwrap();
        assert_eq!(cache.capacity().unwrap(), 512);
        assert_eq!(bits(cache.keys_ref().unwrap()), bits(&before));
    }

    #[test]
    fn reserve_nonpositive_is_noop() {
        let mut cache = KVCache::new();
        cache.reserve(0).unwrap();
        cache.reserve(-5).unwrap();
        let (k, v) = rows(4, 1.0);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(cache.capacity().unwrap(), 256);
        assert!(
            cache.reserve(i32::MAX as i64).is_err(),
            "rounding past i32 must fail"
        );
    }

    #[test]
    fn reset_clears_pending_rows() {
        let mut cache = KVCache::new();
        cache.reserve(4096).unwrap();
        cache.reset();
        let (k, v) = rows(300, 1.0);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(cache.capacity().unwrap(), 512);
    }

    /// BF16 `[1, H, n, 256]` rows for the int8 tests (the int8 format is
    /// defined at D = 256).
    fn rows256(heads: i64, n: i64, seed: f64) -> (MxArray, MxArray) {
        let k =
            MxArray::random_normal(&[1, heads, n, 256], seed, 1.0, Some(DType::BFloat16)).unwrap();
        let v =
            MxArray::random_normal(&[1, heads, n, 256], -seed, 1.0, Some(DType::BFloat16)).unwrap();
        (k, v)
    }

    fn metal() -> bool {
        unsafe { mlx_sys::mlx_metal_is_available() }
    }

    /// Quantize -> dequantize keeps every element within half a quantization
    /// step of its row (`max|x| / 127 / 2`, plus the BF16 rounding of the
    /// dequantized value), and every row's scale is `max|x| / 127`.
    #[test]
    fn int8_round_trip_error_is_bounded_by_the_row_step() {
        if !metal() {
            return;
        }
        let (k, v) = rows256(4, 40, 3.0);
        let quantized = Int8KvRows::quantize(&k, &v).unwrap();
        assert_eq!(quantized.keys.dtype().unwrap(), DType::Int8);
        assert_eq!(quantized.key_scales.dtype().unwrap(), DType::Float32);
        assert_eq!(
            quantized.key_scales.shape().unwrap().to_vec(),
            vec![1, 4, 40]
        );
        let (dk, dv) = quantized.dequantize().unwrap();
        for (orig, deq, scales) in [
            (&k, &dk, &quantized.key_scales),
            (&v, &dv, &quantized.value_scales),
        ] {
            let x = orig.to_float32().unwrap();
            let y = deq.to_float32().unwrap();
            let s = scales.to_float32().unwrap();
            let mut worst_ratio = 0f32;
            for row in 0..(4 * 40) {
                let xs = &x[row * 256..(row + 1) * 256];
                let ys = &y[row * 256..(row + 1) * 256];
                let max = xs.iter().fold(0f32, |m, a| m.max(a.abs()));
                let scale = s[row];
                assert!(
                    (scale - max / 127.0).abs() <= max / 127.0 * 1e-6 + 1e-12,
                    "row {row}: scale {scale} != max/127 {}",
                    max / 127.0
                );
                // Half a step plus the BF16 rounding of the dequantized value
                // (|y| <= max, so <= max * 2^-8).
                let bound = scale / 2.0 + max / 256.0;
                for (a, b) in xs.iter().zip(ys) {
                    let diff = (a - b).abs();
                    assert!(
                        diff <= bound + 1e-6,
                        "row {row}: |{a} - {b}| = {diff} > {bound}"
                    );
                    worst_ratio = worst_ratio.max(diff / bound.max(1e-12));
                }
            }
            assert!(worst_ratio > 0.0, "the data must exercise the rounding");
        }
    }

    /// The Metal quantizer and the MLX-op reference produce identical int8
    /// rows and scales.
    #[test]
    fn int8_quantizer_matches_its_mlx_op_reference() {
        if !metal() {
            return;
        }
        let (k, _) = rows256(4, 37, 11.0);
        // A row of zeros quantizes to zeros with scale 0.
        let zeros = MxArray::zeros(&[1, 4, 1, 256], Some(DType::BFloat16)).unwrap();
        let k = MxArray::concatenate(&k, &zeros, 2).unwrap();
        let (q, s) = crate::array::kv_int8::quantize_kv_rows(&k).unwrap();
        let (rq, rs) = crate::array::kv_int8::quantize_kv_rows_reference(&k).unwrap();
        assert_eq!(q.to_int8().unwrap(), rq.to_int8().unwrap());
        assert_eq!(bits(&s), bits(&rs));
        let s = s.to_float32().unwrap();
        for head in 0..4 {
            assert_eq!(s[head * 38 + 37], 0.0, "zero row scale");
        }
        let q = q.to_int8().unwrap();
        assert!(q.iter().all(|&x| (-127..=127).contains(&x)));
        assert!(
            q.iter().any(|&x| x == 127 || x == -127),
            "every row hits its max"
        );
    }

    #[test]
    fn kv_format_parses_its_two_names() {
        assert_eq!(KvFormat::parse(None), Ok(KvFormat::Bf16));
        assert_eq!(KvFormat::parse(Some("")), Ok(KvFormat::Bf16));
        assert_eq!(KvFormat::parse(Some("bf16")), Ok(KvFormat::Bf16));
        assert_eq!(KvFormat::parse(Some(" INT8 ")), Ok(KvFormat::Int8));
        assert!(KvFormat::parse(Some("fp8")).is_err());
        assert_eq!(KvFormat::Bf16.row_bytes(256, 2), 512);
        assert_eq!(KvFormat::Int8.row_bytes(256, 2), 260);
    }

    #[test]
    fn unreserved_growth_is_unchanged() {
        let mut cache = KVCache::new();
        let (k, v) = rows(300, 1.0);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(cache.capacity().unwrap(), 512);
        cache.trim(257);
        let (k, v) = rows(300, 2.0);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(cache.capacity().unwrap(), 257 + 2 * 256);
        cache.trim(512);
        let (k, v) = rows(300, 3.0);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(
            cache.capacity().unwrap(),
            769 + 2 * 256,
            "a step-aligned frontier keeps the whole old buffer"
        );
    }

    #[test]
    fn compact_tree_rows_fast_path_and_non_contiguous_branch() {
        let (b, h, d) = (1i64, 4i64, 256i64);
        let prefix_len = 6i64;
        let tree_len = 12i64;
        let prefix_k = rand_bf16(&[b, h, prefix_len, d]);
        let prefix_v = rand_bf16(&[b, h, prefix_len, d]);
        let tree_k = rand_bf16(&[b, h, tree_len, d]);
        let tree_v = rand_bf16(&[b, h, tree_len, d]);

        // 1. Contiguous prefix fast path.
        let mut fast = KVCache::new();
        fast.update_and_fetch(&prefix_k, &prefix_v).unwrap();
        let base = fast.get_offset();
        fast.update_and_fetch(&tree_k, &tree_v).unwrap();
        fast.compact_tree_rows(base, &[0, 1, 2], true).unwrap();
        assert_eq!(fast.get_offset(), base + 3);
        let want_k_fast =
            MxArray::concatenate(&prefix_k, &tree_k.slice_axis(2, 0, 3).unwrap(), 2).unwrap();
        let want_v_fast =
            MxArray::concatenate(&prefix_v, &tree_v.slice_axis(2, 0, 3).unwrap(), 2).unwrap();
        assert!(bits_equal(
            &fast
                .keys_ref()
                .unwrap()
                .slice_axis(2, 0, base as i64 + 3)
                .unwrap(),
            &want_k_fast
        ));
        assert!(bits_equal(
            &fast
                .values_ref()
                .unwrap()
                .slice_axis(2, 0, base as i64 + 3)
                .unwrap(),
            &want_v_fast
        ));

        // 2. Non-contiguous accepted tree branch [0, 4, 7, 11].
        let mut branch = KVCache::new();
        branch.update_and_fetch(&prefix_k, &prefix_v).unwrap();
        let base = branch.get_offset();
        branch.update_and_fetch(&tree_k, &tree_v).unwrap();
        let accepted = [0usize, 4, 7, 11];
        branch.compact_tree_rows(base, &accepted, false).unwrap();
        assert_eq!(branch.get_offset(), base + accepted.len() as i32);

        let idx = MxArray::from_int32(&[0, 4, 7, 11], &[4]).unwrap();
        let want_k = MxArray::concatenate(&prefix_k, &tree_k.take(&idx, 2).unwrap(), 2).unwrap();
        let want_v = MxArray::concatenate(&prefix_v, &tree_v.take(&idx, 2).unwrap(), 2).unwrap();
        let got_k = branch
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, branch.get_offset() as i64)
            .unwrap();
        let got_v = branch
            .values_ref()
            .unwrap()
            .slice_axis(2, 0, branch.get_offset() as i64)
            .unwrap();
        assert!(bits_equal(&got_k, &want_k), "compacted K rows mismatch");
        assert!(bits_equal(&got_v, &want_v), "compacted V rows mismatch");

        // 3. Validation guards.
        assert!(branch.compact_tree_rows(-1, &[0], true).is_err());
        assert!(branch.compact_tree_rows(base, &[0, 2], true).is_err());
        assert!(branch.compact_tree_rows(base, &[0, 16], false).is_err());
        assert!(branch.compact_tree_rows(base, &[0, 10], false).is_err());
    }

    #[test]
    fn qk_norm_rope_update_and_fetch_tree_matches_per_depth_rope() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        use crate::nn::{RMSNorm, RoPE};
        let (b, t, hq, hkv, d) = (1i64, 8i64, 24i64, 4i64, 256i64);
        let prefix_len = 5i64;
        let depths_host = [0i32, 1, 2, 1, 2, 3, 2, 3];
        let depths = MxArray::from_int32(&depths_host, &[t]).unwrap();

        let prefix_k = rand_bf16(&[b, hkv, prefix_len, d]);
        let prefix_v = rand_bf16(&[b, hkv, prefix_len, d]);
        let q_in = rand_bf16(&[b, t, hq, d]);
        let k_in = rand_bf16(&[b, t, hkv, d]);
        let v_in = rand_bf16(&[b, t, hkv, d]);
        let qw = rand_bf16(&[d]);
        let kw = rand_bf16(&[d]);
        let eps = 1e-6f32;
        let rope_dims = 64i32;
        let rope_base = 10_000_000.0f32;

        let mut fused = KVCache::new();
        fused.update_and_fetch(&prefix_k, &prefix_v).unwrap();
        let (q_got, k_got, v_got) = fused
            .qk_norm_rope_update_and_fetch_tree(
                &q_in, &k_in, &v_in, &qw, &kw, &depths, eps, rope_dims, rope_base, 1.0, false,
            )
            .unwrap()
            .expect("CUDA tree QK-norm/RoPE/KV-store must accept Qwen3.8 geometry");
        assert_eq!(fused.get_offset(), (prefix_len + t) as i32);

        let mut q_norm = RMSNorm::new(d as u32, Some(f64::from(eps))).unwrap();
        q_norm.set_weight(&qw).unwrap();
        let mut k_norm = RMSNorm::new(d as u32, Some(f64::from(eps))).unwrap();
        k_norm.set_weight(&kw).unwrap();
        let rope = RoPE::new(
            rope_dims,
            Some(false),
            Some(f64::from(rope_base)),
            Some(1.0),
        );
        let pos_offsets: Vec<i32> = depths_host
            .iter()
            .map(|&dp| dp + prefix_len as i32)
            .collect();
        let pos_arr = MxArray::from_int32(&pos_offsets, &[t]).unwrap();
        let q_ref = rope
            .forward_with_offsets(
                &q_norm
                    .forward(&q_in)
                    .unwrap()
                    .reshape(&[t, hq, 1, d])
                    .unwrap(),
                &pos_arr,
            )
            .unwrap()
            .reshape(&[1, t, hq, d])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let k_ref_new = rope
            .forward_with_offsets(
                &k_norm
                    .forward(&k_in)
                    .unwrap()
                    .reshape(&[t, hkv, 1, d])
                    .unwrap(),
                &pos_arr,
            )
            .unwrap()
            .reshape(&[1, t, hkv, d])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let v_ref_new = v_in.transpose(Some(&[0, 2, 1, 3])).unwrap();
        let mut reference = KVCache::new();
        reference.update_and_fetch(&prefix_k, &prefix_v).unwrap();
        let (k_ref, v_ref) = reference.update_and_fetch(&k_ref_new, &v_ref_new).unwrap();

        let max_diff = |a: &MxArray, b: &MxArray| -> f32 {
            let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
            let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
            af.iter()
                .zip(bf.iter())
                .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
        };
        assert!(max_diff(&q_got, &q_ref) <= 2e-2, "tree Q mismatch");
        assert!(max_diff(&k_got, &k_ref) <= 2e-2, "tree K mismatch");
        assert!(bits_equal(&v_got, &v_ref), "tree V mismatch");
    }

    #[test]
    fn select_batch_rows_preserves_capacity_offset_and_unaliased_storage() -> Result<()> {
        // Empty cache accepts valid 1D indices as a no-op and rejects invalid shapes.
        let mut empty = KVCache::new();
        let valid_idx = MxArray::from_int32(&[0], &[1])?;
        empty.select_batch_rows(&valid_idx)?;
        assert!(empty.keys_ref().is_none());
        assert_eq!(empty.get_offset(), 0);

        let empty_idx = MxArray::from_int32(&[], &[0])?;
        assert!(empty.select_batch_rows(&empty_idx).is_err());
        let rank2_idx = MxArray::from_int32(&[0, 1], &[1, 2])?;
        assert!(empty.select_batch_rows(&rank2_idx).is_err());

        // Populate B=3, Hkv=2, T=5, D=4 cache (allocated capacity = 256).
        let total = 3 * 2 * 5 * 4;
        let k_vals: Vec<f32> = (0..total).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let v_vals: Vec<f32> = (0..total).map(|i| -((i as f32) * 0.5 + 2.0)).collect();
        let k_in = MxArray::from_float32(&k_vals, &[3, 2, 5, 4])?;
        let v_in = MxArray::from_float32(&v_vals, &[3, 2, 5, 4])?;

        let mut cache = KVCache::new();
        cache.update_and_fetch(&k_in, &v_in)?;
        let cap_before = cache.capacity()?;
        assert_eq!(cap_before, 256);
        assert_eq!(cache.get_offset(), 5);

        // Retain original handles to confirm subsequent in-place updates do not alias them.
        let orig_k = cache
            .keys_ref()
            .ok_or_else(|| Error::from_reason("missing keys before select"))?
            .clone();
        let orig_v = cache
            .values_ref()
            .ok_or_else(|| Error::from_reason("missing values before select"))?
            .clone();

        // Compact to rows [2, 0] -> batch 2, preserving full capacity and offset.
        let idx = MxArray::from_int32(&[2, 0], &[2])?;
        cache.select_batch_rows(&idx)?;
        assert_eq!(cache.get_offset(), 5);
        assert_eq!(cache.capacity()?, cap_before);

        let got_k = cache
            .keys_ref()
            .ok_or_else(|| Error::from_reason("missing keys after select"))?;
        let got_v = cache
            .values_ref()
            .ok_or_else(|| Error::from_reason("missing values after select"))?;
        assert_eq!(got_k.shape()?.as_ref(), [2, 2, cap_before, 4]);
        assert_eq!(got_v.shape()?.as_ref(), [2, 2, cap_before, 4]);

        let expected_k = k_in.take(&idx, 0)?.to_float32()?;
        let expected_v = v_in.take(&idx, 0)?.to_float32()?;
        assert_eq!(
            got_k.slice_axis(2, 0, 5)?.to_float32()?.as_ref(),
            expected_k.as_ref()
        );
        assert_eq!(
            got_v.slice_axis(2, 0, 5)?.to_float32()?.as_ref(),
            expected_v.as_ref()
        );

        // Subsequent in-place append must succeed without growing and without mutating `orig_k/v`.
        let step_k = MxArray::from_float32(&[99.0f32; 2 * 2 * 4], &[2, 2, 1, 4])?;
        let step_v = MxArray::from_float32(&[-99.0f32; 2 * 2 * 4], &[2, 2, 1, 4])?;
        cache.update_and_fetch(&step_k, &step_v)?;
        assert_eq!(cache.get_offset(), 6);
        assert_eq!(cache.capacity()?, cap_before);
        assert_eq!(
            orig_k.slice_axis(2, 5, 6)?.to_float32()?.as_ref(),
            [0.0f32; 3 * 2 * 4]
        );
        assert_eq!(
            orig_v.slice_axis(2, 5, 6)?.to_float32()?.as_ref(),
            [0.0f32; 3 * 2 * 4]
        );
        Ok(())
    }

    #[test]
    fn retain_recent_compact_and_fork_with_extra_capacity() -> Result<()> {
        let (b, h, d) = (1i64, 4i64, 8i64);
        let total_rows = 12i64;
        let k_vals: Vec<f32> = (0..(b * h * total_rows * d))
            .map(|i| (i as f32) * 0.125 + 1.0)
            .collect();
        let v_vals: Vec<f32> = (0..(b * h * total_rows * d))
            .map(|i| -((i as f32) * 0.25 + 0.5))
            .collect();
        let k_in = MxArray::from_float32(&k_vals, &[b, h, total_rows, d])?;
        let v_in = MxArray::from_float32(&v_vals, &[b, h, total_rows, d])?;

        // Default step = 256: retain_recent(5) keeps 5 live rows inside a 5 + 256 = 261 buffer.
        let mut cache = KVCache::new();
        cache.update_and_fetch(&k_in, &v_in)?;
        cache.retain_recent(5)?;
        assert_eq!(cache.get_offset(), 5);
        assert_eq!(cache.capacity()?, 5 + 256);

        let expected_k = k_in.slice_axis(2, total_rows - 5, total_rows)?;
        let expected_v = v_in.slice_axis(2, total_rows - 5, total_rows)?;

        // Compact shrinks capacity and nbytes to the 5 live rows in owned storage.
        cache.compact()?;
        let ck = cache.keys_ref().expect("keys after compact");
        let cv = cache.values_ref().expect("values after compact");
        MxArray::eval_arrays(&[ck, cv])?;
        let expected_bytes = (b * h * 5 * d) as usize * DType::Float32.byte_size();
        assert_eq!(cache.get_offset(), 5);
        assert_eq!(cache.capacity()?, 5);
        assert_eq!(ck.nbytes(), expected_bytes);
        assert_eq!(cv.nbytes(), expected_bytes);
        assert!(bits_equal(ck, &expected_k));
        assert!(bits_equal(cv, &expected_v));

        // Idempotent when already compact.
        cache.compact()?;
        assert_eq!(cache.capacity()?, 5);

        // Fork with extra capacity allocates [B, H, offset + extra, D] in one pass
        // so subsequent appends fit in place without growing or mutating the snapshot.
        let mut forked = cache.fork_with_extra_capacity(16)?;
        assert_eq!(forked.get_offset(), 5);
        assert_eq!(forked.capacity()?, 21);
        assert!(bits_equal(
            &forked.keys_ref().unwrap().slice_axis(2, 0, 5)?,
            &expected_k
        ));
        assert!(bits_equal(
            &forked.values_ref().unwrap().slice_axis(2, 0, 5)?,
            &expected_v
        ));

        let step_k =
            MxArray::from_float32(&vec![77.0f32; (b * h * 2 * d) as usize], &[b, h, 2, d])?;
        let step_v =
            MxArray::from_float32(&vec![-77.0f32; (b * h * 2 * d) as usize], &[b, h, 2, d])?;
        forked.update_and_fetch(&step_k, &step_v)?;
        assert_eq!(forked.get_offset(), 7);
        assert_eq!(
            forked.capacity()?,
            21,
            "append within extra capacity must not reallocate"
        );
        // Snapshot remains untouched and still compact.
        assert_eq!(cache.get_offset(), 5);
        assert_eq!(cache.capacity()?, 5);
        assert!(bits_equal(cache.keys_ref().unwrap(), &expected_k));
        assert!(bits_equal(cache.values_ref().unwrap(), &expected_v));

        // Compacting a reset (offset == 0) cache releases its buffers.
        forked.reset_keep_capacity();
        assert_eq!(forked.get_offset(), 0);
        assert!(forked.keys_ref().is_some());
        forked.compact()?;
        assert!(forked.keys_ref().is_none());
        assert!(forked.values_ref().is_none());
        assert_eq!(forked.capacity()?, 0);
        Ok(())
    }
}
