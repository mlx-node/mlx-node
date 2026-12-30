use super::*;

pub struct AttentionProjections {
    pub(super) qg: MxArray,
    pub(super) k: MxArray,
    pub(super) v: MxArray,
    pub iq: MxArray,
    pub ik: MxArray,
}

pub(super) struct GdnProjections {
    pub(super) qkv: MxArray,
    pub(super) z: MxArray,
    pub(super) a: MxArray,
    pub(super) b: MxArray,
}
impl GdnProjections {
    pub(super) fn row(&self, row: usize) -> Result<Self> {
        let slice = |a: &MxArray| a.slice_axis(1, row as i64, row as i64 + 1);
        Ok(Self {
            qkv: slice(&self.qkv)?,
            z: slice(&self.z)?,
            a: slice(&self.a)?,
            b: slice(&self.b)?,
        })
    }

    pub(super) fn slice_rows(&self, lo: usize, hi: usize) -> Result<Self> {
        let slice = |a: &MxArray| a.slice_axis(1, lo as i64, hi as i64);
        Ok(Self {
            qkv: slice(&self.qkv)?,
            z: slice(&self.z)?,
            a: slice(&self.a)?,
            b: slice(&self.b)?,
        })
    }
}
impl AttentionProjections {
    pub fn row(&self, row: usize) -> Result<Self> {
        let slice = |a: &MxArray| a.slice_axis(1, row as i64, row as i64 + 1);
        let iq = if self.iq.shape_at(2)? == 0 {
            MxArray::zeros(&[1, 1, 0], Some(self.iq.dtype()?))?
        } else {
            slice(&self.iq)?
        };
        Ok(Self {
            qg: slice(&self.qg)?,
            k: slice(&self.k)?,
            v: slice(&self.v)?,
            iq,
            ik: slice(&self.ik)?,
        })
    }
}

const DRAFT_HISTORY_STEP: usize = 256;
const DRAFT_HEAD_ROWS: usize = 3;
/// Preallocation growth quantum (tokens) for non-paged flat BF16 KV buffers.
const FLAT_KV_STEP: usize = 256;
/// Preallocation growth quantum (blocks) for non-paged flat indexer keys.
const FLAT_INDEX_STEP: usize = 64;

impl LayerCache {
    pub(super) fn index_block_count(&self) -> Result<usize> {
        if let Some(blocks) = self.flat_index_blocks {
            return Ok(blocks);
        }
        match &self.index_keys {
            Some(keys) => Ok(keys.shape_at(0)? as usize),
            None => Ok(self.index_blocks),
        }
    }
    /// Active `[blocks, indexer_head_dim]` view of non-paged `index_keys`.
    pub fn active_index_keys(&self) -> Result<Option<MxArray>> {
        let Some(keys) = &self.index_keys else {
            return Ok(None);
        };
        if let Some(blocks) = self.flat_index_blocks {
            if blocks == 0 {
                return Ok(None);
            }
            return Ok(Some(keys.slice_axis(0, 0, blocks as i64)?));
        }
        Ok(Some(keys.clone()))
    }
    /// Append complete indexer block keys (`[n, indexer_head_dim]`) into a
    /// preallocated growable buffer via `slice_assign_axis_inplace`, avoiding
    /// O(T^2) concatenations during decode. Returns the backing buffer.
    pub(super) fn append_index_keys(&mut self, keys: MxArray) -> Result<&MxArray> {
        let rows = self.index_block_count()?;
        let add = keys.shape_at(0)? as usize;
        let end = rows + add;
        let capacity = match &self.index_keys {
            Some(existing) => existing.shape_at(0)? as usize,
            None => 0,
        };
        if end > capacity {
            let target = end.next_multiple_of(FLAT_INDEX_STEP);
            let dim = keys.shape_at(1)?;
            let fresh = MxArray::zeros(&[(target - rows) as i64, dim], Some(keys.dtype()?))?;
            let grown = match &self.index_keys {
                Some(old) if rows > 0 => {
                    MxArray::concatenate(&old.slice_axis(0, 0, rows as i64)?, &fresh, 0)?
                }
                _ => fresh,
            };
            self.index_keys = Some(grown);
        }
        let buf = self
            .index_keys
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 flat indexer cache lost its buffer"))?;
        if let Some(updated) = crate::kernels::kv::store_rows_2d(buf, &keys, rows as i32)? {
            *buf = updated;
        } else {
            // Fresh handle so `slice_assign_axis_inplace` never mutates a sibling
            // `LayerCache` clone's shared `Arc<MxHandle>` descriptor.
            let mut owned = buf.reshape(&[buf.shape_at(0)?, buf.shape_at(1)?])?;
            owned.slice_assign_axis_inplace(0, rows as i64, end as i64, &keys)?;
            *buf = owned;
        }
        self.flat_index_blocks = Some(end);
        Ok(buf)
    }
    /// Active token rows stored in non-paged flat `keys`/`values`.
    pub fn flat_kv_len(&self) -> Result<usize> {
        if let Some(rows) = self.flat_kv_rows {
            return Ok(rows);
        }
        match &self.keys {
            Some(keys) => Ok(keys.shape_at(2)? as usize),
            None => Ok(0),
        }
    }
    /// Append `k`/`v` (`[1, kv_heads, t, head_dim]`) into preallocated growable
    /// flat buffers via `slice_assign_axis_inplace` (zero O(T^2) concat copies).
    /// Returns active `[1, kv_heads, end, head_dim]` views.
    pub(in super::super) fn append_flat_kv(
        &mut self,
        k: &MxArray,
        v: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let rows = self.flat_kv_len()?;
        let add = k.shape_at(2)? as usize;
        let end = rows + add;
        let capacity = match &self.keys {
            Some(keys) => keys.shape_at(2)? as usize,
            None => 0,
        };
        if end > capacity {
            let target = end.next_multiple_of(FLAT_KV_STEP);
            let grow = |old: &Option<MxArray>, update: &MxArray| -> Result<MxArray> {
                let shape = [
                    update.shape_at(0)?,
                    update.shape_at(1)?,
                    (target - rows) as i64,
                    update.shape_at(3)?,
                ];
                let fresh = MxArray::zeros(&shape, Some(update.dtype()?))?;
                match old {
                    Some(old) if rows > 0 => {
                        MxArray::concatenate(&old.slice_axis(2, 0, rows as i64)?, &fresh, 2)
                    }
                    _ => Ok(fresh),
                }
            };
            self.keys = Some(grow(&self.keys, k)?);
            self.values = Some(grow(&self.values, v)?);
        }
        let (Some(keys), Some(values)) = (self.keys.as_mut(), self.values.as_mut()) else {
            return Err(Error::from_reason("Qwen4 flat KV cache lost its buffer"));
        };
        keys.slice_assign_axis_inplace(2, rows as i64, end as i64, k)?;
        values.slice_assign_axis_inplace(2, rows as i64, end as i64, v)?;
        self.flat_kv_rows = Some(end);
        Ok((
            keys.slice_axis(2, 0, end as i64)?,
            values.slice_axis(2, 0, end as i64)?,
        ))
    }
    /// Ensure preallocated non-paged flat KV buffers have capacity for `add`
    /// more tokens without mutating `flat_kv_rows` yet. Returns
    /// `(offset, keys_buf, values_buf)` for fused in-place CUDA KV store.
    pub(in super::super) fn ensure_flat_kv_capacity(
        &mut self,
        kv_heads: i64,
        head_dim: i64,
        add: usize,
        dtype: DType,
    ) -> Result<(usize, MxArray, MxArray)> {
        let rows = self.flat_kv_len()?;
        let end = rows + add;
        let capacity = match &self.keys {
            Some(keys) => keys.shape_at(2)? as usize,
            None => 0,
        };
        if end > capacity {
            let target = end.next_multiple_of(FLAT_KV_STEP);
            let grow = |old: &Option<MxArray>| -> Result<MxArray> {
                let fresh = MxArray::zeros(
                    &[1, kv_heads, (target - rows) as i64, head_dim],
                    Some(dtype),
                )?;
                match old {
                    Some(old) if rows > 0 => {
                        MxArray::concatenate(&old.slice_axis(2, 0, rows as i64)?, &fresh, 2)
                    }
                    _ => Ok(fresh),
                }
            };
            self.keys = Some(grow(&self.keys)?);
            self.values = Some(grow(&self.values)?);
            // Keep `flat_kv_len()` anchored at `rows` (critical when pre-reserving
            // at `rows == 0` before chunk 0, otherwise `flat_kv_len()` would see
            // `flat_kv_rows == None` and return the allocated capacity!).
            self.flat_kv_rows = Some(rows);
        }
        let (Some(keys), Some(values)) = (&self.keys, &self.values) else {
            return Err(Error::from_reason("Qwen4 flat KV cache lost its buffer"));
        };
        Ok((rows, keys.clone(), values.clone()))
    }
    /// Ensure preallocated non-paged flat `index_keys` has capacity for
    /// `add_blocks` more indexer blocks without advancing `flat_index_blocks`.
    /// Returns the newly allocated buffer if growth occurred.
    pub(in super::super) fn ensure_flat_index_capacity(
        &mut self,
        dim: i64,
        add_blocks: usize,
        dtype: DType,
    ) -> Result<Option<MxArray>> {
        let rows = self.index_block_count()?;
        let end = rows + add_blocks;
        let capacity = match &self.index_keys {
            Some(existing) => existing.shape_at(0)? as usize,
            None => 0,
        };
        if end <= capacity {
            return Ok(None);
        }
        let target = end.next_multiple_of(FLAT_INDEX_STEP);
        let fresh = MxArray::zeros(&[(target - rows) as i64, dim], Some(dtype))?;
        let grown = match &self.index_keys {
            Some(old) if rows > 0 => {
                MxArray::concatenate(&old.slice_axis(0, 0, rows as i64)?, &fresh, 0)?
            }
            _ => fresh,
        };
        self.index_keys = Some(grown.clone());
        self.flat_index_blocks = Some(rows);
        Ok(Some(grown))
    }
    /// Trim non-paged flat KV / indexer cursors back to `rows` tokens (keeping
    /// preallocated storage intact for subsequent decode or speculative verify).
    #[allow(dead_code)]
    pub(in super::super) fn trim_flat(&mut self, rows: usize, compress_ratio: usize) {
        if let Some(cur) = self.flat_kv_rows {
            self.flat_kv_rows = Some(cur.min(rows));
        }
        if let Some(cur) = self.flat_index_blocks {
            let keep_blocks = rows / compress_ratio.max(1);
            self.flat_index_blocks = Some(cur.min(keep_blocks));
        }
        self.index_tail.clear();
    }
    /// Write draft K/V rows after this cache's rows. A buffer too small for
    /// them is replaced in this cache only: other holders keep reading theirs.
    pub fn append_draft_kv(&mut self, k: &MxArray, v: &MxArray) -> Result<(MxArray, MxArray)> {
        let rows = self.draft_rows.unwrap_or(0);
        let end = rows + k.shape_at(2)? as usize;
        let capacity = match &self.keys {
            Some(keys) => keys.shape_at(2)? as usize,
            None => 0,
        };
        if end > capacity {
            let target = (end + DRAFT_HEAD_ROWS).next_multiple_of(DRAFT_HISTORY_STEP);
            let grow = |old: &Option<MxArray>, update: &MxArray| -> Result<MxArray> {
                let shape = [
                    update.shape_at(0)?,
                    update.shape_at(1)?,
                    (target - rows) as i64,
                    update.shape_at(3)?,
                ];
                let fresh = MxArray::zeros(&shape, Some(update.dtype()?))?;
                match old {
                    Some(old) if rows > 0 => {
                        MxArray::concatenate(&old.slice_axis(2, 0, rows as i64)?, &fresh, 2)
                    }
                    _ => Ok(fresh),
                }
            };
            self.keys = Some(grow(&self.keys, k)?);
            self.values = Some(grow(&self.values, v)?);
        }
        let (Some(keys), Some(values)) = (self.keys.as_mut(), self.values.as_mut()) else {
            return Err(Error::from_reason(
                "Qwen4 MTP draft history lost its buffer",
            ));
        };
        // On Metal/CUDA, `store_kv_pair` writes only `[rows..end)` in place via
        // `copy_shared_buffer` and returns new alias handles — eliminating both
        // full-KV COW copies when prior CBs are retiring and shared-`Arc<MxHandle>`
        // descriptor overwrites across `LayerCache` clones.
        if let Some((new_k, new_v)) =
            crate::kernels::kv::store_kv_pair(keys, values, k, v, rows as i32)?
        {
            *keys = new_k;
            *values = new_v;
        } else {
            // CPU fallback: build fresh handles so `slice_assign_axis_inplace`
            // never overwrites another `LayerCache` clone's `Arc<MxHandle>`.
            let k_shape = [
                keys.shape_at(0)?,
                keys.shape_at(1)?,
                keys.shape_at(2)?,
                keys.shape_at(3)?,
            ];
            let v_shape = [
                values.shape_at(0)?,
                values.shape_at(1)?,
                values.shape_at(2)?,
                values.shape_at(3)?,
            ];
            let mut owned_k = keys.reshape(&k_shape)?;
            let mut owned_v = values.reshape(&v_shape)?;
            owned_k.slice_assign_axis_inplace(2, rows as i64, end as i64, k)?;
            owned_v.slice_assign_axis_inplace(2, rows as i64, end as i64, v)?;
            *keys = owned_k;
            *values = owned_v;
        }
        self.draft_rows = Some(end);
        Ok((keys.clone(), values.clone()))
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_CANCEL_AFTER_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct CancelAfterChecksGuard(usize);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for CancelAfterChecksGuard {
    fn drop(&mut self) {
        TEST_CANCEL_AFTER_CHECKS.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: after `after` passing `check_cancelled` calls on this
/// thread (with `decode_pass == false`), trips `self.cancelled` to `true` so
/// the next `check_cancelled` call triggers the real cancellation error path.
#[cfg(any(test, feature = "test-hooks"))]
pub fn trip_cancel_after_checks(after: usize) -> CancelAfterChecksGuard {
    let prev = TEST_CANCEL_AFTER_CHECKS.with(|cell| {
        let prev = cell.get();
        cell.set(after);
        prev
    });
    CancelAfterChecksGuard(prev)
}

impl Decoder {
    /// Cached FP32 `(scale, dt)` for GDN layer `i` using pre-resolved weight
    /// keys when outside MTP scope.
    pub(super) fn gdn_scale_dt_for_layer(&mut self, i: usize) -> Result<(MxArray, MxArray)> {
        if !self.in_mtp()
            && let Some(pair) = self.cuda_gdn_scale_dt.get(&i)
        {
            return Ok(pair.clone());
        }
        if let Some(keys) = self.gdn_keys_for(i).cloned() {
            return self.gdn_scale_dt_by_keys(i, &keys.a_log, &keys.dt_bias);
        }
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        self.gdn_scale_dt(i, &p, &g)
    }

    fn gdn_scale_dt_by_keys(
        &mut self,
        i: usize,
        a_log_key: &str,
        dt_bias_key: &str,
    ) -> Result<(MxArray, MxArray)> {
        let a_log = self.dense_by_key(a_log_key)?.astype(DType::Float32)?;
        let scale = if self.gguf() {
            a_log
        } else {
            a_log.exp()?.negative()?
        };
        let dt = self.dense_by_key(dt_bias_key)?.astype(DType::Float32)?;
        if !self.in_mtp() {
            self.cuda_gdn_scale_dt
                .insert(i, (scale.clone(), dt.clone()));
        }
        Ok((scale, dt))
    }

    /// Cached FP32 `(scale, dt)` for GDN layer `i`.
    pub(in super::super) fn gdn_scale_dt(
        &mut self,
        i: usize,
        p: &str,
        g: &str,
    ) -> Result<(MxArray, MxArray)> {
        if !self.in_mtp()
            && let Some(pair) = self.cuda_gdn_scale_dt.get(&i)
        {
            return Ok(pair.clone());
        }
        let a_log_key = self.key(&format!("{p}.A_log"), &format!("{g}.ssm_a"));
        let dt_bias_key = self.key(&format!("{p}.dt_bias"), &format!("{g}.ssm_dt.bias"));
        self.gdn_scale_dt_by_keys(i, &a_log_key, &dt_bias_key)
    }

    pub(super) fn rope(&self, x: &MxArray, pos: usize) -> Result<MxArray> {
        if self.in_mtp() || !self.has_media_rope() {
            return math::rope(
                x,
                pos,
                self.config.rope_dims(),
                self.config.rope_theta(),
                self.yarn.as_ref(),
            );
        }
        let v = &self.config.rope_parameters;
        let p = self
            .positions
            .get(pos)
            .copied()
            .unwrap_or([pos as i64 + self.rope_delta; 3]);
        let sections =
            std::array::from_fn(|i| v["mrope_section"][i].as_u64().unwrap_or(0) as usize);
        let interleaved = v["mrope_interleaved"].as_bool().unwrap_or(true);
        math::mrope(
            x,
            p,
            self.config.rope_dims(),
            self.config.rope_theta(),
            sections,
            interleaved,
            self.yarn.as_ref(),
        )
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn rope_row(&self, x: &MxArray, pos: usize) -> Result<MxArray> {
        self.rope(x, pos)
    }
    pub(super) fn in_mtp(&self) -> bool {
        !self.scope.is_empty() || self.inline_mtp_active.is_some()
    }
    pub fn gguf(&self) -> bool {
        self.weights.gguf && self.scope.is_empty()
    }
    pub fn key(&self, hf: &str, gg: &str) -> String {
        if self.gguf() {
            gg.into()
        } else {
            format!("{}{hf}", self.scope)
        }
    }
    pub(super) fn dense_by_key(&mut self, key: &str) -> Result<MxArray> {
        self.weights.dense(key)
    }
    pub(super) fn dense(&mut self, hf: &str, gg: &str) -> Result<MxArray> {
        let key = self.key(hf, gg);
        self.dense_by_key(&key)
    }
    pub(super) fn linear_by_key(&mut self, x: &MxArray, key: &str) -> Result<MxArray> {
        self.weights.linear(key, x)
    }
    pub(super) fn linear(&mut self, x: &MxArray, hf: &str, gg: &str) -> Result<MxArray> {
        let key = self.key(hf, gg);
        self.linear_by_key(x, &key)
    }
    pub(super) fn linear_pair_by_key(
        &mut self,
        x: &MxArray,
        a: &str,
        b: &str,
    ) -> Result<(MxArray, MxArray)> {
        self.weights.linear_pair(x, a, b)
    }
    /// Row-exact projections of a verification window (`[1, R, K]`, `R <= 4`):
    /// row `j` carries the bits of the single-row projection. Outside a
    /// verification pass a window is a prefill window, whatever its row
    /// count, and takes the batched projection: the row kernels admit four
    /// rows, and every other row would run a single-row projection of its own
    /// (a 6k prompt dispatched 1.5 M of them).
    pub(super) fn linear_rows_by_key(&mut self, x: &MxArray, key: &str) -> Result<MxArray> {
        if self.verification.is_none() {
            return self.linear_by_key(x, key);
        }
        self.weights.linear_rows(key, x)
    }
    pub(super) fn linear_rows(&mut self, x: &MxArray, hf: &str, gg: &str) -> Result<MxArray> {
        let key = self.key(hf, gg);
        self.linear_rows_by_key(x, &key)
    }
    pub(super) fn linear_pair_rows_by_key(
        &mut self,
        x: &MxArray,
        a: &str,
        b: &str,
    ) -> Result<(MxArray, MxArray)> {
        if self.verification.is_none() {
            return self.linear_pair_by_key(x, a, b);
        }
        self.weights.linear_pair_rows(x, a, b)
    }
    pub(super) fn linear_triple_rows_by_key(
        &mut self,
        x: &MxArray,
        a: &str,
        b: &str,
        c: &str,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        if self.verification.is_none() {
            if super::super::cuda_qwen4_fast_enabled()
                && let Some(out) = self.weights.linear_triple_cuda(x, a, b, c)?
            {
                return Ok(out);
            }
            if !crate::accelerator::cuda_ops_available()
                && let Some(out) = self.weights.try_tiled64_triple(x, a, b, c)?
            {
                return Ok(out);
            }
            let q = self.linear_by_key(x, a)?;
            let (k, v) = self.linear_pair_by_key(x, b, c)?;
            return Ok((q, k, v));
        }
        self.weights.linear_triple_rows(x, a, b, c)
    }
    pub(super) fn norm_by_key(
        &mut self,
        x: &MxArray,
        key: &str,
        group: usize,
        centered: bool,
    ) -> Result<MxArray> {
        let w = self.dense_by_key(key)?;
        math::norm(
            x,
            &w,
            group,
            self.config.rms_norm_eps,
            centered && !self.gguf(),
        )
    }
    pub(super) fn norm(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        group: usize,
        centered: bool,
    ) -> Result<MxArray> {
        let key = self.key(hf, gg);
        self.norm_by_key(x, &key, group, centered)
    }
    pub(super) fn cuda_qk_norm_weight_bf16_by_key(&mut self, key: &str) -> Result<MxArray> {
        if let Some(w) = self.cuda_qk_norm_bf16.get(key) {
            return Ok(w.clone());
        }
        let raw = self.dense_by_key(key)?;
        let bf16 = if self.gguf() {
            if raw.dtype()? == DType::BFloat16 {
                raw
            } else {
                raw.astype(DType::BFloat16)?
            }
        } else {
            raw.astype(DType::Float32)?
                .add_scalar(1.0)?
                .astype(DType::BFloat16)?
        };
        MxArray::eval_arrays_with_context(&[&bf16], "qwen4::cuda::qk_norm_bf16")?;
        self.cuda_qk_norm_bf16.insert(key.to_owned(), bf16.clone());
        Ok(bf16)
    }
    pub(super) fn gdn_conv1d_weight(&mut self, i: usize) -> Result<MxArray> {
        if let Some(key) = self.gdn_keys_for(i).map(|k| Arc::clone(&k.conv1d)) {
            return self.dense_by_key(&key);
        }
        self.dense(
            &format!("layers.{i}.linear_attn.conv1d.weight"),
            &format!("blk.{i}.ssm_conv1d.weight"),
        )
    }
    pub(super) fn gdn_norm_weight(&mut self, i: usize) -> Result<MxArray> {
        if let Some(key) = self.gdn_keys_for(i).map(|k| Arc::clone(&k.norm)) {
            return self.dense_by_key(&key);
        }
        self.dense(
            &format!("layers.{i}.linear_attn.norm.weight"),
            &format!("blk.{i}.ssm_norm.weight"),
        )
    }
    pub(super) fn gdn_out_proj(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        if let Some(key) = self.gdn_keys_for(i).map(|k| Arc::clone(&k.out_proj)) {
            return self.linear_by_key(x, &key);
        }
        self.linear(
            x,
            &format!("layers.{i}.linear_attn.out_proj.weight"),
            &format!("blk.{i}.ssm_out.weight"),
        )
    }
    pub(super) fn gdn_out_proj_rows(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        if let Some(key) = self.gdn_keys_for(i).map(|k| Arc::clone(&k.out_proj)) {
            return self.linear_rows_by_key(x, &key);
        }
        self.linear_rows(
            x,
            &format!("layers.{i}.linear_attn.out_proj.weight"),
            &format!("blk.{i}.ssm_out.weight"),
        )
    }
    pub(super) fn qsa_out_proj(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.o)) {
            return self.linear_by_key(x, &key);
        }
        self.linear(
            x,
            &format!("layers.{i}.self_attn.o_proj.weight"),
            &format!("blk.{i}.attn_output.weight"),
        )
    }
    pub(super) fn qsa_out_proj_rows(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.o)) {
            return self.linear_rows_by_key(x, &key);
        }
        self.linear_rows(
            x,
            &format!("layers.{i}.self_attn.o_proj.weight"),
            &format!("blk.{i}.attn_output.weight"),
        )
    }
    pub(super) fn qsa_norm_q(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let group = self.config.head_dim;
        if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.q_norm)) {
            return self.norm_by_key(x, &key, group, true);
        }
        self.norm(
            x,
            &format!("layers.{i}.self_attn.q_norm.weight"),
            &format!("blk.{i}.attn_q_norm.weight"),
            group,
            true,
        )
    }
    pub(super) fn qsa_norm_k(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let group = self.config.head_dim;
        if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.k_norm)) {
            return self.norm_by_key(x, &key, group, true);
        }
        self.norm(
            x,
            &format!("layers.{i}.self_attn.k_norm.weight"),
            &format!("blk.{i}.attn_k_norm.weight"),
            group,
            true,
        )
    }
    pub(super) fn qsa_norm_iq(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let group = self.config.indexer_head_dim;
        if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.iq_norm)) {
            return self.norm_by_key(x, &key, group, true);
        }
        self.norm(
            x,
            &format!("layers.{i}.self_attn.indexer.q_layernorm.weight"),
            &format!("blk.{i}.indexer.q_norm.weight"),
            group,
            true,
        )
    }
    pub(super) fn qsa_norm_ik(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let group = self.config.indexer_head_dim;
        if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.ik_norm)) {
            return self.norm_by_key(x, &key, group, true);
        }
        self.norm(
            x,
            &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
            &format!("blk.{i}.indexer.k_norm.weight"),
            group,
            true,
        )
    }
    pub(super) fn qsa_cuda_qk_norm_weights_bf16(&mut self, i: usize) -> Result<(MxArray, MxArray)> {
        if let Some((qk, kk)) = self
            .qsa_keys_for(i)
            .map(|k| (Arc::clone(&k.q_norm), Arc::clone(&k.k_norm)))
        {
            return Ok((
                self.cuda_qk_norm_weight_bf16_by_key(&qk)?,
                self.cuda_qk_norm_weight_bf16_by_key(&kk)?,
            ));
        }
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        Ok((
            self.cuda_qk_norm_weight_bf16(
                &format!("{p}.q_norm.weight"),
                &format!("{g}.attn_q_norm.weight"),
            )?,
            self.cuda_qk_norm_weight_bf16(
                &format!("{p}.k_norm.weight"),
                &format!("{g}.attn_k_norm.weight"),
            )?,
        ))
    }
    pub(super) fn lm_head_linear(&mut self, x: &MxArray) -> Result<MxArray> {
        if let Some(key) = self.lm_head_key_for().cloned() {
            return self.linear_by_key(x, &key);
        }
        self.linear(x, "lm_head.weight", "output.weight")
    }
    pub(super) fn lm_head_linear_rows(&mut self, x: &MxArray) -> Result<MxArray> {
        if let Some(key) = self.lm_head_key_for().cloned() {
            return self.linear_rows_by_key(x, &key);
        }
        self.linear_rows(x, "lm_head.weight", "output.weight")
    }
    pub fn check_cancelled(&self) -> Result<()> {
        if self.decode_pass {
            return Ok(());
        }
        if self
            .cancelled
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed))
        {
            return Err(Error::from_reason("prefill cancelled"));
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(flag) = &self.cancelled {
            TEST_CANCEL_AFTER_CHECKS.with(|cell| {
                let rem = cell.get();
                if rem > 0 {
                    let next = rem - 1;
                    cell.set(next);
                    if next == 0 {
                        flag.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
        Ok(())
    }
    fn shape(&self, hf: &str, gg: &str, want: &[usize]) -> Result<()> {
        let key = self.key(hf, gg);
        let shape = &self.weights.descriptor(&key)?.shape;
        if shape != want {
            return Err(Error::from_reason(format!(
                "qwen4_exp tensor {key}: expected {want:?}, got {shape:?}"
            )));
        }
        Ok(())
    }
    pub(super) fn preflight(&self) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let hc = h * c.hc_count;
        self.shape(
            "embed_tokens.weight",
            "token_embd.weight",
            &[c.vocab_size, h],
        )?;
        self.shape("lm_head.weight", "output.weight", &[c.vocab_size, h])?;
        for (hf, gg, shape) in [
            (
                "hyper_connection_mixer.hc_norm.weight",
                "output_hc_norm.weight",
                vec![hc],
            ),
            (
                "hyper_connection_mixer.input_mix_weight_down.weight",
                "output_hc_down.weight",
                vec![c.hc_lowrank, hc],
            ),
            (
                "hyper_connection_mixer.input_mix_weight_up.weight",
                "output_hc_up.weight",
                vec![hc, c.hc_lowrank],
            ),
        ] {
            self.shape(hf, gg, &shape)?;
        }
        for i in 0..c.num_hidden_layers {
            for (hf, gg) in [
                ("attn_hyper_connection", "hc_attn"),
                ("mlp_hyper_connection", "hc_ffn"),
            ] {
                self.shape(
                    &format!("layers.{i}.{hf}.input_mix_weight_down.weight"),
                    &format!("blk.{i}.{gg}_down.weight"),
                    &[c.hc_lowrank, hc],
                )?;
                self.shape(
                    &format!("layers.{i}.{hf}.input_mix_weight_up.weight"),
                    &format!("blk.{i}.{gg}_up.weight"),
                    &[hc, c.hc_lowrank],
                )?;
                self.shape(
                    &format!("layers.{i}.{hf}.hc_norm.weight"),
                    &format!("blk.{i}.{gg}_norm.weight"),
                    &[hc],
                )?;
                self.shape(
                    &format!("layers.{i}.{hf}.block_inject_weight.weight"),
                    &format!("blk.{i}.{gg}_inject.weight"),
                    &[c.hc_count, hc],
                )?;
            }
            let kd = c.linear_num_key_heads * c.linear_key_head_dim;
            let vd = c.linear_num_value_heads * c.linear_value_head_dim;
            let p = format!("layers.{i}");
            let g = format!("blk.{i}");
            if c.linear(i) {
                let fused_qkv_gate = format!("{g}.attn_qkv_gate.weight");
                if self.gguf() && self.weights.tensors.contains_key(&fused_qkv_gate) {
                    self.shape("", &fused_qkv_gate, &[2 * kd + 2 * vd, h])?;
                } else {
                    self.shape(
                        &format!("{p}.linear_attn.in_proj_qkv.weight"),
                        &format!("{g}.attn_qkv.weight"),
                        &[2 * kd + vd, h],
                    )?;
                    self.shape(
                        &format!("{p}.linear_attn.in_proj_z.weight"),
                        &format!("{g}.attn_gate.weight"),
                        &[vd, h],
                    )?;
                }
                let fused_beta_alpha = format!("{g}.ssm_beta_alpha.weight");
                if self.gguf() && self.weights.tensors.contains_key(&fused_beta_alpha) {
                    self.shape("", &fused_beta_alpha, &[2 * c.linear_num_value_heads, h])?;
                } else {
                    self.shape(
                        &format!("{p}.linear_attn.in_proj_a.weight"),
                        &format!("{g}.ssm_alpha.weight"),
                        &[c.linear_num_value_heads, h],
                    )?;
                    self.shape(
                        &format!("{p}.linear_attn.in_proj_b.weight"),
                        &format!("{g}.ssm_beta.weight"),
                        &[c.linear_num_value_heads, h],
                    )?;
                }
                for (hf, gg, shape) in [
                    ("linear_attn.out_proj.weight", "ssm_out.weight", vec![h, vd]),
                    ("linear_attn.A_log", "ssm_a", vec![c.linear_num_value_heads]),
                    (
                        "linear_attn.dt_bias",
                        "ssm_dt.bias",
                        vec![c.linear_num_value_heads],
                    ),
                    (
                        "linear_attn.norm.weight",
                        "ssm_norm.weight",
                        vec![c.linear_value_head_dim],
                    ),
                ] {
                    self.shape(&format!("{p}.{hf}"), &format!("{g}.{gg}"), &shape)?;
                }
                self.shape(
                    &format!("{p}.linear_attn.conv1d.weight"),
                    &format!("{g}.ssm_conv1d.weight"),
                    &if self.gguf() {
                        vec![2 * kd + vd, c.linear_conv_kernel_dim]
                    } else {
                        vec![2 * kd + vd, 1, c.linear_conv_kernel_dim]
                    },
                )?;
            } else {
                for (hf, gg, shape) in [
                    (
                        "self_attn.q_proj.weight",
                        "attn_q.weight",
                        vec![2 * c.num_attention_heads * c.head_dim, h],
                    ),
                    (
                        "self_attn.k_proj.weight",
                        "attn_k.weight",
                        vec![c.num_key_value_heads * c.head_dim, h],
                    ),
                    (
                        "self_attn.v_proj.weight",
                        "attn_v.weight",
                        vec![c.num_key_value_heads * c.head_dim, h],
                    ),
                    (
                        "self_attn.o_proj.weight",
                        "attn_output.weight",
                        vec![h, c.num_attention_heads * c.head_dim],
                    ),
                    (
                        "self_attn.q_norm.weight",
                        "attn_q_norm.weight",
                        vec![c.head_dim],
                    ),
                    (
                        "self_attn.k_norm.weight",
                        "attn_k_norm.weight",
                        vec![c.head_dim],
                    ),
                    (
                        "self_attn.indexer.q_layernorm.weight",
                        "indexer.q_norm.weight",
                        vec![c.indexer_head_dim],
                    ),
                    (
                        "self_attn.indexer.k_layernorm.weight",
                        "indexer.k_norm.weight",
                        vec![c.indexer_head_dim],
                    ),
                ] {
                    self.shape(&format!("{p}.{hf}"), &format!("{g}.{gg}"), &shape)?;
                }
                if self.gguf() {
                    self.shape(
                        "",
                        &format!("{g}.indexer.q_proj.weight"),
                        &[c.indexer_n_heads * c.indexer_head_dim, h],
                    )?;
                    self.shape(
                        "",
                        &format!("{g}.indexer.k_proj.weight"),
                        &[c.indexer_head_dim, h],
                    )?;
                } else {
                    self.shape(
                        &format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                        "",
                        &[(c.indexer_n_heads + 1) * c.indexer_head_dim, h],
                    )?;
                }
            }
            for (hf, gg, shape) in [
                (
                    "shared_expert.gate_proj.weight",
                    "ffn_gate_shexp.weight",
                    vec![c.shared_expert_intermediate_size, h],
                ),
                (
                    "shared_expert.up_proj.weight",
                    "ffn_up_shexp.weight",
                    vec![c.shared_expert_intermediate_size, h],
                ),
                (
                    "shared_expert.down_proj.weight",
                    "ffn_down_shexp.weight",
                    vec![h, c.shared_expert_intermediate_size],
                ),
            ] {
                self.shape(&format!("{p}.mlp.{hf}"), &format!("{g}.{gg}"), &shape)?;
            }
            self.shape(
                &format!("{p}.mlp.shared_expert_gate.weight"),
                &format!("{g}.ffn_gate_inp_shexp.weight"),
                &if self.gguf() { vec![h] } else { vec![1, h] },
            )?;
            if c.ple_layer_ids.contains(&(i + 1)) {
                for (hf, gg, shape) in [
                    (
                        "key_proj.weight",
                        "ple_key.weight",
                        vec![hc, c.ple_embed_dim],
                    ),
                    (
                        "value_proj.weight",
                        "ple_value.weight",
                        vec![h, c.ple_embed_dim],
                    ),
                    ("norm_key.weight", "ple_norm_key.weight", vec![hc]),
                    ("norm_query.weight", "ple_norm_query.weight", vec![hc]),
                    ("norm_conv.weight", "ple_norm_conv.weight", vec![hc]),
                ] {
                    self.shape(&format!("{p}.ple.{hf}"), &format!("{g}.{gg}"), &shape)?;
                }
                self.shape(
                    &format!("{p}.ple.conv1d.weight"),
                    &format!("{g}.ple_conv1d.weight"),
                    &if self.gguf() {
                        vec![hc, c.ple_conv_kernel_size]
                    } else {
                        vec![hc, 1, c.ple_conv_kernel_size]
                    },
                )?;
                let heads = (c.ngram_size - 1) * c.heads_per_ngram;
                let mut rows = 0usize;
                if self.gguf() {
                    let table = self.weights.descriptor("per_layer_token_embd.weight")?;
                    if table.shape.len() != 2 || table.width()? != c.ple_embed_dim / heads {
                        return Err(Error::from_reason("Invalid GGUF PLE shape"));
                    }
                    rows = table.rows()?;
                } else {
                    for shard in 0..c.split_ngram_parts {
                        let table = self.weights.descriptor(&format!(
                            "{p}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
                        ))?;
                        if table.shape.len() != 2 || table.width()? != c.ple_embed_dim / heads {
                            return Err(Error::from_reason("Invalid PLE shard shape"));
                        }
                        rows = rows
                            .checked_add(table.rows()?)
                            .ok_or_else(|| Error::from_reason("PLE row count overflow"))?;
                    }
                }
                let constants = |hf: &str, gg: &str| {
                    if self.gguf() {
                        super::super::gguf::integers(
                            &self.weights.metadata,
                            &format!("qwen4exp.ple.{gg}"),
                        )
                    } else {
                        self.weights
                            .integers(&format!("{p}.ple.ple_embedding.{hf}"))
                    }
                };
                let sizes = constants("ngram_heads_vocab_sizes", "head_vocab_sizes")?;
                let offsets = constants("ngram_heads_offsets", "head_offsets")?;
                let multipliers = constants("layer_multipliers", "layer_multipliers")?;
                math::hash_ids(
                    0,
                    &[],
                    c.eos_token_id,
                    c.ngram_size,
                    c.heads_per_ngram,
                    &multipliers,
                    &sizes,
                    &offsets,
                )?;
                let mut end = 0u64;
                for (&size, &offset) in sizes.iter().zip(&offsets) {
                    if offset != end {
                        return Err(Error::from_reason(
                            "PLE hash vocabularies overlap or contain gaps",
                        ));
                    }
                    end = end
                        .checked_add(size)
                        .ok_or_else(|| Error::from_reason("PLE vocabulary size overflow"))?;
                }
                if end > rows as u64 {
                    return Err(Error::from_reason(
                        "PLE table does not cover its hashed vocabulary",
                    ));
                }
            }
            self.shape(
                &format!("layers.{i}.mlp.gate.weight"),
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &[c.num_experts, h],
            )?;
            if self.gguf() {
                self.shape(
                    "",
                    &format!("blk.{i}.ffn_gate_exps.weight"),
                    &[c.num_experts, c.moe_intermediate_size, h],
                )?;
                self.shape(
                    "",
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    &[c.num_experts, c.moe_intermediate_size, h],
                )?;
                self.shape(
                    "",
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    &[c.num_experts, h, c.moe_intermediate_size],
                )?;
            } else if self.weights.has_nvfp4_experts(i) {
                let plan = self.weights.nvfp4_expert_layer_plan(i).ok_or_else(|| {
                    Error::from_reason(format!("qwen4_exp missing NVFP4 expert plan at layer {i}"))
                })?;
                if plan.num_experts != c.num_experts
                    || plan.hidden_size != h
                    || plan.intermediate_size != c.moe_intermediate_size
                {
                    return Err(Error::from_reason(format!(
                        "qwen4_exp NVFP4 routed experts layer {i}: expected (E={}, H={}, I={}), got (E={}, H={}, I={})",
                        c.num_experts,
                        h,
                        c.moe_intermediate_size,
                        plan.num_experts,
                        plan.hidden_size,
                        plan.intermediate_size,
                    )));
                }
            } else {
                self.shape(
                    &format!("layers.{i}.mlp.experts.gate_up_proj"),
                    "",
                    &[c.num_experts, 2 * c.moe_intermediate_size, h],
                )?;
                self.shape(
                    &format!("layers.{i}.mlp.experts.down_proj"),
                    "",
                    &[c.num_experts, h, c.moe_intermediate_size],
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn submit(&self, arrays: &[&MxArray], context: &str) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        self.submit_log.borrow_mut().push(context.to_owned());
        if crate::engine::persistence::compiled_forward_backend_available() {
            MxArray::flush_graph_barrier_with_context(arrays, context)
        } else if super::super::cuda_qwen4_fast_enabled() {
            MxArray::async_eval_arrays_with_context(arrays, context)
        } else {
            MxArray::eval_arrays_with_context(arrays, context)
        }
    }
    pub(super) fn submit_state(&self, arrays: &[&MxArray], context: &str) -> Result<()> {
        // The reference submits whole layer groups. Inside a checked device
        // transaction, its final join also completes every auxiliary state
        // before bank readers are released or a failed window is replayed.
        if self.stateless_decision || self.deferred_state_submission() || self.cuda_deferred_state()
        {
            Ok(())
        } else {
            self.submit(arrays, context)
        }
    }

    /// A test event (`submit_log`): the group's frontier evaluated, the
    /// route commit, end, trip, switch and the tail's start, in the order
    /// they ran.
    pub(super) fn note(&self, event: &str) {
        #[cfg(any(test, feature = "test-hooks"))]
        self.submit_log.borrow_mut().push(event.to_owned());
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = event;
    }

    pub(super) fn gdn_projections_for_layer(
        &mut self,
        x: &MxArray,
        i: usize,
    ) -> Result<GdnProjections> {
        if let Some(keys) = self.gdn_keys_for(i).cloned() {
            return self.gdn_projections_by_keys(
                x,
                keys.fused_qkv_gate.as_deref(),
                &keys.qkv,
                &keys.z,
                keys.fused_ba.as_deref(),
                &keys.a,
                &keys.b,
            );
        }
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        self.gdn_projections(x, &p, &g)
    }

    pub(super) fn gdn_projections(
        &mut self,
        x: &MxArray,
        p: &str,
        g: &str,
    ) -> Result<GdnProjections> {
        let fused_qkv_gate_owned = if self.gguf() {
            let k = format!("{g}.attn_qkv_gate.weight");
            self.weights.tensors.contains_key(&k).then_some(k)
        } else {
            None
        };
        let (qkv_key, z_key) = if fused_qkv_gate_owned.is_none() {
            (
                self.key(
                    &format!("{p}.in_proj_qkv.weight"),
                    &format!("{g}.attn_qkv.weight"),
                ),
                self.key(
                    &format!("{p}.in_proj_z.weight"),
                    &format!("{g}.attn_gate.weight"),
                ),
            )
        } else {
            (String::new(), String::new())
        };
        let fused_ba_owned = if self.gguf() {
            let k = format!("{g}.ssm_beta_alpha.weight");
            self.weights.tensors.contains_key(&k).then_some(k)
        } else {
            None
        };
        let (a_key, b_key) = if fused_ba_owned.is_none() {
            (
                self.key(
                    &format!("{p}.in_proj_a.weight"),
                    &format!("{g}.ssm_alpha.weight"),
                ),
                self.key(
                    &format!("{p}.in_proj_b.weight"),
                    &format!("{g}.ssm_beta.weight"),
                ),
            )
        } else {
            (String::new(), String::new())
        };
        self.gdn_projections_by_keys(
            x,
            fused_qkv_gate_owned.as_deref(),
            &qkv_key,
            &z_key,
            fused_ba_owned.as_deref(),
            &a_key,
            &b_key,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_projections_by_keys(
        &mut self,
        x: &MxArray,
        fused_qkv_gate: Option<&str>,
        qkv_key: &str,
        z_key: &str,
        fused_ba: Option<&str>,
        a_key: &str,
        b_key: &str,
    ) -> Result<GdnProjections> {
        let rows = x.shape_at(1)?;
        let q_in = if self.verification.is_none()
            && self.precision.allow_int8_prefill()
            && super::super::precision::Plan::current().allow_int8_prefill()
        {
            crate::kernels::qwen4::metal::QuantizedPrefillInput::try_new(x)?
        } else {
            None
        };
        let (qkv, z) = if let Some(fused_qkv_gate) = fused_qkv_gate {
            let kd = (self.config.linear_num_key_heads * self.config.linear_key_head_dim) as i64;
            let vd =
                (self.config.linear_num_value_heads * self.config.linear_value_head_dim) as i64;
            let qkv_dim = 2 * kd + vd;
            let both = if q_in.is_some() {
                self.weights
                    .linear_with_quantized(fused_qkv_gate, x, q_in.as_ref())?
            } else {
                self.linear_rows_by_key(x, fused_qkv_gate)?
            };
            (
                both.slice_axis(2, 0, qkv_dim)?,
                both.slice_axis(2, qkv_dim, qkv_dim + vd)?,
            )
        } else if q_in.is_some() {
            (
                self.weights
                    .linear_with_quantized(qkv_key, x, q_in.as_ref())?,
                self.weights
                    .linear_with_quantized(z_key, x, q_in.as_ref())?,
            )
        } else {
            self.linear_pair_rows_by_key(x, qkv_key, z_key)?
        };
        let z = z.reshape(&[
            1,
            rows,
            self.config.linear_num_value_heads as i64,
            self.config.linear_value_head_dim as i64,
        ])?;
        let metal_fast = !crate::accelerator::cuda_ops_available()
            && crate::engine::persistence::compiled_forward_backend_available()
            && x.dtype()? == DType::BFloat16;
        let metal_prefill_bf16_ab = metal_fast
            && rows > 16
            && self.verification.is_none()
            && self.config.linear_conv_kernel_dim == 4
            && self.config.gdn_metal_heads_supported();
        let (a, b) = if let Some(fused_ba) = fused_ba {
            let hv = self.config.linear_num_value_heads as i64;
            let ba = if metal_fast
                && (1..=32).contains(&rows)
                && let Some(w_bf16) = self.weights.bf16_weight_if_resident(fused_ba)?
                && let Some(out) = crate::kernels::qwen4::metal::small_dense_bf16(x, w_bf16, true)?
            {
                out
            } else {
                let ba = if q_in.is_some() {
                    self.weights
                        .linear_with_quantized(fused_ba, x, q_in.as_ref())?
                } else {
                    self.linear_rows_by_key(x, fused_ba)?
                };
                if (super::super::cuda_qwen4_fast_enabled() && x.dtype()? == DType::BFloat16)
                    || metal_prefill_bf16_ab
                {
                    ba
                } else {
                    ba.astype(DType::Float32)?
                }
            };
            // Upstream `qwen4exp.cpp` packs `[beta, alpha]` in `ssm_beta_alpha.weight`:
            // rows `[0..hv)` are beta (`b`), rows `[hv..2*hv)` are alpha (`a`).
            let b = ba.slice_axis(2, 0, hv)?;
            let a = ba.slice_axis(2, hv, 2 * hv)?;
            (a, b)
        } else if super::super::cuda_qwen4_fast_enabled() && x.dtype()? == DType::BFloat16 {
            // Pair ssm_alpha + ssm_beta ([96, 2560] BF16) into one `bf16_matmul_few`
            // launch and pass BF16 directly into `GdnPrepareCuda` (no F32 cast!).
            self.linear_pair_rows_by_key(x, a_key, b_key)?
        } else if metal_fast
            && (1..=32).contains(&rows)
            && let Some(pair) = self.weights.linear_pair_f32_few(x, a_key, b_key)?
        {
            pair
        } else if metal_prefill_bf16_ab {
            // Keep `a`/`b` in BF16 for Metal `gdn_prefill_fused` (`a_is_bf16 = 1`),
            // eliminating 2× AsType(F32) dispatches per GDN layer.
            self.linear_pair_rows_by_key(x, a_key, b_key)?
        } else {
            let a = self.linear_rows_by_key(x, a_key)?.astype(DType::Float32)?;
            let b = self.linear_rows_by_key(x, b_key)?.astype(DType::Float32)?;
            (a, b)
        };
        Ok(GdnProjections { qkv, z, a, b })
    }

    pub fn attention_projections(&mut self, x: &MxArray, i: usize) -> Result<AttentionProjections> {
        let rows = x.shape_at(1)? as usize;
        // Skip `indexer.q_proj` when non-verification, non-MTP, non-override
        // context fits inside `indexer_budget` (`!sparse`) and paged CUDA
        // page-table sizing will not trigger indexer scoring, while still
        // computing `indexer.k_proj` to populate the paged/flat index plane.
        let paged_needs_indexer = self.paged.as_ref().is_some_and(|adapter| {
            let ratio = self.config.indexer_compress_ratio.max(1);
            let topk = self.config.indexer_budget / ratio;
            let bs = adapter.block_size() as usize;
            let blocks_per_page = bs / ratio;
            let table_blocks = adapter
                .block_table()
                .map_or(0, |t| t.num_blocks().saturating_mul(blocks_per_page));
            let needed_blocks = if bs > 0 {
                (self.history.len() + rows)
                    .div_ceil(bs)
                    .saturating_mul(blocks_per_page)
            } else {
                0
            };
            table_blocks > topk || needed_blocks > topk
        });
        let effective_end = self.position_override.unwrap_or(self.history.len()) + rows;
        let need_indexer_q = self.verification.is_some()
            || effective_end > self.config.indexer_budget
            || paged_needs_indexer;
        // During stateless decision prefill (single-chunk or final chunk) with
        // `!need_indexer_q` (so `!sparse`) and non-F32 activations (so
        // `attention_window` always handles the pass, including CUDA paged),
        // indexer keys are never read by this chunk or any subsequent
        // chunk/decode step.
        let dtype = x.dtype()?;
        let need_indexer_k = !(self.stateless_decision
            && !need_indexer_q
            && self.position_override.is_none()
            && dtype != DType::Float32);
        self.attention_projections_with_indexer(x, i, need_indexer_q, need_indexer_k)
    }

    pub fn attention_projections_with_indexer_q(
        &mut self,
        x: &MxArray,
        i: usize,
        need_indexer_q: bool,
    ) -> Result<AttentionProjections> {
        self.attention_projections_with_indexer(x, i, need_indexer_q, true)
    }

    fn attention_projections_with_indexer(
        &mut self,
        x: &MxArray,
        i: usize,
        need_indexer_q: bool,
        need_indexer_k: bool,
    ) -> Result<AttentionProjections> {
        let (q_key, k_key, v_key, iq_key, ik_key, iqk_hf_key): (
            Arc<str>,
            Arc<str>,
            Arc<str>,
            Arc<str>,
            Arc<str>,
            Arc<str>,
        ) = if let Some(keys) = self.qsa_keys_for(i) {
            (
                Arc::clone(&keys.q),
                Arc::clone(&keys.k),
                Arc::clone(&keys.v),
                Arc::clone(&keys.iq),
                Arc::clone(&keys.ik),
                Arc::clone(&keys.iqk_hf),
            )
        } else {
            let p = format!("layers.{i}.self_attn");
            let g = format!("blk.{i}");
            (
                Arc::from(self.key(&format!("{p}.q_proj.weight"), &format!("{g}.attn_q.weight"))),
                Arc::from(self.key(&format!("{p}.k_proj.weight"), &format!("{g}.attn_k.weight"))),
                Arc::from(self.key(&format!("{p}.v_proj.weight"), &format!("{g}.attn_v.weight"))),
                Arc::from(format!("{g}.indexer.q_proj.weight")),
                Arc::from(format!("{g}.indexer.k_proj.weight")),
                Arc::from(self.key(&format!("{p}.indexer.index_qk_proj.weight"), "")),
            )
        };
        let q_in = if self.verification.is_none()
            && self.precision.allow_int8_prefill()
            && super::super::precision::Plan::current().allow_int8_prefill()
        {
            crate::kernels::qwen4::metal::QuantizedPrefillInput::try_new(x)?
        } else {
            None
        };
        let (qg, k, v) = if let Some(q) = q_in.as_ref() {
            if let Some(triple) = self
                .weights
                .try_tiled64_triple_quantized(q, &q_key, &k_key, &v_key)?
            {
                triple
            } else {
                (
                    self.weights.linear_with_quantized(&q_key, x, Some(q))?,
                    self.weights.linear_with_quantized(&k_key, x, Some(q))?,
                    self.weights.linear_with_quantized(&v_key, x, Some(q))?,
                )
            }
        } else {
            self.linear_triple_rows_by_key(x, &q_key, &k_key, &v_key)?
        };
        let ih = self.config.indexer_n_heads as i64;
        let id = self.config.indexer_head_dim as i64;
        let (iq, ik) = if !need_indexer_q && !need_indexer_k {
            let empty = MxArray::zeros(&[1, x.shape_at(1)?, 0], Some(x.dtype()?))?;
            (empty.clone(), empty)
        } else if self.gguf() {
            if !need_indexer_q {
                let ik = if q_in.is_some() {
                    self.weights
                        .linear_with_quantized(&ik_key, x, q_in.as_ref())?
                } else {
                    self.linear_rows_by_key(x, &ik_key)?
                };
                let iq = MxArray::zeros(&[1, x.shape_at(1)?, 0], Some(x.dtype()?))?;
                (iq, ik)
            } else if q_in.is_some()
                && !(self.weights.bf16_weight_if_resident(&iq_key)?.is_some()
                    && self.weights.bf16_weight_if_resident(&ik_key)?.is_some())
            {
                (
                    self.weights
                        .linear_with_quantized(&iq_key, x, q_in.as_ref())?,
                    self.weights
                        .linear_with_quantized(&ik_key, x, q_in.as_ref())?,
                )
            } else {
                self.linear_pair_rows_by_key(x, &iq_key, &ik_key)?
            }
        } else if !need_indexer_q
            && let Some(k_bank) = self.weights.resident_dense_row_slice(
                &iqk_hf_key,
                (ih * id) as usize,
                id as usize,
            )?
        {
            let count = x.shape_at(1)?;
            let ik = if self.verification.is_none() || count == 1 {
                k_bank.linear(x)?
            } else {
                let width = x.shape()?.last().copied().unwrap_or(0);
                let row_exact_batched = (crate::accelerator::cuda_ops_available()
                    && (2..=32).contains(&count)
                    && x.dtype()? == DType::BFloat16
                    && width >= 256
                    && width % 16 == 0
                    && k_bank.bf16_matrix()?.is_some())
                    || (!crate::accelerator::cuda_ops_available()
                        && crate::engine::persistence::compiled_forward_backend_available()
                        && (2..=32).contains(&count)
                        && width >= 64
                        && width % 64 == 0
                        && x.dtype()? == DType::BFloat16
                        && k_bank.bf16_matrix()?.is_some());
                if row_exact_batched {
                    k_bank.linear(x)?
                } else {
                    let parts = (0..count)
                        .map(|j| k_bank.linear(&x.slice_axis(1, j, j + 1)?))
                        .collect::<Result<Vec<_>>>()?;
                    MxArray::concatenate_many(parts.iter().collect(), Some(1))?
                }
            };
            let iq = MxArray::zeros(&[1, count, 0], Some(x.dtype()?))?;
            (iq, ik)
        } else {
            let qk = self.linear_rows_by_key(x, &iqk_hf_key)?;
            (
                qk.slice_axis(2, 0, ih * id)?,
                qk.slice_axis(2, ih * id, (ih + 1) * id)?,
            )
        };
        Ok(AttentionProjections { qg, k, v, iq, ik })
    }

    /// Project a mixed hidden state `[1, M, H]` through QSA layer `layer`'s
    /// indexer query projection (`[1, M, indexer_n_heads * indexer_head_dim]`).
    ///
    /// Supports GGUF (`blk.{L}.indexer.q_proj.weight`), split SafeTensors
    /// (`layers.{L}.self_attn.indexer.q_proj.weight`), and fused SafeTensors
    /// (`layers.{L}.self_attn.indexer.index_qk_proj.weight` rows `0..ih*id`).
    pub(super) fn indexer_q_proj(&mut self, mixed: &MxArray, layer: usize) -> Result<MxArray> {
        let ih = self.config.indexer_n_heads as i64;
        let id = self.config.indexer_head_dim as i64;
        let q_rows = (ih * id) as usize;
        if self.gguf() {
            let iq_key: Arc<str> = self
                .qsa_keys_for(layer)
                .map(|k| Arc::clone(&k.iq))
                .unwrap_or_else(|| Arc::from(format!("blk.{layer}.indexer.q_proj.weight")));
            return self.linear_rows_by_key(mixed, &iq_key);
        }
        let split_q_key = format!(
            "{}layers.{layer}.self_attn.indexer.q_proj.weight",
            self.scope
        );
        if self.weights.tensors.contains_key(&split_q_key) {
            return self.linear_rows_by_key(mixed, &split_q_key);
        }
        let iqk_hf_key: Arc<str> = self
            .qsa_keys_for(layer)
            .map(|k| Arc::clone(&k.iqk_hf))
            .unwrap_or_else(|| {
                Arc::from(format!(
                    "{}layers.{layer}.self_attn.indexer.index_qk_proj.weight",
                    self.scope
                ))
            });
        if let Some(q_bank) = self
            .weights
            .resident_dense_row_slice(&iqk_hf_key, 0, q_rows)?
        {
            return q_bank.linear(mixed);
        }
        self.linear_rows_by_key(mixed, &iqk_hf_key)?
            .slice_axis(2, 0, ih * id)
    }

    pub(super) fn shared_expert_parts(
        &mut self,
        x: &MxArray,
        i: usize,
    ) -> Result<(MxArray, MxArray)> {
        self.shared_expert_parts_with_gate(x, i, None)
    }

    pub(super) fn shared_expert_parts_with_gate(
        &mut self,
        x: &MxArray,
        i: usize,
        precomputed_gate: Option<&MxArray>,
    ) -> Result<(MxArray, MxArray)> {
        let (gate_key, up_key, down_key, shared_gate_key) =
            if let Some(moe) = self.layer_keys_for(i).map(|k| &k.moe) {
                (
                    Arc::clone(&moe.shared_shexp[0]),
                    Arc::clone(&moe.shared_shexp[1]),
                    Arc::clone(&moe.shared_shexp[2]),
                    Arc::clone(&moe.shared_gate),
                )
            } else {
                let p = format!("layers.{i}.mlp");
                let g = format!("blk.{i}");
                (
                    Arc::from(self.key(
                        &format!("{p}.shared_expert.gate_proj.weight"),
                        &format!("{g}.ffn_gate_shexp.weight"),
                    )),
                    Arc::from(self.key(
                        &format!("{p}.shared_expert.up_proj.weight"),
                        &format!("{g}.ffn_up_shexp.weight"),
                    )),
                    Arc::from(self.key(
                        &format!("{p}.shared_expert.down_proj.weight"),
                        &format!("{g}.ffn_down_shexp.weight"),
                    )),
                    Arc::from(self.key(
                        &format!("{p}.shared_expert_gate.weight"),
                        &format!("{g}.ffn_gate_inp_shexp.weight"),
                    )),
                )
            };
        let q_in = if self.verification.is_none()
            && self.precision.allow_int8_prefill()
            && super::super::precision::Plan::current().allow_int8_prefill()
        {
            crate::kernels::qwen4::metal::QuantizedPrefillInput::try_new(x)?
        } else {
            None
        };
        let activation = if q_in.is_some() {
            let gate = self
                .weights
                .linear_with_quantized(&gate_key, x, q_in.as_ref())?;
            match self.weights.linear_with_quantized_epilogue(
                &up_key,
                q_in.as_ref(),
                Some(&gate),
                2,
            )? {
                Some(act) => act,
                None => {
                    let up = self
                        .weights
                        .linear_with_quantized(&up_key, x, q_in.as_ref())?;
                    math::swiglu(&gate, &up)?
                }
            }
        } else {
            let (gate, up) = self.linear_pair_rows_by_key(x, &gate_key, &up_key)?;
            math::swiglu(&gate, &up)?
        };
        let shared = self.linear_rows_by_key(&activation, &down_key)?;
        drop(activation);
        let gate = match precomputed_gate {
            Some(g) => g.clone(),
            None => self.linear_rows_by_key(x, &shared_gate_key)?,
        };
        Ok((shared, gate))
    }
}
