use super::*;

pub(super) struct AttentionProjections {
    pub(super) qg: MxArray,
    pub(super) k: MxArray,
    pub(super) v: MxArray,
    pub(super) iq: MxArray,
    pub(super) ik: MxArray,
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
}
impl AttentionProjections {
    pub(super) fn row(&self, row: usize) -> Result<Self> {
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
    pub(in super::super) fn active_index_keys(&self) -> Result<Option<MxArray>> {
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
        buf.slice_assign_axis_inplace(0, rows as i64, end as i64, &keys)?;
        self.flat_index_blocks = Some(end);
        Ok(buf)
    }
    /// Active token rows stored in non-paged flat `keys`/`values`.
    pub(in super::super) fn flat_kv_len(&self) -> Result<usize> {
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
    pub(in super::super) fn append_draft_kv(
        &mut self,
        k: &MxArray,
        v: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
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
        keys.slice_assign_axis_inplace(2, rows as i64, end as i64, k)?;
        values.slice_assign_axis_inplace(2, rows as i64, end as i64, v)?;
        self.draft_rows = Some(end);
        Ok((keys.clone(), values.clone()))
    }
}

#[cfg(test)]
thread_local! {
    static TEST_CANCEL_AFTER_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in super::super) struct CancelAfterChecksGuard(usize);

#[cfg(test)]
impl Drop for CancelAfterChecksGuard {
    fn drop(&mut self) {
        TEST_CANCEL_AFTER_CHECKS.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: after `after` passing `check_cancelled` calls on this
/// thread (with `decode_pass == false`), trips `self.cancelled` to `true` so
/// the next `check_cancelled` call triggers the real cancellation error path.
#[cfg(test)]
pub(in super::super) fn trip_cancel_after_checks(after: usize) -> CancelAfterChecksGuard {
    let prev = TEST_CANCEL_AFTER_CHECKS.with(|cell| {
        let prev = cell.get();
        cell.set(after);
        prev
    });
    CancelAfterChecksGuard(prev)
}

impl Decoder {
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
        let a_log = self
            .dense(&format!("{p}.A_log"), &format!("{g}.ssm_a"))?
            .astype(DType::Float32)?;
        let scale = if self.gguf() {
            a_log
        } else {
            a_log.exp()?.negative()?
        };
        let dt = self
            .dense(&format!("{p}.dt_bias"), &format!("{g}.ssm_dt.bias"))?
            .astype(DType::Float32)?;
        if !self.in_mtp() {
            self.cuda_gdn_scale_dt
                .insert(i, (scale.clone(), dt.clone()));
        }
        Ok((scale, dt))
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
    #[cfg(test)]
    pub(in super::super) fn rope_row(&self, x: &MxArray, pos: usize) -> Result<MxArray> {
        self.rope(x, pos)
    }
    pub(super) fn in_mtp(&self) -> bool {
        !self.scope.is_empty() || self.inline_mtp_active.is_some()
    }
    pub(super) fn gguf(&self) -> bool {
        self.weights.gguf && self.scope.is_empty()
    }
    pub(super) fn key(&self, hf: &str, gg: &str) -> String {
        if self.gguf() {
            gg.into()
        } else {
            format!("{}{hf}", self.scope)
        }
    }
    pub(super) fn dense(&mut self, hf: &str, gg: &str) -> Result<MxArray> {
        self.weights.dense(&self.key(hf, gg))
    }
    pub(super) fn linear(&mut self, x: &MxArray, hf: &str, gg: &str) -> Result<MxArray> {
        self.weights.linear(&self.key(hf, gg), x)
    }
    pub(super) fn linear_pair(
        &mut self,
        x: &MxArray,
        a: (&str, &str),
        b: (&str, &str),
    ) -> Result<(MxArray, MxArray)> {
        self.weights
            .linear_pair(x, &self.key(a.0, a.1), &self.key(b.0, b.1))
    }
    /// Row-exact projections of a verification window (`[1, R, K]`, `R <= 4`):
    /// row `j` carries the bits of the single-row projection. Outside a
    /// verification pass a window is a prefill window, whatever its row
    /// count, and takes the batched projection: the row kernels admit four
    /// rows, and every other row would run a single-row projection of its own
    /// (a 6k prompt dispatched 1.5 M of them).
    pub(super) fn linear_rows(&mut self, x: &MxArray, hf: &str, gg: &str) -> Result<MxArray> {
        if self.verification.is_none() {
            return self.linear(x, hf, gg);
        }
        self.weights.linear_rows(&self.key(hf, gg), x)
    }
    pub(super) fn linear_pair_rows(
        &mut self,
        x: &MxArray,
        a: (&str, &str),
        b: (&str, &str),
    ) -> Result<(MxArray, MxArray)> {
        if self.verification.is_none() {
            return self.linear_pair(x, a, b);
        }
        self.weights
            .linear_pair_rows(x, &self.key(a.0, a.1), &self.key(b.0, b.1))
    }
    pub(super) fn linear_triple_rows(
        &mut self,
        x: &MxArray,
        a: (&str, &str),
        b: (&str, &str),
        c: (&str, &str),
    ) -> Result<(MxArray, MxArray, MxArray)> {
        if self.verification.is_none() {
            if !crate::accelerator::cuda_ops_available()
                && let Some(out) = self.weights.try_tiled64_triple(
                    x,
                    &self.key(a.0, a.1),
                    &self.key(b.0, b.1),
                    &self.key(c.0, c.1),
                )?
            {
                return Ok(out);
            }
            let q = self.linear(x, a.0, a.1)?;
            let (k, v) = self.linear_pair(x, b, c)?;
            return Ok((q, k, v));
        }
        self.weights.linear_triple_rows(
            x,
            &self.key(a.0, a.1),
            &self.key(b.0, b.1),
            &self.key(c.0, c.1),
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
        let w = self.dense(hf, gg)?;
        math::norm(
            x,
            &w,
            group,
            self.config.rms_norm_eps,
            centered && !self.gguf(),
        )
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
        #[cfg(test)]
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
        #[cfg(test)]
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
        if self.deferred_state_submission() || self.cuda_deferred_state() {
            Ok(())
        } else {
            self.submit(arrays, context)
        }
    }

    /// A test event (`submit_log`): the group's frontier evaluated, the
    /// route commit, end, trip, switch and the tail's start, in the order
    /// they ran.
    pub(super) fn note(&self, event: &str) {
        #[cfg(test)]
        self.submit_log.borrow_mut().push(event.to_owned());
        #[cfg(not(test))]
        let _ = event;
    }

    pub(super) fn gdn_projections(
        &mut self,
        x: &MxArray,
        p: &str,
        g: &str,
    ) -> Result<GdnProjections> {
        let rows = x.shape_at(1)?;
        let q_in = if self.verification.is_none() {
            crate::kernels::qwen4::metal::QuantizedPrefillInput::try_new(x)?
        } else {
            None
        };
        let fused_qkv_gate = format!("{g}.attn_qkv_gate.weight");
        let (qkv, z) = if self.gguf() && self.weights.tensors.contains_key(&fused_qkv_gate) {
            let kd = (self.config.linear_num_key_heads * self.config.linear_key_head_dim) as i64;
            let vd =
                (self.config.linear_num_value_heads * self.config.linear_value_head_dim) as i64;
            let qkv_dim = 2 * kd + vd;
            let both = if q_in.is_some() {
                self.weights
                    .linear_with_quantized(&fused_qkv_gate, x, q_in.as_ref())?
            } else {
                self.linear_rows(x, "", &fused_qkv_gate)?
            };
            (
                both.slice_axis(2, 0, qkv_dim)?,
                both.slice_axis(2, qkv_dim, qkv_dim + vd)?,
            )
        } else if q_in.is_some() {
            let qkv_key = self.key(
                &format!("{p}.in_proj_qkv.weight"),
                &format!("{g}.attn_qkv.weight"),
            );
            let z_key = self.key(
                &format!("{p}.in_proj_z.weight"),
                &format!("{g}.attn_gate.weight"),
            );
            (
                self.weights
                    .linear_with_quantized(&qkv_key, x, q_in.as_ref())?,
                self.weights
                    .linear_with_quantized(&z_key, x, q_in.as_ref())?,
            )
        } else {
            self.linear_pair_rows(
                x,
                (
                    &format!("{p}.in_proj_qkv.weight"),
                    &format!("{g}.attn_qkv.weight"),
                ),
                (
                    &format!("{p}.in_proj_z.weight"),
                    &format!("{g}.attn_gate.weight"),
                ),
            )?
        };
        let z = z.reshape(&[
            1,
            rows,
            self.config.linear_num_value_heads as i64,
            self.config.linear_value_head_dim as i64,
        ])?;
        let fused_ba = format!("{g}.ssm_beta_alpha.weight");
        let metal_fast = !crate::accelerator::cuda_ops_available()
            && crate::engine::persistence::compiled_forward_backend_available()
            && x.dtype()? == DType::BFloat16;
        let metal_prefill_bf16_ab = metal_fast
            && rows > 16
            && self.verification.is_none()
            && self.config.linear_conv_kernel_dim == 4
            && self.config.gdn_metal_heads_supported();
        let (a, b) = if self.gguf() && self.weights.tensors.contains_key(&fused_ba) {
            let hv = self.config.linear_num_value_heads as i64;
            let ba = if metal_fast
                && (1..=32).contains(&rows)
                && let Some(w_bf16) = self.weights.bf16_weight_if_resident(&fused_ba)?
                && let Some(out) = crate::kernels::qwen4::metal::small_dense_bf16(x, w_bf16, true)?
            {
                out
            } else {
                let ba = if q_in.is_some() {
                    self.weights
                        .linear_with_quantized(&fused_ba, x, q_in.as_ref())?
                } else {
                    self.linear_rows(x, "", &fused_ba)?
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
        } else {
            let a_key = self.key(
                &format!("{p}.in_proj_a.weight"),
                &format!("{g}.ssm_alpha.weight"),
            );
            let b_key = self.key(
                &format!("{p}.in_proj_b.weight"),
                &format!("{g}.ssm_beta.weight"),
            );
            if super::super::cuda_qwen4_fast_enabled() && x.dtype()? == DType::BFloat16 {
                // Pair ssm_alpha + ssm_beta ([96, 2560] BF16) into one `bf16_matmul_few`
                // launch and pass BF16 directly into `GdnPrepareCuda` (no F32 cast!).
                self.linear_pair_rows(
                    x,
                    (
                        &format!("{p}.in_proj_a.weight"),
                        &format!("{g}.ssm_alpha.weight"),
                    ),
                    (
                        &format!("{p}.in_proj_b.weight"),
                        &format!("{g}.ssm_beta.weight"),
                    ),
                )?
            } else if metal_fast
                && (1..=16).contains(&rows)
                && let Some(pair) = self.weights.linear_pair_f32_few(x, &a_key, &b_key)?
            {
                pair
            } else if metal_prefill_bf16_ab {
                // Keep `a`/`b` in BF16 for Metal `gdn_prefill_fused` (`a_is_bf16 = 1`),
                // eliminating 2× AsType(F32) dispatches per GDN layer.
                self.linear_pair_rows(
                    x,
                    (
                        &format!("{p}.in_proj_a.weight"),
                        &format!("{g}.ssm_alpha.weight"),
                    ),
                    (
                        &format!("{p}.in_proj_b.weight"),
                        &format!("{g}.ssm_beta.weight"),
                    ),
                )?
            } else {
                let a = self
                    .linear_rows(
                        x,
                        &format!("{p}.in_proj_a.weight"),
                        &format!("{g}.ssm_alpha.weight"),
                    )?
                    .astype(DType::Float32)?;
                let b = self
                    .linear_rows(
                        x,
                        &format!("{p}.in_proj_b.weight"),
                        &format!("{g}.ssm_beta.weight"),
                    )?
                    .astype(DType::Float32)?;
                (a, b)
            }
        };
        Ok(GdnProjections { qkv, z, a, b })
    }

    pub(super) fn attention_projections(
        &mut self,
        x: &MxArray,
        i: usize,
    ) -> Result<AttentionProjections> {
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
        let need_indexer_q = self.verification.is_some()
            || self.position_override.is_some()
            || self.in_mtp()
            || self.history.len() + rows > self.config.indexer_budget
            || paged_needs_indexer;
        self.attention_projections_with_indexer_q(x, i, need_indexer_q)
    }

    pub(super) fn attention_projections_with_indexer_q(
        &mut self,
        x: &MxArray,
        i: usize,
        need_indexer_q: bool,
    ) -> Result<AttentionProjections> {
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let q_in = if self.verification.is_none() {
            crate::kernels::qwen4::metal::QuantizedPrefillInput::try_new(x)?
        } else {
            None
        };
        let (qg, k, v) = if q_in.is_some() {
            let q_key = self.key(&format!("{p}.q_proj.weight"), &format!("{g}.attn_q.weight"));
            let k_key = self.key(&format!("{p}.k_proj.weight"), &format!("{g}.attn_k.weight"));
            let v_key = self.key(&format!("{p}.v_proj.weight"), &format!("{g}.attn_v.weight"));
            (
                self.weights
                    .linear_with_quantized(&q_key, x, q_in.as_ref())?,
                self.weights
                    .linear_with_quantized(&k_key, x, q_in.as_ref())?,
                self.weights
                    .linear_with_quantized(&v_key, x, q_in.as_ref())?,
            )
        } else {
            self.linear_triple_rows(
                x,
                (&format!("{p}.q_proj.weight"), &format!("{g}.attn_q.weight")),
                (&format!("{p}.k_proj.weight"), &format!("{g}.attn_k.weight")),
                (&format!("{p}.v_proj.weight"), &format!("{g}.attn_v.weight")),
            )?
        };
        let ih = self.config.indexer_n_heads as i64;
        let id = self.config.indexer_head_dim as i64;
        let (iq, ik) = if self.gguf() {
            if !need_indexer_q {
                let ik = if q_in.is_some() {
                    self.weights.linear_with_quantized(
                        &format!("{g}.indexer.k_proj.weight"),
                        x,
                        q_in.as_ref(),
                    )?
                } else {
                    self.linear_rows(x, "", &format!("{g}.indexer.k_proj.weight"))?
                };
                let iq = MxArray::zeros(&[1, x.shape_at(1)?, 0], Some(x.dtype()?))?;
                (iq, ik)
            } else if q_in.is_some() {
                (
                    self.weights.linear_with_quantized(
                        &format!("{g}.indexer.q_proj.weight"),
                        x,
                        q_in.as_ref(),
                    )?,
                    self.weights.linear_with_quantized(
                        &format!("{g}.indexer.k_proj.weight"),
                        x,
                        q_in.as_ref(),
                    )?,
                )
            } else {
                self.linear_pair_rows(
                    x,
                    ("", &format!("{g}.indexer.q_proj.weight")),
                    ("", &format!("{g}.indexer.k_proj.weight")),
                )?
            }
        } else {
            let hf_key = format!("{p}.indexer.index_qk_proj.weight");
            let full_key = self.key(&hf_key, "");
            if !need_indexer_q
                && let Some(k_bank) = self.weights.resident_dense_row_slice(
                    &full_key,
                    (ih * id) as usize,
                    id as usize,
                )?
            {
                let count = x.shape_at(1)?;
                let ik = if self.verification.is_none() || count == 1 || count >= 5 {
                    k_bank.linear(x)?
                } else {
                    let width = x.shape()?.last().copied().unwrap_or(0);
                    let row_exact_batched = (crate::accelerator::cuda_ops_available()
                        && (2..=16).contains(&count)
                        && x.dtype()? == DType::BFloat16
                        && width >= 256
                        && width % 16 == 0
                        && k_bank.bf16_matrix()?.is_some())
                        || (!crate::accelerator::cuda_ops_available()
                            && crate::engine::persistence::compiled_forward_backend_available()
                            && (2..=16).contains(&count)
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
                let qk = self.linear_rows(x, &hf_key, "")?;
                (
                    qk.slice_axis(2, 0, ih * id)?,
                    qk.slice_axis(2, ih * id, (ih + 1) * id)?,
                )
            }
        };
        Ok(AttentionProjections { qg, k, v, iq, ik })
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
        let p = format!("layers.{i}.mlp");
        let g = format!("blk.{i}");
        let q_in = if self.verification.is_none() {
            crate::kernels::qwen4::metal::QuantizedPrefillInput::try_new(x)?
        } else {
            None
        };
        let activation = if q_in.is_some() {
            let gate_key = self.key(
                &format!("{p}.shared_expert.gate_proj.weight"),
                &format!("{g}.ffn_gate_shexp.weight"),
            );
            let up_key = self.key(
                &format!("{p}.shared_expert.up_proj.weight"),
                &format!("{g}.ffn_up_shexp.weight"),
            );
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
            let (gate, up) = self.linear_pair_rows(
                x,
                (
                    &format!("{p}.shared_expert.gate_proj.weight"),
                    &format!("{g}.ffn_gate_shexp.weight"),
                ),
                (
                    &format!("{p}.shared_expert.up_proj.weight"),
                    &format!("{g}.ffn_up_shexp.weight"),
                ),
            )?;
            math::swiglu(&gate, &up)?
        };
        let shared = self.linear_rows(
            &activation,
            &format!("{p}.shared_expert.down_proj.weight"),
            &format!("{g}.ffn_down_shexp.weight"),
        )?;
        drop(activation);
        let gate = match precomputed_gate {
            Some(g) => g.clone(),
            None => self.linear_rows(
                x,
                &format!("{p}.shared_expert_gate.weight"),
                &format!("{g}.ffn_gate_inp_shexp.weight"),
            )?,
        };
        Ok((shared, gate))
    }
}

#[cfg(test)]
mod step6a_tests {
    use super::*;

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn err_stats(got: &[f32], expected: &[f32]) -> (f32, f32) {
        assert_eq!(got.len(), expected.len());
        let mut max_abs = 0.0f32;
        let mut sum_sq_err = 0.0f64;
        let mut sum_sq_ref = 0.0f64;
        for (&a, &b) in got.iter().zip(expected.iter()) {
            assert!(a.is_finite(), "non-finite got value: {a}");
            assert!(b.is_finite(), "non-finite ref value: {b}");
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_sq_err += (d as f64) * (d as f64);
            sum_sq_ref += (b as f64) * (b as f64);
        }
        let rel_l2 = if sum_sq_ref > 0.0 {
            (sum_sq_err / sum_sq_ref).sqrt() as f32
        } else {
            max_abs
        };
        (max_abs, rel_l2)
    }

    #[test]
    fn step6a_gdn_chunked_wy_nax_parity() {
        use crate::kernels::qwen4::metal as km;
        if !crate::accelerator::host_has_metal()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        let eps: f32 = 1e-6;
        let kd: usize = 128;
        let dv: usize = 128;

        for (hk, hv, tiled_heads, sigmoid_gate, ab_bf16) in [
            (16usize, 32usize, true, true, true),
            (16usize, 48usize, true, true, true),
            (16usize, 32usize, false, false, false),
            (16usize, 48usize, false, true, false),
        ] {
            let width = (2 * hk + hv) * kd;
            let v_width = hv * dv;
            let conv_w =
                MxArray::from_float32(&det_f32(width * 4, 11, 0.25), &[width as i64, 4]).unwrap();
            // Realistic negative decay scales spanning [-5.0, -0.001].
            let scale_vals: Vec<f32> = (0..hv)
                .map(|h| {
                    let frac = (h as f32) / ((hv - 1).max(1) as f32);
                    -(0.001f32 * (5000.0f32).powf(frac))
                })
                .collect();
            let scale = MxArray::from_float32(&scale_vals, &[hv as i64]).unwrap();
            let dt = MxArray::from_float32(&det_f32(hv, 23, 0.5), &[hv as i64]).unwrap();
            let norm_w = MxArray::from_float32(
                &det_f32(dv, 29, 0.2)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
                &[dv as i64],
            )
            .unwrap();
            // Large non-zero initial state S_0 (amplitude ~3.0) + non-zero conv history.
            let state_0 = MxArray::from_float32(
                &det_f32(hv * dv * kd, 37, 3.0),
                &[1, hv as i64, dv as i64, kd as i64],
            )
            .unwrap();
            let hist_0 = MxArray::from_float32(&det_f32(3 * width, 41, 0.4), &[3, width as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let lengths: &[usize] = if tiled_heads && sigmoid_gate {
                &[64, 100, 137, 512, 1024]
            } else {
                &[64, 137]
            };
            for &t in lengths {
                let qkv = MxArray::from_float32(
                    &det_f32(t * width, 101 + t as u64, 0.5),
                    &[1, t as i64, width as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let z = MxArray::from_float32(
                    &det_f32(t * v_width, 131 + t as u64, 0.5),
                    &[1, t as i64, v_width as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let a_raw = MxArray::from_float32(
                    &det_f32(t * hv, 151 + t as u64, 1.0),
                    &[1, t as i64, hv as i64],
                )
                .unwrap();
                let b_raw = MxArray::from_float32(
                    &det_f32(t * hv, 173 + t as u64, 1.5),
                    &[1, t as i64, hv as i64],
                )
                .unwrap();
                let a = if ab_bf16 {
                    a_raw.astype(DType::BFloat16).unwrap()
                } else {
                    a_raw
                };
                let b = if ab_bf16 {
                    b_raw.astype(DType::BFloat16).unwrap()
                } else {
                    b_raw
                };

                let (nax_y, nax_s, nax_h) = {
                    let res = km::gdn_prefill_fused(
                        &qkv,
                        &z,
                        &a,
                        &b,
                        &conv_w,
                        &scale,
                        &dt,
                        &norm_w,
                        Some(&state_0),
                        Some(&hist_0),
                        eps,
                        tiled_heads,
                        sigmoid_gate,
                    )
                    .unwrap()
                    .expect("gdn_prefill_fused NAX must succeed");
                    res.0.eval();
                    res.1.eval();
                    res.2.eval();
                    res
                };

                let (seq_y, seq_s, seq_h) = {
                    let res = km::gdn_prefill_fused_force_non_nax(
                        &qkv,
                        &z,
                        &a,
                        &b,
                        &conv_w,
                        &scale,
                        &dt,
                        &norm_w,
                        Some(&state_0),
                        Some(&hist_0),
                        eps,
                        tiled_heads,
                        sigmoid_gate,
                    )
                    .unwrap()
                    .expect("gdn_prefill_fused sequential fallback must succeed");
                    res.0.eval();
                    res.1.eval();
                    res.2.eval();
                    res
                };

                assert_eq!(
                    &*nax_h.to_float32().unwrap(),
                    &*seq_h.to_float32().unwrap(),
                    "conv history mismatch ({hk},{hv}) T={t}"
                );
                let (y_max, y_rel) =
                    err_stats(&nax_y.to_float32().unwrap(), &seq_y.to_float32().unwrap());
                let (s_max, s_rel) =
                    err_stats(&nax_s.to_float32().unwrap(), &seq_s.to_float32().unwrap());
                eprintln!(
                    "[PARITY] GDN WY NAX ({hk},{hv}) T={t} tiled={tiled_heads} sig={sigmoid_gate}: y_max={y_max:.5} y_rel={y_rel:.5} s_max={s_max:.5} s_rel={s_rel:.5}"
                );
                assert!(
                    y_rel < 5e-3 && y_max < 5e-2,
                    "GDN WY NAX y mismatch ({hk},{hv}) T={t} tiled={tiled_heads} sig={sigmoid_gate}: max={y_max} rel={y_rel}"
                );
                assert!(
                    s_rel < 1e-3 && s_max < 1e-2,
                    "GDN WY NAX state mismatch ({hk},{hv}) T={t} tiled={tiled_heads} sig={sigmoid_gate}: max={s_max} rel={s_rel}"
                );
            }
        }

        // Multi-chunk state carry + extreme negative decay (g_log down to -60):
        // split T=274 into two T=137 chunks and compare against single T=274 + sequential.
        let (hk, hv) = (16usize, 32usize);
        let width = (2 * hk + hv) * kd;
        let v_width = hv * dv;
        let conv_w =
            MxArray::from_float32(&det_f32(width * 4, 211, 0.25), &[width as i64, 4]).unwrap();
        let extreme_scale: Vec<f32> = (0..hv)
            .map(|h| {
                if h % 4 == 0 {
                    -30.0
                } else {
                    -0.05 * ((h % 7 + 1) as f32)
                }
            })
            .collect();
        let scale = MxArray::from_float32(&extreme_scale, &[hv as i64]).unwrap();
        let dt = MxArray::from_float32(&vec![1.5f32; hv], &[hv as i64]).unwrap();
        let norm_w = MxArray::ones(&[dv as i64], Some(DType::Float32)).unwrap();
        let state_0 = MxArray::from_float32(
            &det_f32(hv * dv * kd, 223, 5.0),
            &[1, hv as i64, dv as i64, kd as i64],
        )
        .unwrap();
        let hist_0 = MxArray::from_float32(&det_f32(3 * width, 227, 0.3), &[3, width as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let t_tot = 274usize;
        let qkv = MxArray::from_float32(
            &det_f32(t_tot * width, 229, 0.4),
            &[1, t_tot as i64, width as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let z = MxArray::from_float32(
            &det_f32(t_tot * v_width, 233, 0.4),
            &[1, t_tot as i64, v_width as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let a = MxArray::from_float32(
            &det_f32(t_tot * hv, 239, 1.0),
            &[1, t_tot as i64, hv as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let b = MxArray::from_float32(
            &det_f32(t_tot * hv, 241, 1.2),
            &[1, t_tot as i64, hv as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

        let (full_y, full_s, full_h) = km::gdn_prefill_fused(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            Some(&state_0),
            Some(&hist_0),
            eps,
            true,
            true,
        )
        .unwrap()
        .unwrap();
        let (y0, s0, h0) = km::gdn_prefill_fused(
            &qkv.slice_axis(1, 0, 137).unwrap(),
            &z.slice_axis(1, 0, 137).unwrap(),
            &a.slice_axis(1, 0, 137).unwrap(),
            &b.slice_axis(1, 0, 137).unwrap(),
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            Some(&state_0),
            Some(&hist_0),
            eps,
            true,
            true,
        )
        .unwrap()
        .unwrap();
        let (y1, s1, h1) = km::gdn_prefill_fused(
            &qkv.slice_axis(1, 137, 274).unwrap(),
            &z.slice_axis(1, 137, 274).unwrap(),
            &a.slice_axis(1, 137, 274).unwrap(),
            &b.slice_axis(1, 137, 274).unwrap(),
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            Some(&s0),
            Some(&h0),
            eps,
            true,
            true,
        )
        .unwrap()
        .unwrap();
        let cat_y = MxArray::concatenate(&y0, &y1, 1).unwrap();
        let (cy_max, cy_rel) =
            err_stats(&cat_y.to_float32().unwrap(), &full_y.to_float32().unwrap());
        let (cs_max, cs_rel) = err_stats(&s1.to_float32().unwrap(), &full_s.to_float32().unwrap());
        assert_eq!(&*h1.to_float32().unwrap(), &*full_h.to_float32().unwrap());
        assert!(
            cy_rel < 5e-3 && cy_max < 3e-2,
            "multi-chunk carry y mismatch: max={cy_max} rel={cy_rel}"
        );
        assert!(
            cs_rel < 1e-3 && cs_max < 1e-2,
            "multi-chunk carry state mismatch: max={cs_max} rel={cs_rel}"
        );

        // Batched GPU microbenchmark: NAX Chunked WY vs sequential scan at T=512, 1024, 2048
        // on both (16, 32) and (16, 48). Chains 15 consecutive layers in one eval_arrays()
        // so Metal CB submission overhead does not pollute kernel timings.
        for &(b_hk, b_hv) in &[(16usize, 32usize), (16, 48)] {
            let b_width = (2 * b_hk + b_hv) * kd;
            let b_v_width = b_hv * dv;
            let b_conv_w =
                MxArray::from_float32(&det_f32(b_width * 4, 251, 0.25), &[b_width as i64, 4])
                    .unwrap();
            let b_scale_vals: Vec<f32> = (0..b_hv)
                .map(|h| {
                    let frac = (h as f32) / ((b_hv - 1).max(1) as f32);
                    -(0.001f32 * (5000.0f32).powf(frac))
                })
                .collect();
            let b_scale = MxArray::from_float32(&b_scale_vals, &[b_hv as i64]).unwrap();
            let b_dt = MxArray::from_float32(&det_f32(b_hv, 257, 0.5), &[b_hv as i64]).unwrap();
            let b_norm_w = MxArray::ones(&[dv as i64], Some(DType::Float32)).unwrap();
            let b_state_0 = MxArray::from_float32(
                &det_f32(b_hv * dv * kd, 263, 1.0),
                &[1, b_hv as i64, dv as i64, kd as i64],
            )
            .unwrap();
            let b_hist_0 =
                MxArray::from_float32(&det_f32(3 * b_width, 269, 0.3), &[3, b_width as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            b_conv_w.eval();
            b_scale.eval();
            b_dt.eval();
            b_norm_w.eval();
            b_state_0.eval();
            b_hist_0.eval();

            for &t_bench in &[512usize, 1024, 2048] {
                let qkv_b = MxArray::from_float32(
                    &det_f32(t_bench * b_width, 301 + t_bench as u64, 0.4),
                    &[1, t_bench as i64, b_width as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let z_b = MxArray::from_float32(
                    &det_f32(t_bench * b_v_width, 311 + t_bench as u64, 0.4),
                    &[1, t_bench as i64, b_v_width as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let a_b = MxArray::from_float32(
                    &det_f32(t_bench * b_hv, 317 + t_bench as u64, 0.8),
                    &[1, t_bench as i64, b_hv as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let b_b = MxArray::from_float32(
                    &det_f32(t_bench * b_hv, 331 + t_bench as u64, 1.0),
                    &[1, t_bench as i64, b_hv as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                qkv_b.eval();
                z_b.eval();
                a_b.eval();
                b_b.eval();

                let batch_layers = 15usize;
                let (bench_nax_y, bench_nax_s, nax_us) = {
                    let warm = km::gdn_prefill_fused(
                        &qkv_b,
                        &z_b,
                        &a_b,
                        &b_b,
                        &b_conv_w,
                        &b_scale,
                        &b_dt,
                        &b_norm_w,
                        Some(&b_state_0),
                        Some(&b_hist_0),
                        eps,
                        true,
                        true,
                    )
                    .unwrap()
                    .unwrap();
                    MxArray::eval_arrays(&[&warm.0, &warm.1, &warm.2]).unwrap();
                    let t0 = std::time::Instant::now();
                    let mut st = b_state_0.clone();
                    let mut hs = b_hist_0.clone();
                    let mut ys = Vec::with_capacity(batch_layers);
                    for _ in 0..batch_layers {
                        let r = km::gdn_prefill_fused(
                            &qkv_b,
                            &z_b,
                            &a_b,
                            &b_b,
                            &b_conv_w,
                            &b_scale,
                            &b_dt,
                            &b_norm_w,
                            Some(&st),
                            Some(&hs),
                            eps,
                            true,
                            true,
                        )
                        .unwrap()
                        .unwrap();
                        ys.push(r.0);
                        st = r.1;
                        hs = r.2;
                    }
                    let mut refs: Vec<&MxArray> = ys.iter().collect();
                    refs.push(&st);
                    refs.push(&hs);
                    MxArray::eval_arrays(&refs).unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / (batch_layers as f64);
                    (warm.0, warm.1, us)
                };
                let (bench_seq_y, bench_seq_s, seq_us) = {
                    let warm = km::gdn_prefill_fused_force_non_nax(
                        &qkv_b,
                        &z_b,
                        &a_b,
                        &b_b,
                        &b_conv_w,
                        &b_scale,
                        &b_dt,
                        &b_norm_w,
                        Some(&b_state_0),
                        Some(&b_hist_0),
                        eps,
                        true,
                        true,
                    )
                    .unwrap()
                    .unwrap();
                    MxArray::eval_arrays(&[&warm.0, &warm.1, &warm.2]).unwrap();
                    let t0 = std::time::Instant::now();
                    let mut st = b_state_0.clone();
                    let mut hs = b_hist_0.clone();
                    let mut ys = Vec::with_capacity(batch_layers);
                    for _ in 0..batch_layers {
                        let r = km::gdn_prefill_fused_force_non_nax(
                            &qkv_b,
                            &z_b,
                            &a_b,
                            &b_b,
                            &b_conv_w,
                            &b_scale,
                            &b_dt,
                            &b_norm_w,
                            Some(&st),
                            Some(&hs),
                            eps,
                            true,
                            true,
                        )
                        .unwrap()
                        .unwrap();
                        ys.push(r.0);
                        st = r.1;
                        hs = r.2;
                    }
                    let mut refs: Vec<&MxArray> = ys.iter().collect();
                    refs.push(&st);
                    refs.push(&hs);
                    MxArray::eval_arrays(&refs).unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / (batch_layers as f64);
                    (warm.0, warm.1, us)
                };
                let (y_max, y_rel) = err_stats(
                    &bench_nax_y.to_float32().unwrap(),
                    &bench_seq_y.to_float32().unwrap(),
                );
                let (s_max, s_rel) = err_stats(
                    &bench_nax_s.to_float32().unwrap(),
                    &bench_seq_s.to_float32().unwrap(),
                );
                eprintln!(
                    "[BENCH] GDN ({b_hk},{b_hv}) T={t_bench}: WY-NAX={nax_us:.1} us/L ({:.2} ms x30L) vs Seq={seq_us:.1} us/L ({:.2} ms x30L) => {:.2}x | y_rel={y_rel:.5} s_rel={s_rel:.5}",
                    nax_us * 30.0 / 1000.0,
                    seq_us * 30.0 / 1000.0,
                    seq_us / nax_us
                );
                assert!(
                    y_rel < 5e-3 && y_max < 5e-2,
                    "({b_hk},{b_hv}) T={t_bench} y mismatch: max={y_max} rel={y_rel}"
                );
                assert!(
                    s_rel < 1e-3 && s_max < 1e-2,
                    "({b_hk},{b_hv}) T={t_bench} state mismatch: max={s_max} rel={s_rel}"
                );
            }
        }
    }

    #[test]
    fn step6a_paged_indexer_select_m256_and_10k_decode_parity() {
        use crate::kernels::qwen4::metal as km;
        if !crate::accelerator::host_has_metal()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        let heads = 4usize;
        let dim = 128usize;
        let topk = 512usize;
        let rows_per_page = 8usize; // page_size=32, ratio=4
        let scale = 1.0f32 / (dim as f32).sqrt();

        // Build a 700-page index plane (5600 blocks = 22.4K ctx) with non-trivial page permutation.
        let num_pages = 700usize;
        let plane_raw = MxArray::from_float32(
            &det_f32(num_pages * rows_per_page * dim, 401, 0.5),
            &[num_pages as i64, rows_per_page as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let plane_f32 = plane_raw.to_float32().unwrap().to_vec();
        // Reverse-interleaved physical page mapping to stress non-identity block_tables.
        let bt_vals: Vec<i32> = (0..num_pages)
            .map(|p| ((p * 17 + 13) % num_pages) as i32)
            .collect();
        let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

        let cpu_select_row = |q_row: &[f32], nb: usize| -> (Vec<i32>, Vec<f32>) {
            let mut scored: Vec<(f32, i32)> = (0..nb)
                .map(|blk| {
                    let page_idx = blk / rows_per_page;
                    let slot = blk % rows_per_page;
                    let phys = bt_vals[page_idx] as usize;
                    let k_off = (phys * rows_per_page + slot) * dim;
                    let k = &plane_f32[k_off..k_off + dim];
                    let mut s = 0.0f32;
                    for h in 0..heads {
                        let q = &q_row[h * dim..(h + 1) * dim];
                        let mut dot = 0.0f32;
                        for d in 0..dim {
                            dot += q[d] * k[d];
                        }
                        if dot > 0.0 {
                            s += dot;
                        }
                    }
                    (s * scale, blk as i32)
                })
                .collect();
            let all_scores: Vec<f32> = scored.iter().map(|&(s, _)| s).collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut top: Vec<i32> = scored.into_iter().take(topk).map(|(_, id)| id).collect();
            top.sort_unstable();
            (top, all_scores)
        };

        for &(m, nb) in &[(1usize, 2500usize), (1, 5000), (256, 2500), (300, 900)] {
            let iq = MxArray::from_float32(
                &det_f32(m * heads * dim, 503 + (m * 31 + nb) as u64, 0.5),
                &[m as i64, heads as i64, dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let r2l = MxArray::zeros(&[m as i64], Some(DType::Int32)).unwrap();
            let nb_vals: Vec<i32> = (0..m)
                .map(|r| {
                    if m == 1 {
                        nb as i32
                    } else {
                        ((nb - m + r + 1).max(topk + 1)) as i32
                    }
                })
                .collect();
            let max_nb = *nb_vals.iter().max().unwrap() as usize;
            let nb_arr = MxArray::from_int32(&nb_vals, &[m as i64]).unwrap();

            let sel = km::paged_indexer_select(&iq, &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
                .unwrap()
                .expect("paged_indexer_select must succeed on Metal");
            let got_all = sel.to_int32().unwrap().to_vec();
            let iq_f32 = iq.to_float32().unwrap().to_vec();

            // Check structural invariants on EVERY row, and score/set parity against CPU reference
            // on sampled rows (all rows for M=1; first/mid/last + tile boundary 255/256 for M>=256).
            let check_rows: Vec<usize> = if m == 1 {
                vec![0]
            } else {
                let mut v = vec![0, 1, 7, 63, 64, 127, 255];
                if m > 256 {
                    v.extend([256, 257, m - 1]);
                } else {
                    v.push(m - 1);
                }
                v.retain(|&r| r < m);
                v.sort_unstable();
                v.dedup();
                v
            };
            for r in 0..m {
                let row_ids = &got_all[r * topk..(r + 1) * topk];
                let row_nb = nb_vals[r];
                for j in 0..topk {
                    assert!(
                        row_ids[j] >= 0 && row_ids[j] < row_nb,
                        "M={m} nb={nb} r={r} j={j}: out-of-range id {} (row_nb={row_nb})",
                        row_ids[j]
                    );
                    if j > 0 {
                        assert!(
                            row_ids[j] > row_ids[j - 1],
                            "M={m} nb={nb} r={r} j={j}: not strictly ascending ({} <= {})",
                            row_ids[j],
                            row_ids[j - 1]
                        );
                    }
                }
            }
            for r in check_rows {
                let row_ids = &got_all[r * topk..(r + 1) * topk];
                let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
                let (ref_ids, all_scores) = cpu_select_row(q_row, nb_vals[r] as usize);
                let got_sum: f64 = row_ids
                    .iter()
                    .map(|&id| all_scores[id as usize] as f64)
                    .sum();
                let ref_sum: f64 = ref_ids
                    .iter()
                    .map(|&id| all_scores[id as usize] as f64)
                    .sum();
                let rel = ((got_sum - ref_sum).abs() / ref_sum.abs().max(1e-6)) as f32;
                assert!(
                    rel < 1e-4,
                    "M={m} nb={nb} r={r}: topk score sum mismatch got={got_sum} ref={ref_sum} rel={rel}"
                );
                if m == 1 {
                    let mismatch = row_ids
                        .iter()
                        .zip(ref_ids.iter())
                        .filter(|(a, b)| a != b)
                        .count();
                    assert!(
                        mismatch <= 2,
                        "M=1 nb={nb}: too many boundary index diffs ({mismatch}) vs CPU FP32"
                    );
                }
            }

            if (m == 1 && (nb == 2500 || nb == 5000)) || (m == 256 && nb == 2500) {
                let batch = if m == 1 { 40usize } else { 10usize };
                let iqs: Vec<MxArray> = (0..batch)
                    .map(|k| {
                        let arr = MxArray::from_float32(
                            &det_f32(m * heads * dim, 900 + (k * 97 + m * 13 + nb) as u64, 0.5),
                            &[m as i64, heads as i64, dim as i64],
                        )
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                        arr.eval();
                        arr
                    })
                    .collect();
                let warm =
                    km::paged_indexer_select(&iqs[0], &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
                        .unwrap()
                        .unwrap();
                warm.eval();
                let t0 = std::time::Instant::now();
                let outs: Vec<MxArray> = iqs
                    .iter()
                    .map(|q_k| {
                        km::paged_indexer_select(q_k, &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
                            .unwrap()
                            .unwrap()
                    })
                    .collect();
                let refs: Vec<&MxArray> = outs.iter().collect();
                MxArray::eval_arrays(&refs).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / (batch as f64);
                eprintln!(
                    "[BENCH-GPU] paged_indexer_select M={m} nb={nb}: {us:.1} us/layer ({:.2} ms x10L)",
                    us * 10.0 / 1000.0
                );
            }
        }

        // Benchmark 10K-ctx AR decode `paged_qsa_attention_gated_batch` (M=1, pos=10000, topk=512, 35B shape).
        {
            let num_q_heads = 16i64;
            let num_kv_heads = 2i64;
            let hd = 256i64;
            let page_size = 32i64;
            let num_kv_pages = 320i64; // 10240 tokens
            let q = MxArray::from_float32(
                &det_f32((num_q_heads * hd) as usize, 601, 0.3),
                &[1, num_q_heads, 1, hd],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let qg = MxArray::from_float32(
                &det_f32((num_q_heads * 2 * hd) as usize, 607, 0.3),
                &[1, 1, num_q_heads * 2 * hd],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let k_pool_q8 = MxArray::from_float32(
                &det_f32(
                    (num_kv_pages * num_kv_heads * page_size * hd) as usize,
                    613,
                    60.0,
                ),
                &[num_kv_pages, num_kv_heads, page_size, hd],
            )
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
            let v_pool_q8 = MxArray::from_float32(
                &det_f32(
                    (num_kv_pages * num_kv_heads * page_size * hd) as usize,
                    617,
                    60.0,
                ),
                &[num_kv_pages, num_kv_heads, page_size, hd],
            )
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
            let k_scales = MxArray::from_float32(
                &vec![0.01f32; (num_kv_pages * num_kv_heads * page_size) as usize],
                &[num_kv_pages, num_kv_heads, page_size],
            )
            .unwrap();
            let v_scales = k_scales.clone();
            let kv_bt_vals: Vec<i32> = (0..num_kv_pages as usize)
                .map(|p| ((p * 29 + 7) % (num_kv_pages as usize)) as i32)
                .collect();
            let kv_bt = MxArray::from_int32(&kv_bt_vals, &[1, num_kv_pages]).unwrap();
            let r2l = MxArray::zeros(&[1], Some(DType::Int32)).unwrap();
            let qends = MxArray::from_int32(&[10001], &[1]).unwrap();
            let sel_vals: Vec<i32> = (0..512).map(|k| k * 4 + (k % 3)).collect();
            let sel_arr = MxArray::from_int32(&sel_vals, &[1, 512]).unwrap();
            let dense = MxArray::zeros(&[1], Some(DType::Int32)).unwrap();
            let scale_qsa = (hd as f32).powf(-0.5);
            let warm = km::paged_qsa_attention_gated_batch(
                &q,
                &k_pool_q8,
                &v_pool_q8,
                &k_scales,
                &v_scales,
                &kv_bt,
                &r2l,
                &qends,
                &sel_arr,
                &dense,
                scale_qsa,
                page_size as usize,
                4,
                &qg,
                km::PAGED_QSA_GATE_INTERLEAVED_QG,
            )
            .unwrap()
            .expect("paged_qsa_attention_gated_batch must run on Metal");
            warm.eval();
            let batch = 40usize;
            let qs: Vec<MxArray> = (0..batch)
                .map(|k| {
                    let arr = MxArray::from_float32(
                        &det_f32((num_q_heads * hd) as usize, 1201 + k as u64 * 17, 0.3),
                        &[1, num_q_heads, 1, hd],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    arr.eval();
                    arr
                })
                .collect();
            let t0 = std::time::Instant::now();
            let outs: Vec<MxArray> = qs
                .iter()
                .map(|qk| {
                    km::paged_qsa_attention_gated_batch(
                        qk,
                        &k_pool_q8,
                        &v_pool_q8,
                        &k_scales,
                        &v_scales,
                        &kv_bt,
                        &r2l,
                        &qends,
                        &sel_arr,
                        &dense,
                        scale_qsa,
                        page_size as usize,
                        4,
                        &qg,
                        km::PAGED_QSA_GATE_INTERLEAVED_QG,
                    )
                    .unwrap()
                    .unwrap()
                })
                .collect();
            let refs: Vec<&MxArray> = outs.iter().collect();
            MxArray::eval_arrays(&refs).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / (batch as f64);
            eprintln!(
                "[BENCH-GPU] paged_qsa_attention_gated_batch Q8 M=1 pos=10000 topk=512 (35B): {us:.1} us/layer ({:.2} ms x10L)",
                us * 10.0 / 1000.0
            );
        }
    }

    #[test]
    fn step6a_skip_indexer_q_proj_when_not_sparse_parity() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4-exp/bf16/model.gguf");
        let store = crate::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
        let c = crate::models::qwen4_exp::gguf::config(&store).unwrap();
        let mut decoder = Decoder::new(c, store).unwrap();
        assert!(decoder.gguf(), "bf16/model.gguf fixture must be GGUF");
        let qsa_layer = (0..decoder.config.num_hidden_layers)
            .find(|&i| !decoder.config.linear(i))
            .expect("fixture must contain at least one QSA layer");
        let h = decoder.config.hidden_size as i64;
        let t = decoder.config.indexer_budget.clamp(1, 4);
        assert!(
            t <= decoder.config.indexer_budget,
            "test window must fit within indexer_budget"
        );
        let x = MxArray::from_float32(&det_f32(t * h as usize, 701, 0.3), &[1, t as i64, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // 1. Default `attention_projections` skips `indexer.q_proj` when `base + t <= indexer_budget`.
        let proj_skip = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_skip.iq.shape_at(2).unwrap(),
            0,
            "iq must be empty when !sparse"
        );
        let proj_full = decoder
            .attention_projections_with_indexer_q(&x, qsa_layer, true)
            .unwrap();
        assert_eq!(
            proj_full.iq.shape_at(2).unwrap(),
            (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64
        );
        assert_eq!(
            &*proj_skip.ik.to_float32().unwrap(),
            &*proj_full.ik.to_float32().unwrap(),
            "ik must be bit-identical when skipping indexer.q_proj"
        );
        // `AttentionProjections::row` must handle the empty `[1, t, 0]` `iq` placeholder cleanly.
        let row0 = proj_skip.row(0).unwrap();
        assert_eq!(&*row0.iq.shape().unwrap(), &[1, 1, 0]);

        // 2. `attention_window` produces bit-identical attention outputs & index keys when `!sparse`.
        let mut cache_skip = LayerCache::default();
        let mut cache_full = LayerCache::default();
        // Run with non-paged flat KV so both calls start from clean identical state.
        decoder.paged = None;
        let out_skip = decoder
            .attention_window(&x, qsa_layer, &mut cache_skip, &proj_skip)
            .unwrap()
            .expect("attention_window must run on BF16");
        let out_full = decoder
            .attention_window(&x, qsa_layer, &mut cache_full, &proj_full)
            .unwrap()
            .expect("attention_window must run on BF16");
        assert_eq!(
            &*out_skip.to_float32().unwrap(),
            &*out_full.to_float32().unwrap(),
            "attention_window output must be bit-identical when skipping indexer.q_proj"
        );
        assert_eq!(
            &*cache_skip
                .active_index_keys()
                .unwrap()
                .unwrap()
                .to_float32()
                .unwrap(),
            &*cache_full
                .active_index_keys()
                .unwrap()
                .unwrap()
                .to_float32()
                .unwrap(),
            "index keys must be bit-identical when skipping indexer.q_proj"
        );

        // 3. Once `base + t > indexer_budget`, `attention_projections` computes full `iq`,
        //    and `attention_window` rejects an empty `iq` placeholder cleanly.
        decoder.history.resize(decoder.config.indexer_budget, 0u32);
        let proj_sparse = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_sparse.iq.shape_at(2).unwrap(),
            (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64,
            "iq must be populated once base + t > indexer_budget"
        );
        let mut cache_err = LayerCache::default();
        assert!(
            decoder
                .attention_window(&x, qsa_layer, &mut cache_err, &proj_skip)
                .is_err(),
            "sparse attention_window must error if given empty iq"
        );
    }

    #[test]
    fn paged_indexer_q_proj_accounts_for_page_table_and_unaligned_budget() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4-exp/bf16/paged/model.gguf");

        // Case 1: non-page-aligned `indexer_budget = 1028`, `ratio = 4` (`topk = 257`),
        // 32-token pages (`blocks_per_page = 8`).
        // At pos=1024 (`history.len() = 1024`, `rows = 1`), `1025 <= 1028` (`!sparse`),
        // yet `1025.div_ceil(32) = 33` pages (`33 * 8 = 264 > 257 = topk`), so CUDA's
        // page-table predicate triggers indexer scoring and `iq` must be populated.
        {
            let store =
                crate::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
            let mut c = crate::models::qwen4_exp::gguf::config(&store).unwrap();
            c.indexer_compress_ratio = 4;
            c.indexer_budget = 1028;
            c.max_position_embeddings = 2048;
            let mut adapter = crate::models::qwen4_exp::paged::create_with_blocks(&c, 64, 64)
                .expect("paged adapter");
            assert_eq!(adapter.block_size(), 32);
            adapter.begin_request(1).unwrap();
            adapter.record_tokens(&vec![0u32; 1024]).unwrap(); // 32 pages -> 256 blocks <= 257
            let mut decoder = Decoder::new(c, store).unwrap();
            decoder.paged = Some(adapter);
            let qsa_layer = (0..decoder.config.num_hidden_layers)
                .find(|&i| !decoder.config.linear(i))
                .expect("fixture must contain at least one QSA layer");
            let h = decoder.config.hidden_size as i64;
            let expected_iq_dim =
                (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64;
            let x = MxArray::from_float32(&det_f32(h as usize, 709, 0.3), &[1, 1, h])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            // At pos=1023 (`history.len() = 1023`, `rows = 1`), 32 pages fit within topk=257.
            decoder.history.resize(1023, 0u32);
            let proj_fit = decoder.attention_projections(&x, qsa_layer).unwrap();
            assert_eq!(
                proj_fit.iq.shape_at(2).unwrap(),
                0,
                "32 pages (256 blocks <= 257) should still skip indexer.q_proj"
            );

            // At pos=1024 (`history.len() = 1024`, `rows = 1`), 1025 <= 1028 (!sparse)
            // still needs 33 pages (264 blocks > 257).
            decoder.history.resize(1024, 0u32);
            let proj_page_spill = decoder.attention_projections(&x, qsa_layer).unwrap();
            assert_eq!(
                proj_page_spill.iq.shape_at(2).unwrap(),
                expected_iq_dim,
                "unaligned budget 1028 at pos=1024 spills onto page 33 (264 > 257) and must populate iq"
            );
        }

        // Case 2: page-aligned `indexer_budget = 1024`, `ratio = 4` (`topk = 256`),
        // with reserved lookahead pages (`t.num_blocks() = 33` -> `264 > 256`) while
        // `history.len() + 1 = 1021 <= 1024`.
        {
            let store =
                crate::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
            let mut c = crate::models::qwen4_exp::gguf::config(&store).unwrap();
            c.indexer_compress_ratio = 4;
            c.indexer_budget = 1024;
            c.max_position_embeddings = 2048;
            let mut adapter = crate::models::qwen4_exp::paged::create_with_blocks(&c, 96, 96)
                .expect("paged adapter");
            assert_eq!(adapter.block_size(), 32);
            // Seq 1: 32 blocks (no lookahead spill)
            adapter.begin_request(1).unwrap();
            adapter.record_tokens(&vec![0u32; 1024]).unwrap();
            // Seq 2: 33 blocks (reserved lookahead page past 1024)
            adapter.begin_request(2).unwrap();
            adapter.record_tokens(&vec![0u32; 1025]).unwrap();
            assert_eq!(adapter.block_table().unwrap().num_blocks(), 33);

            let mut decoder = Decoder::new(c, store).unwrap();
            decoder.paged = Some(adapter);
            let qsa_layer = (0..decoder.config.num_hidden_layers)
                .find(|&i| !decoder.config.linear(i))
                .expect("fixture must contain at least one QSA layer");
            let h = decoder.config.hidden_size as i64;
            let expected_iq_dim =
                (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64;
            let x = MxArray::from_float32(&det_f32(h as usize, 711, 0.3), &[1, 1, h])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            decoder.history.resize(1020, 0u32);
            // Seq 2 is active with 33 allocated blocks -> must populate iq despite history=1020.
            let proj_lookahead = decoder.attention_projections(&x, qsa_layer).unwrap();
            assert_eq!(
                proj_lookahead.iq.shape_at(2).unwrap(),
                expected_iq_dim,
                "33 reserved lookahead pages (264 > 256) must populate iq even at history=1020"
            );

            // Switching to seq 1 (32 allocated blocks) skips iq again.
            decoder.paged.as_mut().unwrap().activate_request(1).unwrap();
            let proj_exact = decoder.attention_projections(&x, qsa_layer).unwrap();
            assert_eq!(
                proj_exact.iq.shape_at(2).unwrap(),
                0,
                "32 pages (256 <= 256) at history=1020 should skip indexer.q_proj"
            );
        }
    }

    #[test]
    fn step6a_prefill_4096_caps() {
        if !crate::accelerator::host_has_metal()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        // 1. prefill_routes: 2048 and 4096 admitted, 4097 rejected.
        for rows in [2048i64, 4096] {
            let x = MxArray::zeros(&[1, rows, 512], Some(DType::BFloat16)).unwrap();
            let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(
                unsafe { mlx_sys::mlx_qwen4_prefill_routes(x.as_raw_ptr(), &mut ids, &mut scores) },
                "prefill_routes must accept rows={rows}"
            );
            let ids = MxArray::from_handle(ids, "cap test ids").unwrap();
            let scores = MxArray::from_handle(scores, "cap test scores").unwrap();
            ids.eval();
            scores.eval();
            assert_eq!(&*ids.shape().unwrap(), &[1, rows, 10]);
        }
        {
            let x = MxArray::zeros(&[1, 4097, 512], Some(DType::BFloat16)).unwrap();
            let (mut ids, mut scores) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(!unsafe {
                mlx_sys::mlx_qwen4_prefill_routes(x.as_raw_ptr(), &mut ids, &mut scores)
            });
            assert!(ids.is_null() && scores.is_null());
        }

        // 2. prefill_ple_conv: rows=2048 (2057) and rows=4096 (4105) admitted, 4106 rejected.
        let width = 1024i64;
        let w = MxArray::ones(&[width, 4], Some(DType::Float32)).unwrap();
        for rows in [2048i64, 4096] {
            let full = MxArray::zeros(&[rows + 9, width], Some(DType::BFloat16)).unwrap();
            let raw =
                unsafe { mlx_sys::mlx_qwen4_prefill_ple_conv(full.as_raw_ptr(), w.as_raw_ptr()) };
            assert!(!raw.is_null(), "prefill_ple_conv must accept rows={rows}");
            let out = MxArray::from_handle(raw, "cap test ple conv").unwrap();
            out.eval();
            assert_eq!(&*out.shape().unwrap(), &[1, rows, width]);
        }
        {
            let full = MxArray::zeros(&[4106, width], Some(DType::BFloat16)).unwrap();
            let raw =
                unsafe { mlx_sys::mlx_qwen4_prefill_ple_conv(full.as_raw_ptr(), w.as_raw_ptr()) };
            assert!(raw.is_null());
        }

        // 3. prefill_norm: 2048 and 4096 admitted, 4097 rejected.
        let nw = MxArray::ones(&[width], Some(DType::Float32)).unwrap();
        for rows in [2048i64, 4096] {
            let x = MxArray::zeros(&[1, rows, width], Some(DType::BFloat16)).unwrap();
            let raw =
                unsafe { mlx_sys::mlx_qwen4_prefill_norm(x.as_raw_ptr(), nw.as_raw_ptr(), 1e-6) };
            assert!(!raw.is_null(), "prefill_norm must accept rows={rows}");
            let out = MxArray::from_handle(raw, "cap test norm").unwrap();
            out.eval();
            assert_eq!(&*out.shape().unwrap(), &[1, rows, width]);
        }
        {
            let x = MxArray::zeros(&[1, 4097, width], Some(DType::BFloat16)).unwrap();
            let raw =
                unsafe { mlx_sys::mlx_qwen4_prefill_norm(x.as_raw_ptr(), nw.as_raw_ptr(), 1e-6) };
            assert!(raw.is_null());
        }
    }

    #[test]
    fn gdn_verify_batch_deferred_lanes_zero_ulp_parity_and_rollback_safety() {
        use crate::kernels::qwen4::metal as km;
        if !crate::accelerator::host_has_metal()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        let mk_bf16 = |shape: &[i64], seed: u64, scale: f32| -> MxArray {
            let n = shape.iter().product::<i64>() as usize;
            let arr = MxArray::from_float32(&det_f32(n, seed, scale), shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            arr.eval();
            arr
        };
        let mk_f32 = |shape: &[i64], seed: u64, scale: f32| -> MxArray {
            let n = shape.iter().product::<i64>() as usize;
            let arr = MxArray::from_float32(&det_f32(n, seed, scale), shape).unwrap();
            arr.eval();
            arr
        };
        let assert_f32_bits_eq = |got: &MxArray, exp: &MxArray, label: &str| {
            let g: Vec<u32> = got
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let e: Vec<u32> = exp
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(g, e, "{label}: FP32 bit mismatch");
        };
        let assert_bf16_bits_eq = |got: &MxArray, exp: &MxArray, label: &str| {
            assert_eq!(
                got.to_uint16_native().unwrap(),
                exp.to_uint16_native().unwrap(),
                "{label}: BF16 bit mismatch"
            );
        };

        // Part A: B=1..=4 across (16,48) kc=4, (16,32) kc=4, and (16,48) kc=3 (scalar conv1d).
        let configs: &[(i64, i64, i64, bool)] =
            &[(16, 48, 4, true), (16, 32, 4, false), (16, 48, 3, true)];
        let lane_row_counts = [4i32, 5, 3, 6];
        let lane_prev_counts = [5i32, 4, 6, 5];
        let lane_prev_masks = [0b10101u32, 0u32, 0b1011u32, 0b1111u32];

        for &(hk, hv, kc, tiled) in configs {
            let hist_len = kc - 1;
            let width = (2 * hk + hv) * 128;
            let v_width = hv * 128;
            let conv_w = mk_f32(&[width, kc], 101 + hk as u64 + kc as u64, 0.2);
            let scale = mk_f32(&[hv], 102 + hv as u64, 0.15);
            let dt = mk_f32(&[hv], 103 + hv as u64, 0.2);
            let norm_w = mk_f32(&[128], 104, 0.5);
            let eps = 1e-6;

            for num_lanes in 1..=4usize {
                let mut roffs = Vec::with_capacity(num_lanes + 1);
                let mut proffs_full = Vec::with_capacity(num_lanes + 1);
                let mut proffs_start = Vec::with_capacity(num_lanes);
                let mut pmasks = Vec::with_capacity(num_lanes);
                roffs.push(0i32);
                proffs_full.push(0i32);
                let mut r_cur = 0i32;
                let mut p_cur = 0i32;
                for l in 0..num_lanes {
                    r_cur += lane_row_counts[l];
                    roffs.push(r_cur);
                    let m = lane_prev_masks[l];
                    pmasks.push(m);
                    proffs_start.push(if m != 0 { p_cur } else { 0 });
                    if m != 0 {
                        p_cur += lane_prev_counts[l];
                    }
                    proffs_full.push(p_cur);
                }
                let t_tot = r_cur as i64;
                let p_tot = p_cur.max(1) as i64;

                let qkv = mk_bf16(&[1, t_tot, width], 200 + num_lanes as u64, 0.35);
                let z = mk_bf16(&[1, t_tot, v_width], 210 + num_lanes as u64, 0.35);
                let a = mk_bf16(&[1, t_tot, hv], 220 + num_lanes as u64, 0.25);
                let b = mk_bf16(&[1, t_tot, hv], 230 + num_lanes as u64, 0.25);
                let conv_in = mk_bf16(&[num_lanes as i64, hist_len, width], 240, 0.3);
                let prev_qkv = mk_bf16(&[p_tot, width], 250, 0.3);
                let prev_k = mk_bf16(&[p_tot, hk, 128], 260, 0.3);
                let prev_v = mk_bf16(&[p_tot, hv, 128], 270, 0.3);
                let prev_g = mk_f32(&[p_tot, hv], 280, 0.2);
                let prev_beta = mk_f32(&[p_tot, hv], 290, 0.3);

                let states_in: Vec<MxArray> = (0..num_lanes)
                    .map(|l| mk_f32(&[1, hv, 128, 128], 300 + l as u64 * 17, 0.25))
                    .collect();
                let state_in_snapshots: Vec<Vec<u32>> = states_in
                    .iter()
                    .map(|s| {
                        s.to_float32()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect()
                    })
                    .collect();
                let state_batch = if num_lanes == 1 {
                    states_in[0].clone()
                } else {
                    MxArray::concatenate_many(states_in.iter().collect(), Some(0)).unwrap()
                };
                let roff_arr = MxArray::from_int32(&roffs, &[roffs.len() as i64]).unwrap();
                let proff_arr =
                    MxArray::from_int32(&proffs_full, &[proffs_full.len() as i64]).unwrap();
                let pmask_arr = MxArray::from_uint32(&pmasks, &[pmasks.len() as i64]).unwrap();

                let ref_res = km::gdn_verify_batch_deferred(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    &state_batch,
                    &conv_in,
                    &prev_qkv,
                    &prev_k,
                    &prev_v,
                    &prev_g,
                    &prev_beta,
                    &roff_arr,
                    &proff_arr,
                    &pmask_arr,
                    eps,
                    tiled,
                )
                .unwrap()
                .expect("reference gdn_verify_batch_deferred must succeed");

                let state_refs: Vec<&MxArray> = states_in.iter().collect();
                let cin_idx: Vec<u32> = (0..num_lanes as u32).collect();
                let got_res = km::gdn_verify_batch_deferred_lanes(
                    &qkv,
                    &z,
                    &a,
                    &b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    &state_refs,
                    &conv_in,
                    &prev_qkv,
                    &prev_k,
                    &prev_v,
                    &prev_g,
                    &prev_beta,
                    &roffs,
                    &proffs_start,
                    &pmasks,
                    &cin_idx,
                    eps,
                    tiled,
                )
                .unwrap()
                .expect("gdn_verify_batch_deferred_lanes must succeed");

                let tag = format!("hk={hk} hv={hv} kc={kc} tiled={tiled} B={num_lanes}");
                assert_bf16_bits_eq(&got_res.out, &ref_res.out, &format!("{tag} out"));
                assert_bf16_bits_eq(&got_res.conv_out, &ref_res.conv_out, &format!("{tag} conv"));
                assert_bf16_bits_eq(&got_res.k_tape, &ref_res.k_tape, &format!("{tag} k_tape"));
                assert_bf16_bits_eq(&got_res.v_tape, &ref_res.v_tape, &format!("{tag} v_tape"));
                assert_f32_bits_eq(&got_res.g_tape, &ref_res.g_tape, &format!("{tag} g_tape"));
                assert_f32_bits_eq(
                    &got_res.beta_tape,
                    &ref_res.beta_tape,
                    &format!("{tag} beta_tape"),
                );
                assert_eq!(got_res.state_outs.len(), num_lanes);
                for l in 0..num_lanes {
                    let ref_s_l = ref_res
                        .state_out
                        .slice_axis(0, l as i64, l as i64 + 1)
                        .unwrap();
                    assert_f32_bits_eq(
                        &got_res.state_outs[l],
                        &ref_s_l,
                        &format!("{tag} state_out[{l}]"),
                    );
                    if pmasks[l] == 0 {
                        // Inactive lane aliased state_out must preserve exact input bits.
                        let got_bits: Vec<u32> = got_res.state_outs[l]
                            .to_float32()
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        assert_eq!(
                            got_bits, state_in_snapshots[l],
                            "{tag}: inactive lane {l} state_out diverged from state_in"
                        );
                    }
                    // Rollback safety: every input state_in buffer must remain completely untouched.
                    let after_bits: Vec<u32> = states_in[l]
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert_eq!(
                        after_bits, state_in_snapshots[l],
                        "{tag}: state_in[{l}] mutated in place (rollback unsafe)"
                    );
                }
            }
        }

        // Part B: Lane reorder & drop with indirect `conv_in_lane_idx = [2, 0, 3]`
        // and non-contiguous shared prior-wave `prev_*` offsets `[8, 0, 12]`.
        let (hk, hv, kc) = (16i64, 48i64, 4i64);
        let hist_len = kc - 1;
        let width = (2 * hk + hv) * 128;
        let v_width = hv * 128;
        let conv_w = mk_f32(&[width, kc], 501, 0.2);
        let scale = mk_f32(&[hv], 502, 0.15);
        let dt = mk_f32(&[hv], 503, 0.2);
        let norm_w = mk_f32(&[128], 504, 0.5);
        let shared_conv_in = mk_bf16(&[4, hist_len, width], 505, 0.3);
        let shared_prev_qkv = mk_bf16(&[16, width], 506, 0.3);
        let shared_prev_k = mk_bf16(&[16, hk, 128], 507, 0.3);
        let shared_prev_v = mk_bf16(&[16, hv, 128], 508, 0.3);
        let shared_prev_g = mk_f32(&[16, hv], 509, 0.2);
        let shared_prev_beta = mk_f32(&[16, hv], 510, 0.3);

        let roffs = [0i32, 3, 7, 11];
        let t_tot = 11i64;
        let qkv = mk_bf16(&[1, t_tot, width], 511, 0.35);
        let z = mk_bf16(&[1, t_tot, v_width], 512, 0.35);
        let a = mk_bf16(&[1, t_tot, hv], 513, 0.25);
        let b = mk_bf16(&[1, t_tot, hv], 514, 0.25);
        let states_in: Vec<MxArray> = (0..3)
            .map(|l| mk_f32(&[1, hv, 128, 128], 520 + l as u64, 0.25))
            .collect();
        let state_refs: Vec<&MxArray> = states_in.iter().collect();
        let cin_idx = [2u32, 0u32, 3u32];
        let pmasks = [0b1101u32, 0u32, 0b101u32];
        let shared_proffs = [8i32, 0i32, 12i32];

        let got = km::gdn_verify_batch_deferred_lanes(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &state_refs,
            &shared_conv_in,
            &shared_prev_qkv,
            &shared_prev_k,
            &shared_prev_v,
            &shared_prev_g,
            &shared_prev_beta,
            &roffs,
            &shared_proffs,
            &pmasks,
            &cin_idx,
            1e-6,
            true,
        )
        .unwrap()
        .expect("reordered/dropped lanes call must succeed");

        // Explicitly gather/pack reference inputs matching the exact reorder/drop.
        let gather_conv = MxArray::concatenate_many(
            vec![
                &shared_conv_in.slice_axis(0, 2, 3).unwrap(),
                &shared_conv_in.slice_axis(0, 0, 1).unwrap(),
                &shared_conv_in.slice_axis(0, 3, 4).unwrap(),
            ],
            Some(0),
        )
        .unwrap();
        let pack2 = |arr: &MxArray| -> MxArray {
            let p0 = arr.slice_axis(0, 8, 12).unwrap();
            let p2 = arr.slice_axis(0, 12, 16).unwrap();
            MxArray::concatenate_many(vec![&p0, &p2], Some(0)).unwrap()
        };
        let ref_state_batch = MxArray::concatenate_many(state_refs, Some(0)).unwrap();
        let ref_res = km::gdn_verify_batch_deferred(
            &qkv,
            &z,
            &a,
            &b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &ref_state_batch,
            &gather_conv,
            &pack2(&shared_prev_qkv),
            &pack2(&shared_prev_k),
            &pack2(&shared_prev_v),
            &pack2(&shared_prev_g),
            &pack2(&shared_prev_beta),
            &MxArray::from_int32(&roffs, &[4]).unwrap(),
            &MxArray::from_int32(&[0, 4, 4, 8], &[4]).unwrap(),
            &MxArray::from_uint32(&pmasks, &[3]).unwrap(),
            1e-6,
            true,
        )
        .unwrap()
        .expect("reference packed call must succeed");

        assert_bf16_bits_eq(&got.out, &ref_res.out, "reorder/drop out");
        assert_bf16_bits_eq(&got.conv_out, &ref_res.conv_out, "reorder/drop conv_out");
        assert_bf16_bits_eq(&got.k_tape, &ref_res.k_tape, "reorder/drop k_tape");
        assert_bf16_bits_eq(&got.v_tape, &ref_res.v_tape, "reorder/drop v_tape");
        assert_f32_bits_eq(&got.g_tape, &ref_res.g_tape, "reorder/drop g_tape");
        assert_f32_bits_eq(&got.beta_tape, &ref_res.beta_tape, "reorder/drop beta_tape");
        for (l, got_s) in got.state_outs.iter().enumerate().take(3) {
            let ref_s = ref_res
                .state_out
                .slice_axis(0, l as i64, l as i64 + 1)
                .unwrap();
            assert_f32_bits_eq(got_s, &ref_s, &format!("reorder/drop s[{l}]"));
        }
    }

    #[test]
    fn paged_indexer_balanced_inline_nax_tiles_multi_lane_parity() {
        use crate::kernels::qwen4::metal as km;
        if !crate::accelerator::host_has_metal()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        let heads = 4usize;
        let dim = 128usize;
        let topk = 64usize;
        let rows_per_page = 8usize;
        let scale = 1.0f32 / (dim as f32).sqrt();

        // 4-lane paged index pool with distinct non-identity block_tables per lane.
        let max_pages = 40usize; // 320 blocks per lane
        let num_pages = 200usize;
        let plane_raw = MxArray::from_float32(
            &det_f32(num_pages * rows_per_page * dim, 801, 0.5),
            &[num_pages as i64, rows_per_page as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let plane_f32 = plane_raw.to_float32().unwrap().to_vec();

        let mut bt_vals = vec![0i32; 4 * max_pages];
        for lane in 0..4usize {
            for p in 0..max_pages {
                bt_vals[lane * max_pages + p] = ((lane * 47 + p * 13 + 7) % num_pages) as i32;
            }
        }
        let bt = MxArray::from_int32(&bt_vals, &[4, max_pages as i64]).unwrap();

        let cpu_select_row = |lane: usize, q_row: &[f32], nb: usize| -> (Vec<i32>, Vec<f32>) {
            let lane_bt = &bt_vals[lane * max_pages..(lane + 1) * max_pages];
            let mut scored: Vec<(f32, i32)> = (0..nb)
                .map(|blk| {
                    let phys = lane_bt[blk / rows_per_page] as usize;
                    let slot = blk % rows_per_page;
                    let k_off = (phys * rows_per_page + slot) * dim;
                    let k = &plane_f32[k_off..k_off + dim];
                    let mut s = 0.0f32;
                    for h in 0..heads {
                        let q = &q_row[h * dim..(h + 1) * dim];
                        let mut dot = 0.0f32;
                        for d in 0..dim {
                            dot += q[d] * k[d];
                        }
                        if dot > 0.0 {
                            s += dot;
                        }
                    }
                    (s * scale, blk as i32)
                })
                .collect();
            let all_scores: Vec<f32> = scored.iter().map(|&(s, _)| s).collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut top: Vec<i32> = scored.into_iter().take(topk).map(|(_, id)| id).collect();
            top.sort_unstable();
            (top, all_scores)
        };

        let lane_base_nb = [140i32, 210, 175, 240];
        let layouts: &[(&str, &[usize])] = &[
            ("4x4", &[4, 4, 4, 4]),
            ("6+5+5", &[6, 5, 5]),
            ("6+6", &[6, 6]),
            ("9", &[9]),
            ("1x4", &[1, 1, 1, 1]),
        ];

        for (case_idx, &(label, lane_counts)) in layouts.iter().enumerate() {
            let mut r2l_vals = Vec::new();
            let mut nb_vals = Vec::new();
            for (l, &cnt) in lane_counts.iter().enumerate() {
                for j in 0..cnt {
                    r2l_vals.push(l as i32);
                    nb_vals.push(lane_base_nb[l] + j as i32);
                }
            }
            let total_rows = r2l_vals.len();
            let max_nb = *nb_vals.iter().max().unwrap() as usize;
            let iq = MxArray::from_float32(
                &det_f32(total_rows * heads * dim, 900 + case_idx as u64 * 37, 0.5),
                &[total_rows as i64, heads as i64, dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let r2l = MxArray::from_int32(&r2l_vals, &[total_rows as i64]).unwrap();
            let nb_arr = MxArray::from_int32(&nb_vals, &[total_rows as i64]).unwrap();

            let sel = km::paged_indexer_select(&iq, &plane_raw, &bt, &r2l, &nb_arr, topk, max_nb)
                .unwrap()
                .expect("paged_indexer_select must succeed on Metal");
            let got_all = sel.to_int32().unwrap().to_vec();
            let iq_f32 = iq.to_float32().unwrap().to_vec();

            for r in 0..total_rows {
                let row_ids = &got_all[r * topk..(r + 1) * topk];
                let row_nb = nb_vals[r];
                for j in 0..topk {
                    assert!(
                        row_ids[j] >= 0 && row_ids[j] < row_nb,
                        "{label} row={r} j={j}: id {} out of [0, {row_nb})",
                        row_ids[j]
                    );
                    if j > 0 {
                        assert!(
                            row_ids[j] > row_ids[j - 1],
                            "{label} row={r} j={j}: not strictly ascending ({} <= {})",
                            row_ids[j],
                            row_ids[j - 1]
                        );
                    }
                }
                let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
                let (ref_ids, all_scores) =
                    cpu_select_row(r2l_vals[r] as usize, q_row, row_nb as usize);
                let got_sum: f64 = row_ids
                    .iter()
                    .map(|&id| all_scores[id as usize] as f64)
                    .sum();
                let ref_sum: f64 = ref_ids
                    .iter()
                    .map(|&id| all_scores[id as usize] as f64)
                    .sum();
                let rel = ((got_sum - ref_sum).abs() / ref_sum.abs().max(1e-6)) as f32;
                assert!(
                    rel < 1e-4,
                    "{label} row={r}: topk score sum mismatch got={got_sum} ref={ref_sum} rel={rel}"
                );
            }
        }
    }

    #[test]
    fn safetensors_skip_indexer_q_proj_when_not_sparse_parity() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4-exp/bf16");
        let raw_config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("config.json")).unwrap()).unwrap();
        let c = crate::models::qwen4_exp::config::Config::parse(&raw_config).unwrap();
        let mut store =
            crate::models::qwen4_exp::weights::Store::open_fixture(&fixture, None).unwrap();
        store.prepare_fixture_hot().unwrap();
        let mut decoder = Decoder::new(c, store).unwrap();
        assert!(!decoder.gguf(), "bf16 fixture must be safetensors");
        let qsa_layer = (0..decoder.config.num_hidden_layers)
            .find(|&i| !decoder.config.linear(i))
            .expect("fixture must contain at least one QSA layer");
        let h = decoder.config.hidden_size as i64;
        let t = decoder.config.indexer_budget.clamp(1, 4);
        let x = MxArray::from_float32(&det_f32(t * h as usize, 913, 0.3), &[1, t as i64, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let proj_skip = decoder.attention_projections(&x, qsa_layer).unwrap();
        assert_eq!(
            proj_skip.iq.shape_at(2).unwrap(),
            0,
            "safetensors iq must be empty when !need_indexer_q"
        );
        let proj_full = decoder
            .attention_projections_with_indexer_q(&x, qsa_layer, true)
            .unwrap();
        assert_eq!(
            proj_full.iq.shape_at(2).unwrap(),
            (decoder.config.indexer_n_heads * decoder.config.indexer_head_dim) as i64
        );
        let got_ik = proj_skip.ik.to_float32().unwrap();
        let want_ik = proj_full.ik.to_float32().unwrap();
        assert_eq!(got_ik.len(), want_ik.len());
        let max_diff = got_ik
            .iter()
            .zip(want_ik.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "safetensors K-only slice mismatch vs full index_qk_proj: max_diff={max_diff}"
        );
    }
}
