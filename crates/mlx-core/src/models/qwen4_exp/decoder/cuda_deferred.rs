use super::*;

/// RAII guard that temporarily disables MLX CUDA Graph capture for large
/// prefill passes (`M > 16`) and restores the previous state on drop.
///
/// Delegates to the process-wide reference-counted
/// [`crate::accelerator::CudaGraphsGuard`] so concurrent prefill scopes across
/// models never race or prematurely re-enable CUDA Graphs.
pub(super) struct CudaGraphsGuard {
    _inner: Option<crate::accelerator::CudaGraphsGuard>,
}

impl CudaGraphsGuard {
    pub(super) fn disable_if(should_disable: bool) -> Self {
        Self {
            _inner: should_disable.then(crate::accelerator::CudaGraphsGuard::disable_for_prefill),
        }
    }
}

/// Pending CUDA deferred GDN recurrent-state update from the last committed
/// flat speculative verify cycle: the next verify folds `keep` rows of
/// `(k, v, g, beta)` into `cache.recurrent` in-register inside
/// `fused_step_deferred_with_gate` / `tree_step_deferred_with_gate` /
/// `gdn_tree_batch_lanes_cuda` before advancing its own verify rows.
#[derive(Clone)]
pub(in super::super) struct CudaPendingGdn {
    pub(in super::super) k: MxArray,
    pub(in super::super) v: MxArray,
    pub(in super::super) g: MxArray,
    pub(in super::super) beta: MxArray,
    pub(in super::super) keep: usize,
    /// `None` for contiguous prefix `0..keep`; `Some(int32[keep])` for
    /// non-contiguous accepted branches from a speculative tree.
    pub(in super::super) prev_indices: Option<MxArray>,
    /// Lane-local accepted node indices (`0..row_len`) on host so batched
    /// multi-lane tree verify can build `[L, 16]` `prev_indices` with zero
    /// GPU readback. Empty falls back to contiguous `0..keep`.
    pub(in super::super) accepted_nodes: Vec<i32>,
    /// Starting row offset inside a wave-shared tape (`0` for solo tapes).
    pub(in super::super) row_offset: usize,
    /// Number of rows belonging to this lane inside the tape.
    pub(in super::super) row_len: usize,
}

fn slice_gdn_tape_to_4d(
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    row_offset: usize,
    row_len: usize,
) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
    let slice_one = |arr: &MxArray, target_ndim: u32| -> Result<MxArray> {
        let ndim = arr.ndim()?;
        let time_axis = if ndim == target_ndim { 1 } else { 0 };
        let total = arr.shape_at(time_axis)? as usize;
        let sliced = if row_offset == 0 && row_len == total {
            arr.clone()
        } else {
            arr.slice_axis(
                time_axis as usize,
                row_offset as i64,
                (row_offset + row_len) as i64,
            )?
        };
        if ndim == target_ndim {
            Ok(sliced)
        } else {
            sliced.expand_dims(0)
        }
    };
    Ok((
        slice_one(k, 4)?,
        slice_one(v, 4)?,
        slice_one(g, 3)?,
        slice_one(beta, 3)?,
    ))
}

impl CudaPendingGdn {
    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        [&self.k, &self.v, &self.g, &self.beta]
            .into_iter()
            .chain(self.prev_indices.iter())
    }

    /// Lazily slice and reshape `(k, v, g, beta)` to solo `[1, row_len, ...]`
    /// layout for off-hot-path consumers (`settle_cuda_pending_gdn`, solo
    /// `cuda_verify_gdn_deferred`, solo `cuda_verify_gdn_tree`). Zero extra
    /// ops when already a solo `[1, T, ...]` tape at `row_offset == 0`.
    pub(in super::super) fn lane_kvgb_4d(&self) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        slice_gdn_tape_to_4d(
            &self.k,
            &self.v,
            &self.g,
            &self.beta,
            self.row_offset,
            self.row_len,
        )
    }
}

/// Per-layer GDN tape captured during a deferred flat or tree verify pass so
/// `commit_deferred_verify` / `commit_tree_deferred` can roll back 2D
/// `[3, W]` `cache.conv` and arm `cuda_pending_gdn[i]` without ever
/// materializing intermediate speculative recurrent states.
#[derive(Clone)]
pub(in super::super) struct VerifyGdnLayerTape {
    pub(in super::super) qkv: MxArray,
    pub(in super::super) pre_conv: Option<MxArray>,
    pub(in super::super) k: MxArray,
    pub(in super::super) v: MxArray,
    pub(in super::super) g: MxArray,
    pub(in super::super) beta: MxArray,
    /// Starting row offset inside a wave-shared tape (`0` for solo tapes).
    pub(in super::super) row_offset: usize,
    /// Number of rows belonging to this lane inside the tape.
    pub(in super::super) row_len: usize,
}

impl VerifyGdnLayerTape {
    /// Lazily slice `qkv` to `[row_len, W]` 2D for this lane.
    pub(in super::super) fn lane_qkv_2d(&self) -> Result<MxArray> {
        let qkv_2d = if self.qkv.ndim()? == 3 {
            self.qkv.squeeze(Some(&[0]))?
        } else {
            self.qkv.clone()
        };
        let total = qkv_2d.shape_at(0)? as usize;
        if self.row_offset == 0 && self.row_len == total {
            Ok(qkv_2d)
        } else {
            qkv_2d.slice_axis(
                0,
                self.row_offset as i64,
                (self.row_offset + self.row_len) as i64,
            )
        }
    }

    /// Lazily slice `(k, v, g, beta)` to `[1, row_len, ...]` for off-hot-path
    /// `cell_from_tree_prefix` checkpoints.
    pub(in super::super) fn lane_kvgb_4d(&self) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        slice_gdn_tape_to_4d(
            &self.k,
            &self.v,
            &self.g,
            &self.beta,
            self.row_offset,
            self.row_len,
        )
    }
}

/// Per-layer PLE tape captured during a tree verify pass so
/// `commit_tree_deferred` can rebuild exact `[9, 10240]` `cache.ple_conv`
/// along any accepted branch (contiguous or non-contiguous).
#[derive(Clone)]
pub(in super::super) struct VerifyPleLayerTape {
    pub(in super::super) pre_conv: Option<MxArray>,
    pub(in super::super) conv_in: MxArray,
}

/// Per-layer QSA full-attention tape captured during a tree verify pass so
/// `commit_tree_deferred` can trim or compact flat or paged KV rows and append
/// committed 4-token indexer blocks.
#[derive(Clone)]
pub(in super::super) struct VerifyAttnLayerTape {
    pub(in super::super) pre_kv_len: usize,
    pub(in super::super) pre_index_tail: Vec<MxArray>,
    pub(in super::super) ik_rows: MxArray,
    /// Starting row offset inside a wave-shared `ik_rows` (`0` for solo tapes).
    pub(in super::super) ik_row_offset: usize,
    /// Number of rows belonging to this lane inside `ik_rows`.
    pub(in super::super) ik_row_len: usize,
    /// Per-node absolute physical KV slots (`len == T`) on paged BF16 CUDA,
    /// empty on flat KV.
    pub(in super::super) tree_slots: Vec<i32>,
}

/// Wave-invariant CUDA tree GDN routing metadata built ONCE per
/// `verify_lanes_tree_pass` wave and shared across all 36 GDN layers.
pub(super) struct WaveTreeGdnLayout {
    pub(super) row_offsets: Vec<usize>,
    pub(super) row_offsets_arr: MxArray,
    pub(super) conv_taps_arr: MxArray,
    pub(super) parent_arr: MxArray,
    pub(super) expected_prev_keep: Vec<i32>,
    pub(super) expected_prev_indices: Vec<i32>,
    pub(super) expected_active_prev_mask: u32,
    pub(super) prev_keep_arr: MxArray,
    pub(super) prev_indices_arr: MxArray,
}

/// Decoder-lifetime read-only zero placeholder tensors for
/// `gdn_tree_batch_lanes_cuda` when a lane joins a multi-lane wave without
/// `recurrent`, `conv`, or `cuda_pending_gdn`. Allocated and submitted lazily
/// ONCE per shape instead of running blocking `eval_arrays_with_context` on
/// every wave.
#[derive(Default)]
pub(super) struct CudaTreeGdnDummyCache {
    conv: Option<(i64, MxArray)>,
    state: Option<((i64, i64, i64), MxArray)>,
    prev: Option<((i64, i64, i64, i64), (MxArray, MxArray, MxArray, MxArray))>,
}

impl CudaTreeGdnDummyCache {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn get_or_init(
        &mut self,
        need_state: bool,
        need_conv: bool,
        need_prev: bool,
        conv_width: i64,
        kh: i64,
        nh: i64,
        kd: i64,
        vd: i64,
    ) -> Result<(
        Option<MxArray>,
        Option<MxArray>,
        Option<(MxArray, MxArray, MxArray, MxArray)>,
    )> {
        let mut newly_created: Vec<MxArray> = Vec::new();

        let state = if need_state {
            let key = (nh, vd, kd);
            if let Some((k, ref s)) = self.state
                && k == key
            {
                Some(s.clone())
            } else {
                let z = MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?;
                newly_created.push(z.clone());
                self.state = Some((key, z.clone()));
                Some(z)
            }
        } else {
            None
        };

        let conv = if need_conv {
            if let Some((k, ref c)) = self.conv
                && k == conv_width
            {
                Some(c.clone())
            } else {
                let z = MxArray::zeros(&[3, conv_width], Some(DType::BFloat16))?;
                newly_created.push(z.clone());
                self.conv = Some((conv_width, z.clone()));
                Some(z)
            }
        } else {
            None
        };

        let prev = if need_prev {
            let key = (kh, nh, kd, vd);
            if let Some((k, ref p)) = self.prev
                && k == key
            {
                Some(p.clone())
            } else {
                let pk = MxArray::zeros(&[1, kh, kd], Some(DType::BFloat16))?;
                let pv = MxArray::zeros(&[1, nh, vd], Some(DType::BFloat16))?;
                let pg = MxArray::zeros(&[1, nh], Some(DType::Float32))?;
                let pb = MxArray::zeros(&[1, nh], Some(DType::Float32))?;
                newly_created.push(pk.clone());
                newly_created.push(pv.clone());
                newly_created.push(pg.clone());
                newly_created.push(pb.clone());
                let tuple = (pk, pv, pg, pb);
                self.prev = Some((key, tuple.clone()));
                Some(tuple)
            }
        } else {
            None
        };

        if !newly_created.is_empty() {
            let refs: Vec<&MxArray> = newly_created.iter().collect();
            MxArray::async_eval_arrays_with_context(&refs, "qwen4::tree_gdn::dummies")?;
        }

        Ok((state, conv, prev))
    }
}

/// Deferred slot handles for [`WaveTreeGdnLayout`] queued into a shared
/// wave-level [`crate::array::PackedU32Builder`].
pub(super) struct PendingWaveTreeGdnLayout {
    row_offsets: Vec<usize>,
    row_offsets_slot: crate::array::PackedU32Slot,
    conv_taps_slot: crate::array::PackedU32Slot,
    parent_slot: crate::array::PackedU32Slot,
    expected_prev_keep: Vec<i32>,
    expected_prev_indices: Vec<i32>,
    expected_active_prev_mask: u32,
    prev_keep_slot: crate::array::PackedU32Slot,
    prev_indices_slot: crate::array::PackedU32Slot,
}

impl PendingWaveTreeGdnLayout {
    pub(super) fn finish(self, packed: &[MxArray]) -> WaveTreeGdnLayout {
        WaveTreeGdnLayout {
            row_offsets: self.row_offsets,
            row_offsets_arr: packed[self.row_offsets_slot.index()].clone(),
            conv_taps_arr: packed[self.conv_taps_slot.index()].clone(),
            parent_arr: packed[self.parent_slot.index()].clone(),
            expected_prev_keep: self.expected_prev_keep,
            expected_prev_indices: self.expected_prev_indices,
            expected_active_prev_mask: self.expected_active_prev_mask,
            prev_keep_arr: packed[self.prev_keep_slot.index()].clone(),
            prev_indices_arr: packed[self.prev_indices_slot.index()].clone(),
        }
    }
}

impl WaveTreeGdnLayout {
    pub(super) fn prepare_from_verify_tree_lanes(
        lanes: &[VerifyTreeLane<'_>],
        first_linear_layer: Option<usize>,
        pack: &mut crate::array::PackedU32Builder,
    ) -> Result<PendingWaveTreeGdnLayout> {
        let num_lanes = lanes.len();
        let total_rows: usize = lanes.iter().map(|l| l.tree.len()).sum();
        let mut row_offsets = Vec::with_capacity(num_lanes + 1);
        let mut row_offsets_i32 = Vec::with_capacity(num_lanes + 1);
        let mut conv_taps_flat = Vec::with_capacity(total_rows * 4);
        let mut parent_flat = Vec::with_capacity(total_rows);
        row_offsets.push(0usize);
        row_offsets_i32.push(0i32);
        let mut cursor = 0usize;
        for lane in lanes {
            let t_l = lane.tree.len();
            cursor += t_l;
            row_offsets.push(cursor);
            row_offsets_i32.push(cursor as i32);
            for taps in &lane.tree.conv_taps {
                conv_taps_flat.extend_from_slice(taps);
            }
            parent_flat.extend_from_slice(&lane.tree.parent);
        }
        let row_offsets_slot = pack.push_i32(&row_offsets_i32, &[(num_lanes + 1) as i64])?;
        let conv_taps_slot = pack.push_i32(&conv_taps_flat, &[total_rows as i64, 4])?;
        let parent_slot = pack.push_i32(&parent_flat, &[total_rows as i64])?;

        let mut expected_prev_keep = vec![0i32; num_lanes];
        let mut expected_prev_indices = vec![0i32; num_lanes * 16];
        let mut expected_active_prev_mask = 0u32;
        if let Some(li) = first_linear_layer {
            for (l, lane) in lanes.iter().enumerate() {
                if let Some(pend) = lane.state.cuda_pending_gdn.get(li).and_then(Option::as_ref)
                    && pend.keep > 0
                    && pend.keep <= 16
                {
                    expected_prev_keep[l] = pend.keep as i32;
                    expected_active_prev_mask |= 1u32 << l;
                    let base = pend.row_offset as i32;
                    for j in 0..pend.keep {
                        let local = pend.accepted_nodes.get(j).copied().unwrap_or(j as i32);
                        expected_prev_indices[l * 16 + j] = base + local;
                    }
                }
            }
        }
        let prev_keep_slot = pack.push_i32(&expected_prev_keep, &[num_lanes as i64])?;
        let prev_indices_slot = pack.push_i32(&expected_prev_indices, &[num_lanes as i64, 16])?;

        Ok(PendingWaveTreeGdnLayout {
            row_offsets,
            row_offsets_slot,
            conv_taps_slot,
            parent_slot,
            expected_prev_keep,
            expected_prev_indices,
            expected_active_prev_mask,
            prev_keep_slot,
            prev_indices_slot,
        })
    }
}

/// Lightweight per-layer rollback snapshot for a flat CUDA deferred verify
/// cycle (avoids building 4 full `DecoderState`s with 4×48 `LayerCache`s).
pub struct DeferredVerifyTicket {
    pub(in super::super) base_history_len: usize,
    pub(in super::super) rows: usize,
    pub(in super::super) gdn_tapes: Vec<Option<VerifyGdnLayerTape>>,
    /// Per-row snapshots of non-GDN mutable metadata (`ple_conv`, `flat_kv_rows`,
    /// `flat_index_blocks`, `index_tail`, `index_blocks`) indexed as `[row][layer]`.
    pub(in super::super) row_caches: Vec<Vec<LayerCache>>,
}

/// Lightweight per-layer commit ticket for a flat CUDA deferred tree verify
/// cycle (`T in 1..=16`).
pub struct TreeVerifyTicket {
    pub(in super::super) base_history_len: usize,
    pub(in super::super) tree_tokens: Vec<u32>,
    pub(in super::super) gdn_tapes: Vec<Option<VerifyGdnLayerTape>>,
    pub(in super::super) ple_tapes: Vec<Option<VerifyPleLayerTape>>,
    pub(in super::super) attn_tapes: Vec<Option<VerifyAttnLayerTape>>,
    /// Layer 39 (last QSA layer) sparse block selection exported when
    /// `plan.need_indexer` is true, plus this lane's starting row offset inside
    /// the wave-shared `[T_tot, ...]` selection tensors (`0` for solo).
    pub(in super::super) qsa_block_selection:
        Option<(crate::kernels::qwen4::PagedQsaBlockSelection, usize)>,
}

impl Decoder {
    pub(in super::super) fn clear_cuda_deferred_gdn(&mut self) {
        self.cuda_pending_gdn.clear();
        self.cuda_pending_gdn
            .resize(self.config.num_hidden_layers, None);
        self.cuda_verify_gdn_tape = None;
        self.cuda_verify_row_caches = None;
        self.cuda_verify_final_window = None;
        self.cuda_verify_final_normed = None;
    }

    #[inline]
    pub(super) fn ensure_cuda_pending_gdn_len(&mut self) {
        if self.cuda_pending_gdn.len() != self.config.num_hidden_layers {
            self.cuda_pending_gdn
                .resize(self.config.num_hidden_layers, None);
        }
    }

    /// Build lazy replayed recurrent states for any non-empty
    /// `self.cuda_pending_gdn` slots without mutating `self.caches` or
    /// `self.cuda_pending_gdn` and without synchronizing the GPU stream.
    pub(super) fn build_cuda_pending_gdn_settle_pairs(&self) -> Result<Vec<(usize, MxArray)>> {
        if !self.cuda_pending_gdn.iter().any(Option::is_some) {
            return Ok(Vec::new());
        }
        let nh = self.config.linear_num_value_heads as i64;
        let kd = self.config.linear_key_head_dim as i64;
        let vd = self.config.linear_value_head_dim as i64;
        let tiled = self.gguf();
        let mut settled_pairs: Vec<(usize, MxArray)> = Vec::new();
        for (i, slot) in self.cuda_pending_gdn.iter().enumerate() {
            let Some(p) = slot.as_ref() else {
                continue;
            };
            if p.keep == 0 {
                continue;
            }
            let start_state = match &self.caches[i].recurrent {
                Some(s) => s.clone(),
                None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            };
            let (pk, pv, pg, pbeta) = p.lane_kvgb_4d()?;
            let (k, v, g, beta) = if let Some(ref idx) = p.prev_indices {
                (
                    pk.take(idx, 1)?,
                    pv.take(idx, 1)?,
                    pg.take(idx, 1)?,
                    pbeta.take(idx, 1)?,
                )
            } else {
                (pk, pv, pg, pbeta)
            };
            let settled =
                crate::kernels::gdn::replay(&k, &v, &g, &beta, &start_state, p.keep as i32, tiled)?
                    .ok_or_else(|| {
                        Error::from_reason("Qwen4 CUDA deferred GDN settle replay failed")
                    })?;
            settled_pairs.push((i, settled));
        }
        Ok(settled_pairs)
    }

    /// Fold any remaining pending CUDA deferred GDN updates into
    /// `self.caches[i].recurrent` via `gdn::replay` and clear `cuda_pending_gdn`.
    /// Atomic: borrows `cuda_pending_gdn` and evaluates every replayed state
    /// FIRST; only commits `caches[i].recurrent` and clears `cuda_pending_gdn`
    /// once `eval_arrays_with_context` returns `Ok(())`.
    /// Must be called on turn finish, `Drop`, or before any non-deferred step.
    pub fn settle_cuda_pending_gdn(&mut self) -> Result<()> {
        if !self.cuda_pending_gdn.iter().any(Option::is_some) {
            return Ok(());
        }
        let settled_pairs = self.build_cuda_pending_gdn_settle_pairs()?;
        if !settled_pairs.is_empty() {
            let refs: Vec<&MxArray> = settled_pairs.iter().map(|(_, arr)| arr).collect();
            MxArray::eval_arrays_with_context(&refs, "qwen4::decoder::settle_gdn")?;
        }
        for (i, settled) in settled_pairs {
            self.caches[i].recurrent = Some(settled);
        }
        for slot in &mut self.cuda_pending_gdn {
            *slot = None;
        }
        Ok(())
    }

    pub(in super::super) fn cuda_async_eval(arrays: &[&MxArray]) {
        if arrays.is_empty() {
            return;
        }
        let mut handles: Vec<*mut mlx_sys::mlx_array> = arrays
            .iter()
            .map(|a| a.as_raw_ptr())
            .filter(|&ptr| !unsafe { mlx_sys::mlx_array_is_available(ptr) })
            .collect();
        if handles.is_empty() {
            return;
        }
        unsafe {
            mlx_sys::mlx_async_eval(handles.as_mut_ptr(), handles.len());
        }
    }
    pub fn flush_cuda_ar_step(
        &mut self,
        next_token: &MxArray,
        logits: &MxArray,
        budget_forced: bool,
    ) {
        let pool_writes = self
            .paged
            .as_ref()
            .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
            .unwrap_or_default();
        let (ssd_writes, ssd_prefetch) = if let Some(ssd_kv) = self.ssd_kv.as_ref() {
            (
                ssd_kv.pending_gpu_write_arrays(),
                self.pending_ssd_kv_prefetch_arrays(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut completed: Vec<&MxArray> = self.pending_state_arrays();
        completed.extend(pool_writes.iter());
        completed.extend(ssd_writes.iter());
        completed.extend(ssd_prefetch.iter());
        if let Some(taps) = &self.hidden_taps {
            completed.extend(taps.last_pass_arrays().iter());
        }
        if budget_forced {
            completed.push(logits);
        }
        completed.push(next_token);
        if MxArray::async_eval_arrays_with_context(&completed, "qwen4::decoder::ar_step").is_ok() {
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
            if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.mark_pending_gpu_writes_submitted();
            }
        }
    }
    /// Submit pending states + dirty KV/index pool writes + last hidden + taps +
    /// `logits` (submitted LAST) asynchronously for solo scheduled CUDA AR
    /// (`rows.len() == 1`), so `output_hc + lm_head` execute continuously inside
    /// Wave 3 instead of splitting into a 4th wave inside `evaluate_pending_samples`.
    pub(in super::super) fn flush_cuda_solo_scheduled_ar_step(
        &mut self,
        logits: &MxArray,
    ) -> Result<()> {
        let pool_writes = self
            .paged
            .as_ref()
            .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
            .unwrap_or_default();
        let (ssd_writes, ssd_prefetch) = if let Some(ssd_kv) = self.ssd_kv.as_ref() {
            (
                ssd_kv.pending_gpu_write_arrays(),
                self.pending_ssd_kv_prefetch_arrays(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut completed: Vec<&MxArray> = self.pending_state_arrays();
        completed.extend(self.last_chunk_hidden.iter());
        completed.extend(pool_writes.iter());
        completed.extend(ssd_writes.iter());
        completed.extend(ssd_prefetch.iter());
        if let Some(taps) = &self.hidden_taps {
            completed.extend(taps.last_pass_arrays().iter());
        }
        completed.push(logits);
        MxArray::async_eval_arrays_with_context(&completed, "qwen4::decoder::solo_scheduled_ar")?;
        if let Some(adapter) = self.paged.as_mut() {
            adapter.mark_pending_pool_writes_submitted();
        }
        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
            ssd_kv.mark_pending_gpu_writes_submitted();
        }
        Ok(())
    }
    pub fn sync_cuda_pending_states(&mut self) -> Result<()> {
        let pool_writes = self
            .paged
            .as_ref()
            .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
            .unwrap_or_default();
        let (ssd_writes, ssd_prefetch) = if let Some(ssd_kv) = self.ssd_kv.as_ref() {
            (
                ssd_kv.pending_gpu_write_arrays(),
                self.pending_ssd_kv_prefetch_arrays(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut completed: Vec<&MxArray> = self.pending_state_arrays();
        completed.extend(pool_writes.iter());
        completed.extend(ssd_writes.iter());
        completed.extend(ssd_prefetch.iter());
        if let Some(taps) = &self.hidden_taps {
            completed.extend(taps.last_pass_arrays().iter());
        }
        if !completed.is_empty() {
            MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::end_decode")?;
        }
        if let Some(adapter) = self.paged.as_mut() {
            adapter.mark_pending_pool_writes_submitted();
        }
        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
            ssd_kv.mark_pending_gpu_writes_submitted();
        }
        Ok(())
    }
    pub(super) fn cuda_deferred_state(&self) -> bool {
        super::super::cuda_qwen4_fast_enabled() && self.weights.plan.direct && !self.in_mtp()
    }

    /// Batched CUDA deferred GDN step for `verify_layer`: runs `gdn_prepare` ONCE
    /// across all `R` verify rows and `fused_step_deferred_with_gate` ONCE, folding
    /// any pending previous cycle's `prev_keep` accepted rows into `cache.recurrent`
    /// in-register and returning `(out [1, R, 6144], VerifyGdnLayerTape)` without
    /// materializing intermediate speculative recurrent states.
    pub(super) fn cuda_verify_gdn_deferred(
        &mut self,
        projections: &GdnProjections,
        i: usize,
        cache: &mut LayerCache,
    ) -> Result<Option<(MxArray, VerifyGdnLayerTape)>> {
        let c = self.config.clone();
        let (nh, kh, kd, vd) = (
            c.linear_num_value_heads as i64,
            c.linear_num_key_heads as i64,
            c.linear_key_head_dim as i64,
            c.linear_value_head_dim as i64,
        );
        if !super::super::cuda_qwen4_fast_enabled()
            || self.paged.is_some()
            || kd != 128
            || vd != 128
            || kh <= 0
            || nh <= 0
            || nh % kh != 0
            || c.linear_conv_kernel_dim != 4
            || !c.rms_norm_eps.is_finite()
            || c.rms_norm_eps <= 0.0
            || projections.qkv.dtype()? != DType::BFloat16
            || projections.z.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        let conv = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ssm_conv1d.weight"),
        )?;
        let conv = if conv.dtype()? != DType::Float32 {
            conv.astype(DType::Float32)?
        } else {
            conv
        };
        if conv.dtype()? != DType::Float32 {
            return Ok(None);
        }
        let (scale, dt) = self.gdn_scale_dt(i, &p, &g)?;
        let norm_w = self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?;
        let pre_conv = cache.conv.clone();
        let Some([q, k, v, decay, beta]) = math::gdn_prepare(
            &projections.qkv,
            &projections.a,
            &projections.b,
            &conv,
            &mut cache.conv,
            &scale,
            &dt,
        )?
        else {
            cache.conv = pre_conv;
            return Ok(None);
        };
        // Move `cache.recurrent` out so `state_base` is uniquely owned (enabling
        // in-place buffer donation via `mlx::core::is_donatable()` when supported).
        let (had_recurrent, state_base) = match cache.recurrent.take() {
            Some(s) => (true, s),
            None => (
                false,
                MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            ),
        };
        self.ensure_cuda_pending_gdn_len();
        let prev_pending = self.cuda_pending_gdn[i].take();
        let has_prev_indices = prev_pending
            .as_ref()
            .is_some_and(|p| p.keep > 0 && p.prev_indices.is_some());
        let has_prev_keep = prev_pending.as_ref().is_some_and(|p| p.keep > 0);
        let can_alias = had_recurrent
            && has_prev_keep
            && std::sync::Arc::strong_count(&state_base.handle) == 1
            && unsafe { mlx_sys::mlx_array_is_available(state_base.as_raw_ptr()) }
            && state_base.shape()?.as_ref() == [1, nh, vd, kd]
            && state_base.dtype()? == DType::Float32;
        let state_dst = can_alias.then_some(&state_base);
        let step_result = if has_prev_indices {
            (|| -> Result<Option<(MxArray, MxArray)>> {
                let rows = projections.qkv.shape_at(1)? as i32;
                let chain_parent: Vec<i32> = (0..rows).map(|r| r - 1).collect();
                let parent_arr = MxArray::from_int32(&chain_parent, &[rows as i64])?;
                let prev_sliced = match prev_pending.as_ref().filter(|p| p.keep > 0) {
                    Some(p) => Some((p.lane_kvgb_4d()?, p.keep as i32, p.prev_indices.as_ref())),
                    None => None,
                };
                let pending_ref = prev_sliced
                    .as_ref()
                    .map(|((pk, pv, pg, pb), keep, idx)| (pk, pv, pg, pb, *keep, *idx));
                crate::kernels::gdn::tree_step_deferred_with_gate_inplace(
                    &q,
                    &k,
                    &v,
                    &decay,
                    &beta,
                    &state_base,
                    pending_ref,
                    &parent_arr,
                    &projections.z,
                    &norm_w,
                    c.rms_norm_eps as f32,
                    self.gguf(),
                    c.output_gate_type == "sigmoid",
                    state_dst,
                )
            })()
        } else {
            (|| -> Result<Option<(MxArray, MxArray)>> {
                let prev_sliced = match prev_pending.as_ref().filter(|p| p.keep > 0) {
                    Some(p) => Some((p.lane_kvgb_4d()?, p.keep as i32)),
                    None => None,
                };
                let pending_ref = prev_sliced
                    .as_ref()
                    .map(|((pk, pv, pg, pb), keep)| (pk, pv, pg, pb, *keep));
                crate::kernels::gdn::fused_step_deferred_with_gate_inplace(
                    &q,
                    &k,
                    &v,
                    &decay,
                    &beta,
                    &state_base,
                    pending_ref,
                    &projections.z,
                    &norm_w,
                    c.rms_norm_eps as f32,
                    self.gguf(),
                    c.output_gate_type == "sigmoid",
                    state_dst,
                )
            })()
        };
        let Some((out, next_state_base)) = (match step_result {
            Ok(opt) => opt,
            Err(err) => {
                if had_recurrent {
                    cache.recurrent = Some(state_base);
                }
                self.cuda_pending_gdn[i] = prev_pending;
                cache.conv = pre_conv;
                return Err(err);
            }
        }) else {
            if had_recurrent {
                cache.recurrent = Some(state_base);
            }
            self.cuda_pending_gdn[i] = prev_pending;
            cache.conv = pre_conv;
            return Ok(None);
        };
        let row_len = projections.qkv.shape_at(1)? as usize;
        cache.recurrent = Some(next_state_base);
        Ok(Some((
            out,
            VerifyGdnLayerTape {
                qkv: projections.qkv.clone(),
                pre_conv,
                k,
                v,
                g: decay,
                beta,
                row_offset: 0,
                row_len,
            },
        )))
    }

    /// Tree-verify CUDA deferred GDN step: runs `gdn::prepare_tree` with
    /// `views.conv_taps_i32` and `gdn::tree_step_deferred_with_gate` with
    /// `views.parent_i32`, folding any pending previous cycle's accepted rows
    /// (contiguous or non-contiguous `prev_indices`) into `cache.recurrent`
    /// in-register without materializing intermediate speculative states.
    pub(super) fn cuda_verify_gdn_tree(
        &mut self,
        projections: &GdnProjections,
        i: usize,
        cache: &mut LayerCache,
        views: &crate::models::qwen3_5::verify_tree::TreeDeviceViews,
    ) -> Result<(MxArray, VerifyGdnLayerTape)> {
        let c = self.config.clone();
        let (nh, kh, kd, vd) = (
            c.linear_num_value_heads as i64,
            c.linear_num_key_heads as i64,
            c.linear_key_head_dim as i64,
            c.linear_value_head_dim as i64,
        );
        if !super::super::cuda_qwen4_fast_enabled()
            || kd != 128
            || vd != 128
            || kh <= 0
            || nh <= 0
            || nh % kh != 0
            || c.linear_conv_kernel_dim != 4
            || !c.rms_norm_eps.is_finite()
            || c.rms_norm_eps <= 0.0
            || projections.qkv.dtype()? != DType::BFloat16
            || projections.z.dtype()? != DType::BFloat16
        {
            return Err(Error::from_reason(
                "Qwen4 tree GDN verify requires CUDA BF16 (kd=128, vd=128, nh%kh==0, k=4)",
            ));
        }
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        let conv = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ssm_conv1d.weight"),
        )?;
        let conv = if conv.dtype()? != DType::Float32 {
            conv.astype(DType::Float32)?
        } else {
            conv
        };
        let (scale, dt) = self.gdn_scale_dt(i, &p, &g)?;
        let norm_w = self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?;
        let pre_conv = cache.conv.clone();
        let conv_width = (2 * kh + nh) * kd;
        let old_conv = match &pre_conv {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[3, conv_width], Some(DType::BFloat16))?,
        };
        let [q, k, v, decay, beta, next_conv] = crate::kernels::gdn::prepare_tree(
            &projections.qkv,
            &projections.a,
            &projections.b,
            &conv,
            &old_conv,
            &scale,
            &dt,
            &views.conv_taps_i32,
            false,
            false,
        )?
        .ok_or_else(|| Error::from_reason("Qwen4 CUDA gdn::prepare_tree failed"))?;
        // Move `cache.recurrent` out so `state_base` is uniquely owned (ready for
        // in-place buffer donation via `tree_step_deferred_with_gate_inplace`).
        let (had_recurrent, state_base) = match cache.recurrent.take() {
            Some(s) => (true, s),
            None => (
                false,
                MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            ),
        };
        self.ensure_cuda_pending_gdn_len();
        let prev_pending = self.cuda_pending_gdn[i].take();
        let has_prev_keep = prev_pending.as_ref().is_some_and(|p| p.keep > 0);
        let can_alias = had_recurrent
            && has_prev_keep
            && std::sync::Arc::strong_count(&state_base.handle) == 1
            && unsafe { mlx_sys::mlx_array_is_available(state_base.as_raw_ptr()) }
            && state_base.shape()?.as_ref() == [1, nh, vd, kd]
            && state_base.dtype()? == DType::Float32;
        let step_res = (|| -> Result<Option<(MxArray, MxArray)>> {
            let prev_sliced = match prev_pending.as_ref().filter(|p| p.keep > 0) {
                Some(p) => Some((p.lane_kvgb_4d()?, p.keep as i32, p.prev_indices.as_ref())),
                None => None,
            };
            let pending_ref = prev_sliced
                .as_ref()
                .map(|((pk, pv, pg, pb), keep, idx)| (pk, pv, pg, pb, *keep, *idx));
            crate::kernels::gdn::tree_step_deferred_with_gate_inplace(
                &q,
                &k,
                &v,
                &decay,
                &beta,
                &state_base,
                pending_ref,
                &views.parent_i32,
                &projections.z,
                &norm_w,
                c.rms_norm_eps as f32,
                self.gguf(),
                c.output_gate_type == "sigmoid",
                can_alias.then_some(&state_base),
            )
        })();
        let Some((out, next_state_base)) = (match step_res {
            Ok(opt) => opt,
            Err(err) => {
                if had_recurrent {
                    cache.recurrent = Some(state_base);
                }
                self.cuda_pending_gdn[i] = prev_pending;
                return Err(err);
            }
        }) else {
            if had_recurrent {
                cache.recurrent = Some(state_base);
            }
            self.cuda_pending_gdn[i] = prev_pending;
            return Err(Error::from_reason(
                "Qwen4 CUDA gdn::tree_step_deferred_with_gate failed",
            ));
        };
        let row_len = projections.qkv.shape_at(1)? as usize;
        cache.conv = Some(next_conv);
        cache.recurrent = Some(next_state_base);
        Ok((
            out,
            VerifyGdnLayerTape {
                qkv: projections.qkv.clone(),
                pre_conv,
                k,
                v,
                g: decay,
                beta,
                row_offset: 0,
                row_len,
            },
        ))
    }
}
