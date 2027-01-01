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

/// Pending CUDA deferred GDN recurrent-state and conv-history update from the
/// last committed speculative verify cycle: the next verify folds `keep` rows of
/// `(k, v, g, beta)` into `cache.recurrent` and (when `prev_qkv.is_some()`)
/// `keep` rows of `prev_qkv` into `cache.conv` in-register inside
/// `gdn_tree_batch_lanes_cuda` before advancing its own verify rows.
#[derive(Clone)]
pub(in super::super) struct CudaPendingGdn {
    pub(in super::super) k: MxArray,
    pub(in super::super) v: MxArray,
    pub(in super::super) g: MxArray,
    pub(in super::super) beta: MxArray,
    /// Optional deferred `qkv` tape from the last committed tree verify cycle
    /// (`[S_prev, W]` or `[1, S_prev, W]` BF16). When `Some`, `cache.conv` holds
    /// the settled pre-previous-wave conv history and the next wave folds `keep`
    /// accepted rows along `accepted_nodes` / `prev_indices`.
    pub(in super::super) prev_qkv: Option<MxArray>,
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
            .chain(self.prev_qkv.iter())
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

    /// Rebuild the settled `[conv_hist, W]` conv history from `old_conv` +
    /// `self.keep` accepted rows of `self.prev_qkv` (shifted by
    /// `self.row_offset` for wave-shared tapes). Returns `Ok(None)` when
    /// `self.prev_qkv` is `None` or `self.keep == 0`.
    pub(in super::super) fn rebuild_settled_conv(
        &self,
        old_conv: Option<&MxArray>,
        conv_hist: usize,
    ) -> Result<Option<MxArray>> {
        let Some(ref prev_qkv) = self.prev_qkv else {
            return Ok(None);
        };
        let keep = self.keep;
        if keep == 0 || conv_hist == 0 {
            return Ok(None);
        }
        let qkv_2d = if prev_qkv.ndim()? == 3 {
            prev_qkv.squeeze(Some(&[0]))?
        } else {
            prev_qkv.clone()
        };
        let off_i64 = self.row_offset as i64;
        let keep_i64 = keep as i64;
        let conv_hist_i64 = conv_hist as i64;
        let is_contiguous_prefix = self.prev_indices.is_none()
            && (self.accepted_nodes.is_empty()
                || (self.accepted_nodes.len() >= keep
                    && self.accepted_nodes[..keep]
                        .iter()
                        .enumerate()
                        .all(|(j, &n)| n == j as i32)));
        let new_conv = if keep >= conv_hist {
            if is_contiguous_prefix {
                qkv_2d.slice_axis(0, off_i64 + keep_i64 - conv_hist_i64, off_i64 + keep_i64)?
            } else if self.accepted_nodes.len() >= keep {
                let tail_idx: Vec<i32> = self.accepted_nodes[keep - conv_hist..keep]
                    .iter()
                    .map(|&n| self.row_offset as i32 + n)
                    .collect();
                let idx_arr = MxArray::from_int32(&tail_idx, &[conv_hist_i64])?;
                qkv_2d.take(&idx_arr, 0)?
            } else if let Some(ref idx) = self.prev_indices {
                let lane_qkv =
                    if self.row_offset == 0 && self.row_len == qkv_2d.shape_at(0)? as usize {
                        qkv_2d
                    } else {
                        qkv_2d.slice_axis(0, off_i64, off_i64 + self.row_len as i64)?
                    };
                let taken = lane_qkv.take(idx, 0)?;
                if keep == conv_hist {
                    taken
                } else {
                    taken.slice_axis(0, keep_i64 - conv_hist_i64, keep_i64)?
                }
            } else {
                qkv_2d.slice_axis(0, off_i64 + keep_i64 - conv_hist_i64, off_i64 + keep_i64)?
            }
        } else {
            let old_2d = match old_conv {
                Some(prev) => {
                    if prev.ndim()? == 3 {
                        prev.squeeze(Some(&[0]))?
                    } else {
                        prev.clone()
                    }
                }
                None => {
                    MxArray::zeros(&[conv_hist_i64, qkv_2d.shape_at(1)?], Some(qkv_2d.dtype()?))?
                }
            };
            let kept_old = old_2d.slice_axis(0, keep_i64, conv_hist_i64)?;
            let kept_new = if is_contiguous_prefix {
                qkv_2d.slice_axis(0, off_i64, off_i64 + keep_i64)?
            } else if self.row_offset == 0
                && let Some(ref idx) = self.prev_indices
            {
                qkv_2d.take(idx, 0)?
            } else if self.accepted_nodes.len() >= keep {
                let shifted: Vec<i32> = self.accepted_nodes[..keep]
                    .iter()
                    .map(|&n| self.row_offset as i32 + n)
                    .collect();
                let idx_arr = MxArray::from_int32(&shifted, &[keep_i64])?;
                qkv_2d.take(&idx_arr, 0)?
            } else if let Some(ref idx) = self.prev_indices {
                let lane_qkv = qkv_2d.slice_axis(0, off_i64, off_i64 + self.row_len as i64)?;
                lane_qkv.take(idx, 0)?
            } else {
                qkv_2d.slice_axis(0, off_i64, off_i64 + keep_i64)?
            };
            MxArray::concatenate(&kept_old, &kept_new, 0)?
        };
        Ok(Some(new_conv))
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
    prev_qkv: Option<(i64, MxArray)>,
    state: Option<((i64, i64, i64), MxArray)>,
    prev: Option<((i64, i64, i64, i64), (MxArray, MxArray, MxArray, MxArray))>,
}

impl CudaTreeGdnDummyCache {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn get_or_init(
        &mut self,
        need_state: bool,
        need_conv: bool,
        need_prev_qkv: bool,
        need_prev: bool,
        conv_width: i64,
        kh: i64,
        nh: i64,
        kd: i64,
        vd: i64,
    ) -> Result<(
        Option<MxArray>,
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

        let prev_qkv = if need_prev_qkv {
            if let Some((k, ref pq)) = self.prev_qkv
                && k == conv_width
            {
                Some(pq.clone())
            } else {
                let z = MxArray::zeros(&[1, conv_width], Some(DType::BFloat16))?;
                newly_created.push(z.clone());
                self.prev_qkv = Some((conv_width, z.clone()));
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

        Ok((state, conv, prev_qkv, prev))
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

    /// Build lazy replayed recurrent states (and settled conv histories when
    /// `p.prev_qkv.is_some()`) for any non-empty `self.cuda_pending_gdn` slots
    /// without mutating `self.caches` or `self.cuda_pending_gdn` and without
    /// synchronizing the GPU stream.
    pub(super) fn build_cuda_pending_gdn_settle_pairs(
        &self,
    ) -> Result<Vec<(usize, MxArray, Option<MxArray>)>> {
        if !self.cuda_pending_gdn.iter().any(Option::is_some) {
            return Ok(Vec::new());
        }
        let nh = self.config.linear_num_value_heads as i64;
        let kd = self.config.linear_key_head_dim as i64;
        let vd = self.config.linear_value_head_dim as i64;
        let conv_hist = self.config.linear_conv_kernel_dim.saturating_sub(1);
        let tiled = self.gguf();
        let mut settled_pairs: Vec<(usize, MxArray, Option<MxArray>)> = Vec::new();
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
            let settled_conv = p.rebuild_settled_conv(self.caches[i].conv.as_ref(), conv_hist)?;
            settled_pairs.push((i, settled, settled_conv));
        }
        Ok(settled_pairs)
    }

    /// Fold any remaining pending CUDA deferred GDN updates into
    /// `self.caches[i].recurrent` (and `self.caches[i].conv` when deferred
    /// `prev_qkv` is present) via `gdn::replay` and clear `cuda_pending_gdn`.
    /// Atomic: borrows `cuda_pending_gdn` and evaluates every replayed state
    /// and settled conv FIRST; only commits `caches[i]` and clears
    /// `cuda_pending_gdn` once `eval_arrays_with_context` returns `Ok(())`.
    /// Must be called on turn finish, `Drop`, or before any non-deferred step.
    pub fn settle_cuda_pending_gdn(&mut self) -> Result<()> {
        if !self.cuda_pending_gdn.iter().any(Option::is_some) {
            return Ok(());
        }
        let settled_pairs = self.build_cuda_pending_gdn_settle_pairs()?;
        if !settled_pairs.is_empty() {
            let mut refs: Vec<&MxArray> = Vec::with_capacity(settled_pairs.len() * 2);
            for (_, rec, conv_opt) in &settled_pairs {
                refs.push(rec);
                if let Some(conv) = conv_opt {
                    refs.push(conv);
                }
            }
            MxArray::eval_arrays_with_context(&refs, "qwen4::decoder::settle_gdn")?;
        }
        for (i, settled, settled_conv) in settled_pairs {
            self.caches[i].recurrent = Some(settled);
            if let Some(conv) = settled_conv {
                self.caches[i].conv = Some(conv);
            }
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
        self.ensure_cuda_pending_gdn_len();
        let prev_pending = self.cuda_pending_gdn[i].take();
        let orig_conv = cache.conv.clone();
        // Defensive guard: if the previous cycle deferred `conv` rebuild into
        // `prev_pending.prev_qkv` (e.g., handoff from tree verify to flat 4-row
        // verify), settle `cache.conv` before `math::gdn_prepare`.
        if let Some(ref pend) = prev_pending {
            let conv_hist = c.linear_conv_kernel_dim.saturating_sub(1);
            match pend.rebuild_settled_conv(cache.conv.as_ref(), conv_hist) {
                Ok(Some(settled_conv)) => {
                    cache.conv = Some(settled_conv);
                }
                Ok(None) => {}
                Err(err) => {
                    self.cuda_pending_gdn[i] = prev_pending;
                    return Err(err);
                }
            }
        }
        let pre_conv = cache.conv.clone();
        let Some([q, k, v, decay, beta]) = (match math::gdn_prepare(
            &projections.qkv,
            &projections.a,
            &projections.b,
            &conv,
            &mut cache.conv,
            &scale,
            &dt,
        ) {
            Ok(opt) => opt,
            Err(err) => {
                cache.conv = orig_conv;
                self.cuda_pending_gdn[i] = prev_pending;
                return Err(err);
            }
        }) else {
            cache.conv = orig_conv;
            self.cuda_pending_gdn[i] = prev_pending;
            return Ok(None);
        };
        // Move `cache.recurrent` out so `state_base` is uniquely owned (enabling
        // in-place buffer donation via `mlx::core::is_donatable()` when supported).
        let (had_recurrent, state_base) = match cache.recurrent.take() {
            Some(s) => (true, s),
            None => (
                false,
                match MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32)) {
                    Ok(z) => z,
                    Err(err) => {
                        cache.conv = orig_conv;
                        self.cuda_pending_gdn[i] = prev_pending;
                        return Err(err);
                    }
                },
            ),
        };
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
                cache.conv = orig_conv;
                return Err(err);
            }
        }) else {
            if had_recurrent {
                cache.recurrent = Some(state_base);
            }
            self.cuda_pending_gdn[i] = prev_pending;
            cache.conv = orig_conv;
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

    /// Tree-verify CUDA deferred GDN step: routes through
    /// `gdn_tree_batch_lanes_cuda` (`L = 1`) so any deferred `prev_qkv` conv
    /// update and `(k, v, g, beta)` recurrent update fold in-register in 2
    /// launches, falling back cleanly to `gdn::prepare_tree` +
    /// `gdn::tree_step_deferred_with_gate_inplace` if rejected.
    ///
    /// Both fast and fallback paths leave `cache.conv` and `tape.pre_conv` at
    /// the settled pre-current-wave conv history so `commit_tree_deferred_inner`
    /// never rebuilds `conv` at commit time.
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
        let row_len = if projections.qkv.ndim()? == 3 {
            projections.qkv.shape_at(1)? as usize
        } else {
            projections.qkv.shape_at(0)? as usize
        };
        let conv_width = (2 * kh + nh) * kd;

        self.ensure_cuda_pending_gdn_len();
        let prev_pending = self.cuda_pending_gdn[i].take();
        let orig_conv = cache.conv.clone();
        let taken_state = cache.recurrent.take();

        // Fast path: route through `gdn_tree_batch_lanes_cuda` with `L = 1` so
        // `prev_qkv` conv fold and recurrent fold execute in 2 fused launches.
        let can_try_batch = matches!(norm_w.dtype()?, DType::Float32 | DType::BFloat16)
            && prev_pending.as_ref().is_none_or(|pend| {
                pend.keep <= 16
                    && (pend.prev_indices.is_none() || pend.accepted_nodes.len() >= pend.keep)
            });
        if can_try_batch {
            let mut prev_keep_val = 0i32;
            let mut prev_indices_vals = [0i32; 16];
            let mut active_prev_mask = 0u32;
            let mut active_prev_conv_mask = 0u32;
            let need_dummy_state = taken_state.is_none();
            let need_dummy_conv = cache.conv.is_none();
            let mut need_dummy_prev = true;
            let mut need_dummy_prev_qkv = true;

            if let Some(pend) = prev_pending.as_ref().filter(|p| p.keep > 0) {
                prev_keep_val = pend.keep as i32;
                active_prev_mask = 1u32;
                need_dummy_prev = false;
                if pend.prev_qkv.is_some() {
                    active_prev_conv_mask = 1u32;
                    need_dummy_prev_qkv = false;
                }
                let base = pend.row_offset as i32;
                for (j, slot) in prev_indices_vals[..pend.keep].iter_mut().enumerate() {
                    let local = pend.accepted_nodes.get(j).copied().unwrap_or(j as i32);
                    *slot = base + local;
                }
            }

            let batch_res =
                (|| -> Result<Option<crate::kernels::qwen4::GdnTreeBatchLanesOutputs>> {
                    let (dummy_state, dummy_conv, dummy_prev_qkv, dummy_prev) =
                        self.cuda_tree_gdn_dummies.get_or_init(
                            need_dummy_state,
                            need_dummy_conv,
                            need_dummy_prev_qkv,
                            need_dummy_prev,
                            conv_width,
                            kh,
                            nh,
                            kd,
                            vd,
                        )?;
                    let mut pack = crate::array::PackedU32Builder::with_capacity(20, 3);
                    let roff_slot = pack.push_i32(&[0, row_len as i32], &[2])?;
                    let pkeep_slot = pack.push_i32(&[prev_keep_val], &[1])?;
                    let pidx_slot = pack.push_i32(&prev_indices_vals, &[1, 16])?;
                    let packed = pack.finish()?;

                    let inplace_state_mask = if active_prev_mask != 0
                        && let Some(state) = taken_state.as_ref()
                        && std::sync::Arc::strong_count(&state.handle) == 1
                        && unsafe { mlx_sys::mlx_array_is_available(state.as_raw_ptr()) }
                        && state.shape()?.as_ref() == [1, nh, vd, kd]
                        && state.dtype()? == DType::Float32
                    {
                        1u32
                    } else {
                        0u32
                    };

                    let s_ref = match taken_state.as_ref() {
                        Some(s) => s,
                        None => dummy_state.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 solo tree GDN missing dummy_state")
                        })?,
                    };
                    let c_ref = match cache.conv.as_ref() {
                        Some(c_arr) => c_arr,
                        None => dummy_conv.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 solo tree GDN missing dummy_conv")
                        })?,
                    };
                    let (pqkv_ref, pk_ref, pv_ref, pg_ref, pb_ref) =
                        if let Some(pend) = prev_pending.as_ref().filter(|p| p.keep > 0) {
                            let pqkv = match pend.prev_qkv.as_ref() {
                                Some(q) => q,
                                None => dummy_prev_qkv.as_ref().ok_or_else(|| {
                                    Error::from_reason("Qwen4 solo tree GDN missing dummy_prev_qkv")
                                })?,
                            };
                            (pqkv, &pend.k, &pend.v, &pend.g, &pend.beta)
                        } else {
                            let pqkv = dummy_prev_qkv.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 solo tree GDN missing dummy_prev_qkv")
                            })?;
                            let (dk, dv, dg, db) = dummy_prev.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 solo tree GDN missing dummy_prev")
                            })?;
                            (pqkv, dk, dv, dg, db)
                        };

                    crate::kernels::qwen4::gdn_tree_batch_lanes_cuda(
                        &projections.qkv,
                        &projections.z,
                        &projections.a,
                        &projections.b,
                        &conv,
                        &scale,
                        &dt,
                        &norm_w,
                        &packed[roff_slot.index()],
                        &views.conv_taps_i32,
                        &views.parent_i32,
                        &packed[pkeep_slot.index()],
                        &packed[pidx_slot.index()],
                        &[s_ref],
                        &[c_ref],
                        &[pqkv_ref],
                        &[pk_ref],
                        &[pv_ref],
                        &[pg_ref],
                        &[pb_ref],
                        active_prev_mask,
                        active_prev_conv_mask,
                        inplace_state_mask,
                        c.rms_norm_eps,
                        self.gguf(),
                        c.output_gate_type == "sigmoid",
                    )
                })();

            match batch_res {
                Ok(Some(batch_out)) => {
                    let crate::kernels::qwen4::GdnTreeBatchLanesOutputs {
                        out,
                        k_tape,
                        v_tape,
                        g_tape,
                        beta_tape,
                        mut conv_outs,
                        mut state_outs,
                    } = batch_out;
                    if active_prev_conv_mask != 0 {
                        cache.conv = Some(conv_outs.remove(0));
                    }
                    let pre_conv = cache.conv.clone();
                    if active_prev_mask != 0 {
                        cache.recurrent = Some(state_outs.remove(0));
                    } else {
                        cache.recurrent = taken_state;
                    }
                    return Ok((
                        out,
                        VerifyGdnLayerTape {
                            qkv: projections.qkv.clone(),
                            pre_conv,
                            k: k_tape,
                            v: v_tape,
                            g: g_tape,
                            beta: beta_tape,
                            row_offset: 0,
                            row_len,
                        },
                    ));
                }
                Ok(None) => {}
                Err(err) => {
                    cache.recurrent = taken_state;
                    cache.conv = orig_conv;
                    self.cuda_pending_gdn[i] = prev_pending;
                    return Err(err);
                }
            }
        }

        // Clean fallback when `gdn_tree_batch_lanes_cuda` returns `Ok(None)`
        // (or is bypassed): rebuild `cache.conv` if `prev_qkv.is_some()` before
        // calling `gdn::prepare_tree`, then leave `cache.conv` at the settled
        // pre-wave conv (`pre_conv`) to match `commit_tree_deferred_inner`.
        if let Some(ref pend) = prev_pending {
            let conv_hist = c.linear_conv_kernel_dim.saturating_sub(1);
            match pend.rebuild_settled_conv(cache.conv.as_ref(), conv_hist) {
                Ok(Some(settled_conv)) => {
                    cache.conv = Some(settled_conv);
                }
                Ok(None) => {}
                Err(err) => {
                    cache.recurrent = taken_state;
                    cache.conv = orig_conv;
                    self.cuda_pending_gdn[i] = prev_pending;
                    return Err(err);
                }
            }
        }
        let pre_conv = cache.conv.clone();
        let old_conv = match &pre_conv {
            Some(s) => s.clone(),
            None => match MxArray::zeros(&[3, conv_width], Some(DType::BFloat16)) {
                Ok(z) => z,
                Err(err) => {
                    cache.recurrent = taken_state;
                    cache.conv = orig_conv;
                    self.cuda_pending_gdn[i] = prev_pending;
                    return Err(err);
                }
            },
        };
        let prep_res = crate::kernels::gdn::prepare_tree(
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
        );
        let [q, k, v, decay, beta, _next_conv] = match prep_res {
            Ok(Some(arrs)) => arrs,
            Ok(None) => {
                cache.recurrent = taken_state;
                cache.conv = orig_conv;
                self.cuda_pending_gdn[i] = prev_pending;
                return Err(Error::from_reason("Qwen4 CUDA gdn::prepare_tree failed"));
            }
            Err(err) => {
                cache.recurrent = taken_state;
                cache.conv = orig_conv;
                self.cuda_pending_gdn[i] = prev_pending;
                return Err(err);
            }
        };
        let (had_recurrent, state_base) = match taken_state {
            Some(s) => (true, s),
            None => (
                false,
                match MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32)) {
                    Ok(z) => z,
                    Err(err) => {
                        cache.conv = orig_conv;
                        self.cuda_pending_gdn[i] = prev_pending;
                        return Err(err);
                    }
                },
            ),
        };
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
                cache.conv = orig_conv;
                self.cuda_pending_gdn[i] = prev_pending;
                return Err(err);
            }
        }) else {
            if had_recurrent {
                cache.recurrent = Some(state_base);
            }
            cache.conv = orig_conv;
            self.cuda_pending_gdn[i] = prev_pending;
            return Err(Error::from_reason(
                "Qwen4 CUDA gdn::tree_step_deferred_with_gate failed",
            ));
        };
        cache.conv = pre_conv.clone();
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
