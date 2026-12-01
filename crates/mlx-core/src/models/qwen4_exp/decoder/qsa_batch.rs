//! Wave-2 batched Metal deferred-fold GDN, batched paged QSA, and zero-clone
//! `VerifyLaneTicket` state management for `qwen4_exp`.
//!
//! - **Batched deferred-fold GDN**: 1 AOT Metal dispatch per GDN layer across
//!   all `L ∈ 1..=4` lanes (`qwen4_gdn_verify_batch_deferred`, 36 dispatches/wave),
//!   folding prior accepted `0..prev_keep[l]` steps in registers and emitting a
//!   tiny tape (`~9.4 MiB`/wave across 4 lanes vs `1.76 GiB` of discarded FP32
//!   states). Lazy settlement (`qwen4_gdn_replay_settle`, 0 extra CPU<->GPU sync)
//!   runs whenever a lane leaves speculative verify.
//! - **Batched paged QSA**: batches `q_norm` + `k_norm` + multi-lane RoPE once
//!   across all `T_tot` rows, writes per-lane KV rows, compresses/scores indexer
//!   blocks once per lane, and runs ONE AOT `qwen4_paged_qsa_attention_batch`
//!   dispatch reading directly from the paged KV pool (12 dispatches/wave, zero
//!   `gather_window` intermediate copies, zero `LayerCache` clones).

use super::super::paged;
use super::*;
use crate::transformer::paged_kv_cache_adapter::build_decode_block_ids;

/// Pending Metal deferred GDN recurrent + conv update from the last committed
/// speculative verify wave. Folded in-register by the next wave's
/// `qwen4_gdn_verify_batch_deferred`, or lazily settled via
/// `qwen4_gdn_replay_settle` before any path reads `caches[i]` outside verify.
#[derive(Clone)]
pub(in super::super) struct MetalPendingGdn {
    pub(in super::super) qkv: MxArray,
    pub(in super::super) k: MxArray,
    pub(in super::super) v: MxArray,
    pub(in super::super) g: MxArray,
    pub(in super::super) beta: MxArray,
    /// Bitmask of accepted rows from the prior speculative wave/tree:
    /// bit `r` set means row `r` (`0..32`) was committed along the accepted
    /// path. Contiguous 1D commits use `(1u32 << keep) - 1`; tree commits set
    /// the bits of `accepted_nodes` in strictly ascending order.
    pub(in super::super) path_mask: u32,
}

impl MetalPendingGdn {
    pub(in super::super) fn mask_from_keep(keep: usize) -> u32 {
        if keep == 0 {
            0
        } else if keep >= 32 {
            u32::MAX
        } else {
            (1u32 << keep) - 1
        }
    }

    pub(in super::super) fn mask_from_nodes(nodes: &[usize]) -> u32 {
        let mut mask = 0u32;
        for &node in nodes {
            if node < 32 {
                mask |= 1u32 << node;
            }
        }
        mask
    }

    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        [&self.qkv, &self.k, &self.v, &self.g, &self.beta].into_iter()
    }
}

/// Per-layer GDN speculative tape captured for one lane during `verify_lanes`.
pub(in super::super) enum GdnVerifyTape {
    /// Deferred Metal path: stages the settled pre-wave `(settled_state,
    /// settled_conv)` (without mutating `lane.state` before `verify_lanes_pass`
    /// completes) plus the lightweight per-row speculative tape `(qkv, k, v, g,
    /// beta)`. Zero speculative states!
    Deferred {
        settled_state: MxArray,
        settled_conv: MxArray,
        qkv: MxArray,
        k: MxArray,
        v: MxArray,
        g: MxArray,
        beta: MxArray,
    },
    /// Fallback for tiny non-Flash-Next fixture dims / non-Metal builds.
    Fallback {
        pre_conv: Option<MxArray>,
        pre_recurrent: Option<MxArray>,
        after: Vec<(Option<MxArray>, Option<MxArray>)>,
    },
}

impl GdnVerifyTape {
    pub(super) fn arrays(&self) -> Vec<&MxArray> {
        match self {
            Self::Deferred {
                settled_state,
                settled_conv,
                qkv,
                k,
                v,
                g,
                beta,
            } => vec![settled_state, settled_conv, qkv, k, v, g, beta],
            Self::Fallback {
                pre_conv,
                pre_recurrent,
                after,
            } => pre_conv
                .iter()
                .chain(pre_recurrent.iter())
                .chain(after.iter().flat_map(|(c, r)| c.iter().chain(r.iter())))
                .collect(),
        }
    }
}

/// Per-layer PLE speculative tape captured for one lane during `verify_lanes`.
pub(in super::super) struct PleVerifyTape {
    pub(in super::super) pre_conv: Option<MxArray>,
    /// `[r_l, 4H]` post-`norm_conv` rows before dilated causal convolution.
    pub(in super::super) conv_in: MxArray,
}

/// Per-layer QSA speculative tape captured for one lane during `verify_lanes`.
pub(in super::super) struct QsaVerifyTape {
    pub(in super::super) pre_index_blocks: usize,
    pub(in super::super) pre_index_tail: Vec<MxArray>,
    /// `[r_l, indexer_head_dim]` indexer key rows for this wave.
    pub(in super::super) ik_rows: MxArray,
    /// Only populated by the non-paged flat-cache fallback.
    pub(in super::super) flat_fallback: Option<Vec<LayerCache>>,
}

/// Zero-clone speculative verification ticket for one lane.
/// Replaces `VerifyLane::after: Vec<DecoderState>` and `Pending::after`.
pub(in super::super) struct VerifyLaneTicket {
    pub(in super::super) base_history_len: usize,
    pub(in super::super) tokens: Vec<u32>,
    pub(in super::super) hidden_rows: Vec<MxArray>,
    pub(in super::super) taps: Option<TappedRows>,
    pub(in super::super) gdn_tapes: Vec<Option<GdnVerifyTape>>,
    pub(in super::super) ple_tapes: Vec<Option<PleVerifyTape>>,
    pub(in super::super) qsa_tapes: Vec<Option<QsaVerifyTape>>,
}

impl VerifyLaneTicket {
    pub(in super::super) fn new(base_history_len: usize, tokens: Vec<u32>, layers: usize) -> Self {
        Self {
            base_history_len,
            tokens,
            hidden_rows: Vec::new(),
            taps: None,
            gdn_tapes: (0..layers).map(|_| None).collect(),
            ple_tapes: (0..layers).map(|_| None).collect(),
            qsa_tapes: (0..layers).map(|_| None).collect(),
        }
    }

    pub(super) fn arrays(&self) -> Vec<&MxArray> {
        let mut out: Vec<&MxArray> = Vec::new();
        out.extend(self.hidden_rows.iter());
        if let Some(taps) = &self.taps {
            out.extend(taps.hidden.iter());
        }
        for tape in self.gdn_tapes.iter().flatten() {
            out.extend(tape.arrays());
        }
        for tape in self.ple_tapes.iter().flatten() {
            out.push(&tape.conv_in);
            if let Some(pre) = &tape.pre_conv {
                out.push(pre);
            }
        }
        for tape in self.qsa_tapes.iter().flatten() {
            out.push(&tape.ik_rows);
            out.extend(tape.pre_index_tail.iter());
            if let Some(flat) = &tape.flat_fallback {
                for c in flat {
                    out.extend(c.arrays());
                }
            }
        }
        out
    }
}

/// Per-layer staged GDN commit update produced by [`VerifyLaneTicket::prepare_commit`].
pub(in super::super) enum PreparedGdnUpdate {
    /// Not a GDN layer.
    None,
    /// Deferred Metal path: install settled pre-wave `(recurrent, conv)` and
    /// arm `metal_pending_gdn[i]` (`Some` when `keep > 0`, `None` when
    /// `keep == 0`).
    Deferred {
        settled_state: MxArray,
        settled_conv: MxArray,
        pending: Option<MetalPendingGdn>,
    },
    /// Fallback path: clear `metal_pending_gdn[i]` and replace `conv`/`recurrent`.
    Fallback {
        conv: Option<MxArray>,
        recurrent: Option<MxArray>,
    },
}

/// Per-layer staged QSA commit update produced by [`VerifyLaneTicket::prepare_commit`].
pub(in super::super) enum PreparedQsaUpdate {
    /// Not a QSA layer, or non-paged flat fallback with `keep == 0`.
    None,
    /// Paged QSA: replace `index_blocks` and `index_tail`.
    Paged {
        index_blocks: usize,
        index_tail: Vec<MxArray>,
    },
    /// Non-paged flat QSA (`keep > 0`): replace flat KV + indexer fields.
    Flat(Box<LayerCache>),
}

/// Fully staged, infallibly applicable commit payload produced by
/// [`VerifyLaneTicket::prepare_commit`]. Building this performs every fallible
/// lazy GPU op (`advance_conv_history`, `slice_axis`) without mutating
/// `Decoder` or cloning `DecoderState`, so `commit_mtp` can evaluate any
/// non-direct frontier arrays BEFORE rolling back paged KV, removing the
/// pending ticket, or mutating decoder state.
pub(in super::super) struct PreparedTicketCommit {
    base_history_len: usize,
    accepted_tokens: Vec<u32>,
    last_chunk_hidden: Option<MxArray>,
    ple_conv: Vec<Option<Option<MxArray>>>,
    gdn: Vec<PreparedGdnUpdate>,
    qsa: Vec<PreparedQsaUpdate>,
}

impl PreparedTicketCommit {
    pub(in super::super) fn arrays(&self) -> Vec<&MxArray> {
        let mut out: Vec<&MxArray> = Vec::new();
        if let Some(h) = &self.last_chunk_hidden {
            out.push(h);
        }
        for ple in &self.ple_conv {
            if let Some(Some(a)) = ple {
                out.push(a);
            }
        }
        for gdn in &self.gdn {
            match gdn {
                PreparedGdnUpdate::None => {}
                PreparedGdnUpdate::Deferred {
                    settled_state,
                    settled_conv,
                    pending,
                } => {
                    out.push(settled_state);
                    out.push(settled_conv);
                    if let Some(p) = pending {
                        out.extend(p.arrays());
                    }
                }
                PreparedGdnUpdate::Fallback { conv, recurrent } => {
                    out.extend(conv.iter());
                    out.extend(recurrent.iter());
                }
            }
        }
        for qsa in &self.qsa {
            match qsa {
                PreparedQsaUpdate::None => {}
                PreparedQsaUpdate::Paged { index_tail, .. } => {
                    out.extend(index_tail.iter());
                }
                PreparedQsaUpdate::Flat(saved) => {
                    out.extend(saved.arrays());
                }
            }
        }
        out
    }

    fn apply_parts(
        self,
        history: &mut Vec<u32>,
        last_chunk_hidden: &mut Vec<MxArray>,
        caches: &mut [LayerCache],
        metal_pending_gdn: &mut Vec<Option<MetalPendingGdn>>,
    ) {
        let layers = caches.len();
        if metal_pending_gdn.len() != layers {
            metal_pending_gdn.resize(layers, None);
        }
        history.truncate(self.base_history_len);
        history.extend_from_slice(&self.accepted_tokens);
        if let Some(h) = self.last_chunk_hidden {
            *last_chunk_hidden = vec![h];
        }
        for (i, ((ple, gdn), qsa)) in self
            .ple_conv
            .into_iter()
            .zip(self.gdn)
            .zip(self.qsa)
            .enumerate()
        {
            if let Some(val) = ple {
                caches[i].ple_conv = val;
            }
            match gdn {
                PreparedGdnUpdate::None => {}
                PreparedGdnUpdate::Deferred {
                    settled_state,
                    settled_conv,
                    pending,
                } => {
                    caches[i].recurrent = Some(settled_state);
                    caches[i].conv = Some(settled_conv);
                    metal_pending_gdn[i] = pending;
                }
                PreparedGdnUpdate::Fallback { conv, recurrent } => {
                    metal_pending_gdn[i] = None;
                    caches[i].conv = conv;
                    caches[i].recurrent = recurrent;
                }
            }
            match qsa {
                PreparedQsaUpdate::None => {}
                PreparedQsaUpdate::Paged {
                    index_blocks,
                    index_tail,
                } => {
                    caches[i].index_blocks = index_blocks;
                    caches[i].index_tail = index_tail;
                }
                PreparedQsaUpdate::Flat(saved) => {
                    caches[i].keys = saved.keys;
                    caches[i].values = saved.values;
                    caches[i].flat_kv_rows = saved.flat_kv_rows;
                    caches[i].index_tail = saved.index_tail;
                    caches[i].index_keys = saved.index_keys;
                    caches[i].flat_index_blocks = saved.flat_index_blocks;
                    caches[i].index_blocks = saved.index_blocks;
                }
            }
        }
    }

    /// Infallibly apply staged commit updates directly into `decoder` (zero
    /// `DecoderState` clones, preserves `gather_block_cache`).
    pub(in super::super) fn apply_to_decoder(self, decoder: &mut Decoder) {
        decoder.rotary_tables.get_mut().clear();
        decoder.clear_cuda_deferred_gdn();
        self.apply_parts(
            &mut decoder.history,
            &mut decoder.last_chunk_hidden,
            &mut decoder.caches,
            &mut decoder.metal_pending_gdn,
        );
    }

    /// Infallibly apply staged commit updates into a detached `DecoderState`.
    #[cfg(test)]
    pub(in super::super) fn apply_to_state(self, state: &mut DecoderState) {
        self.apply_parts(
            &mut state.history,
            &mut state.last_chunk_hidden,
            &mut state.caches,
            &mut state.metal_pending_gdn,
        );
    }
}

/// Wave-invariant QSA page-table & routing metadata built ONCE per wave (after
/// `record_tokens` allocates physical pages for every lane) and shared across
/// all QSA layers in that wave — eliminating 12x redundant CPU->GPU copies.
pub(super) struct WaveQsaLayout {
    pub(super) page_size: usize,
    pub(super) all_positions: Vec<[i64; 3]>,
    pub(super) any_media: bool,
    pub(super) block_tables: MxArray,
    pub(super) row_to_lane: MxArray,
    pub(super) query_ends: MxArray,
    pub(super) slot_mapping: MxArray,
    pub(super) positions_1d: Option<MxArray>,
}

impl WaveQsaLayout {
    fn build<'a>(
        adapter: &crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
        lanes: impl Iterator<
            Item = (
                crate::transformer::paged_kv_cache_adapter::SeqId,
                &'a DecoderState,
                usize,
            ),
        >,
        num_lanes: usize,
        total_rows: usize,
        mut single_cache: Option<&mut paged::GatherBlockTableCache>,
    ) -> Result<Self> {
        let page_size = adapter.block_size() as usize;
        let mut all_positions: Vec<[i64; 3]> = Vec::with_capacity(total_rows);
        let mut positions_1d_vals: Vec<i32> = Vec::with_capacity(total_rows);
        let mut all_1d = true;
        let mut any_media = false;
        let mut row_to_lane = Vec::with_capacity(total_rows);
        let mut query_ends = Vec::with_capacity(total_rows);
        let mut slot_vals: Vec<i64> = Vec::with_capacity(total_rows);
        let mut lane_block_ids: Vec<Vec<i32>> = Vec::with_capacity(num_lanes);
        let mut cached_single_bt: Option<MxArray> = None;

        for (l_idx, (seq, state, r_l)) in lanes.enumerate() {
            let base = state.history.len();
            let lane_media = !state.positions.is_empty() || state.rope_delta != 0;
            any_media |= lane_media;
            let table = adapter
                .block_table_for(seq)
                .ok_or_else(|| Error::from_reason("Qwen4 batched QSA missing block table"))?;
            for j in 0..r_l {
                let pos = base + j;
                let p3 = if lane_media {
                    state
                        .positions
                        .get(pos)
                        .copied()
                        .unwrap_or([pos as i64 + state.rope_delta; 3])
                } else {
                    [pos as i64; 3]
                };
                if all_1d {
                    if p3[0] == p3[1]
                        && p3[1] == p3[2]
                        && let Ok(p_i32) = i32::try_from(p3[0])
                    {
                        positions_1d_vals.push(p_i32);
                    } else {
                        all_1d = false;
                    }
                }
                let slot = table.absolute_slot_index(pos as u32).ok_or_else(|| {
                    Error::from_reason("Qwen4 batched QSA missing physical slot for wave row")
                })?;
                slot_vals.push(slot);
                all_positions.push(p3);
                row_to_lane.push(l_idx as i32);
                query_ends.push((pos + 1) as i32);
            }
            if num_lanes == 1
                && let Some(cache) = single_cache.as_deref_mut()
            {
                cached_single_bt = Some(cache.get_or_build_row(table, page_size, base + r_l)?);
            } else {
                let bids = build_decode_block_ids(table, 0);
                if bids.len() * page_size < base + r_l {
                    return Err(Error::from_reason(
                        "Qwen4 batched QSA block table does not cover wave rows",
                    ));
                }
                lane_block_ids.push(bids);
            }
        }

        let block_tables = if let Some(bt) = cached_single_bt {
            bt
        } else {
            let max_pages = lane_block_ids
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(1)
                .max(1);
            let mut bt_flat = vec![-1i32; num_lanes * max_pages];
            for (l, bids) in lane_block_ids.iter().enumerate() {
                bt_flat[l * max_pages..l * max_pages + bids.len()].copy_from_slice(bids);
            }
            MxArray::from_int32(&bt_flat, &[num_lanes as i64, max_pages as i64])?
        };
        let row_to_lane = MxArray::from_int32(&row_to_lane, &[total_rows as i64])?;
        let query_ends = MxArray::from_int32(&query_ends, &[total_rows as i64])?;
        let slot_mapping = MxArray::from_int64(&slot_vals, &[total_rows as i64])?;
        let positions_1d = if all_1d {
            Some(MxArray::from_int32(
                &positions_1d_vals,
                &[total_rows as i64],
            )?)
        } else {
            None
        };
        Ok(Self {
            page_size,
            all_positions,
            any_media,
            block_tables,
            row_to_lane,
            query_ends,
            slot_mapping,
            positions_1d,
        })
    }

    pub(super) fn from_verify_lanes(
        adapter: &crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
        lanes: &[VerifyLane],
        single_cache: Option<&mut paged::GatherBlockTableCache>,
    ) -> Result<Self> {
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        Self::build(
            adapter,
            lanes.iter().map(|l| (l.seq, &l.state, l.tokens.len())),
            lanes.len(),
            total_rows,
            single_cache,
        )
    }

    pub(super) fn from_step_lanes(
        adapter: &crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
        lanes: &[Lane],
    ) -> Result<Self> {
        Self::build(
            adapter,
            lanes.iter().map(|l| (l.seq, &l.state, 1usize)),
            lanes.len(),
            lanes.len(),
            None,
        )
    }
}

impl VerifyLaneTicket {
    /// Phase 1 (fallible, non-mutating): build all per-layer commit updates
    /// for `keep ∈ 0..=tokens.len()` without mutating `caches` or cloning
    /// `DecoderState`. Pure lazy GPU ops — zero CPU<->GPU sync!
    pub(in super::super) fn prepare_commit(
        &self,
        caches: &[LayerCache],
        keep: usize,
        config: &Config,
    ) -> Result<PreparedTicketCommit> {
        if keep > self.tokens.len() {
            return Err(Error::from_reason(
                "Qwen4 VerifyLaneTicket commit exceeds verified rows",
            ));
        }
        if keep > 0 && self.hidden_rows.len() < keep {
            return Err(Error::from_reason(
                "Qwen4 VerifyLaneTicket missing hidden rows for commit",
            ));
        }
        let layers = config.num_hidden_layers;
        if caches.len() != layers
            || self.gdn_tapes.len() != layers
            || self.ple_tapes.len() != layers
            || self.qsa_tapes.len() != layers
        {
            return Err(Error::from_reason(
                "Qwen4 VerifyLaneTicket layer count mismatch",
            ));
        }
        let last_chunk_hidden = (keep > 0).then(|| self.hidden_rows[keep - 1].clone());
        let ratio = config.indexer_compress_ratio.max(1);
        let mut ple_conv = Vec::with_capacity(layers);
        let mut gdn = Vec::with_capacity(layers);
        let mut qsa = Vec::with_capacity(layers);
        for i in 0..layers {
            if let Some(tape) = &self.ple_tapes[i] {
                let next_ple = math::advance_conv_history(
                    tape.pre_conv.as_ref(),
                    &tape.conv_in,
                    keep,
                    config.ple_conv_kernel_size,
                    config.ngram_size,
                )?;
                ple_conv.push(Some(next_ple));
            } else {
                ple_conv.push(None);
            }

            if let Some(tape) = &self.gdn_tapes[i] {
                match tape {
                    GdnVerifyTape::Deferred {
                        settled_state,
                        settled_conv,
                        qkv,
                        k,
                        v,
                        g,
                        beta,
                    } => {
                        let pending = (keep > 0).then(|| MetalPendingGdn {
                            qkv: qkv.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            g: g.clone(),
                            beta: beta.clone(),
                            path_mask: MetalPendingGdn::mask_from_keep(keep),
                        });
                        gdn.push(PreparedGdnUpdate::Deferred {
                            settled_state: settled_state.clone(),
                            settled_conv: settled_conv.clone(),
                            pending,
                        });
                    }
                    GdnVerifyTape::Fallback {
                        pre_conv,
                        pre_recurrent,
                        after,
                    } => {
                        if keep == 0 {
                            gdn.push(PreparedGdnUpdate::Fallback {
                                conv: pre_conv.clone(),
                                recurrent: pre_recurrent.clone(),
                            });
                        } else {
                            let (c, r) = after.get(keep - 1).ok_or_else(|| {
                                Error::from_reason(
                                    "Qwen4 VerifyLaneTicket missing GDN fallback row",
                                )
                            })?;
                            gdn.push(PreparedGdnUpdate::Fallback {
                                conv: c.clone(),
                                recurrent: r.clone(),
                            });
                        }
                    }
                }
            } else {
                gdn.push(PreparedGdnUpdate::None);
            }

            if let Some(tape) = &self.qsa_tapes[i] {
                if let Some(flat) = &tape.flat_fallback {
                    if keep > 0 {
                        let saved = flat.get(keep - 1).ok_or_else(|| {
                            Error::from_reason("Qwen4 VerifyLaneTicket missing QSA flat row")
                        })?;
                        qsa.push(PreparedQsaUpdate::Flat(Box::new(saved.clone())));
                    } else {
                        qsa.push(PreparedQsaUpdate::None);
                    }
                } else {
                    let pre_tail_len = tape.pre_index_tail.len();
                    let total = pre_tail_len + keep;
                    let new_blocks = total / ratio;
                    let rem = total % ratio;
                    let index_blocks = tape.pre_index_blocks + new_blocks;
                    let index_tail = if rem == 0 {
                        Vec::new()
                    } else if new_blocks == 0 {
                        let mut tail = tape.pre_index_tail.clone();
                        for j in 0..keep {
                            tail.push(tape.ik_rows.slice_axis(0, j as i64, j as i64 + 1)?);
                        }
                        tail
                    } else {
                        let start = keep - rem;
                        let mut tail = Vec::with_capacity(rem);
                        for j in start..keep {
                            tail.push(tape.ik_rows.slice_axis(0, j as i64, j as i64 + 1)?);
                        }
                        tail
                    };
                    qsa.push(PreparedQsaUpdate::Paged {
                        index_blocks,
                        index_tail,
                    });
                }
            } else {
                qsa.push(PreparedQsaUpdate::None);
            }
        }
        Ok(PreparedTicketCommit {
            base_history_len: self.base_history_len,
            accepted_tokens: self.tokens[..keep].to_vec(),
            last_chunk_hidden,
            ple_conv,
            gdn,
            qsa,
        })
    }

    /// Apply `keep ∈ 0..=tokens.len()` accepted verify rows in-place onto
    /// `state` (which holds the settled pre-wave frontier). Pure lazy GPU ops
    /// — zero `DecoderState` clones and zero CPU<->GPU sync!
    #[cfg(test)]
    pub(in super::super) fn commit_into(
        self,
        state: &mut DecoderState,
        keep: usize,
        config: &Config,
    ) -> Result<()> {
        let prepared = self.prepare_commit(&state.caches, keep, config)?;
        prepared.apply_to_state(state);
        Ok(())
    }
}

impl Decoder {
    /// Lazily fold any pending Metal deferred GDN updates into
    /// `self.caches[i].recurrent` and `self.caches[i].conv` via
    /// `qwen4_gdn_replay_settle` (pure lazy GPU op, ZERO extra CPU<->GPU sync!).
    pub(in super::super) fn settle_metal_pending_gdn(&mut self) -> Result<()> {
        if !self.metal_pending_gdn.iter().any(Option::is_some) {
            return Ok(());
        }
        let c = self.config.clone();
        let nh = c.linear_num_value_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
        let width = 2 * c.linear_num_key_heads as i64 * kd + nh * vd;
        let tiled = self.gguf();
        for (i, slot) in self.metal_pending_gdn.iter_mut().enumerate() {
            let Some(p) = slot.as_ref() else {
                continue;
            };
            if p.path_mask == 0 {
                *slot = None;
                continue;
            }
            let state_in = match &self.caches[i].recurrent {
                Some(s) => s.clone(),
                None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            };
            let conv_in = match &self.caches[i].conv {
                Some(h) => h.reshape(&[1, hist_len, width])?,
                None => MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?,
            };
            let p_rows = p.qkv.shape_at(0)? as i32;
            let prev_row_offsets = MxArray::from_int32(&[0, p_rows], &[2])?;
            let prev_keep = MxArray::from_uint32(&[p.path_mask], &[1])?;
            let (state_out, conv_out) = crate::kernels::qwen4::metal::gdn_replay_settle(
                &state_in,
                &conv_in,
                &p.qkv,
                &p.k,
                &p.v,
                &p.g,
                &p.beta,
                &prev_row_offsets,
                &prev_keep,
                tiled,
            )?
            .ok_or_else(|| Error::from_reason("Qwen4 Metal deferred GDN settle replay failed"))?;
            let conv_out = conv_out.reshape(&[hist_len, width])?;
            self.caches[i].recurrent = Some(state_out);
            self.caches[i].conv = Some(conv_out);
            *slot = None;
        }
        Ok(())
    }

    /// Lazily settle pending Metal deferred GDN across multiple `DecoderState`s
    /// in ONE batched `qwen4_gdn_replay_settle` dispatch per GDN layer (0 sync!).
    pub(super) fn settle_lanes_metal_pending_gdn(&self, lanes: &mut [Lane]) -> Result<()> {
        if !lanes
            .iter()
            .any(|l| l.state.metal_pending_gdn.iter().any(Option::is_some))
        {
            return Ok(());
        }
        let c = &self.config;
        let nh = c.linear_num_value_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
        let width = 2 * c.linear_num_key_heads as i64 * kd + nh * vd;
        let tiled = self.gguf();
        let layers = c.num_hidden_layers;
        for i in 0..layers {
            let active_indices: Vec<usize> = lanes
                .iter()
                .enumerate()
                .filter_map(|(idx, l)| {
                    l.state
                        .metal_pending_gdn
                        .get(i)
                        .and_then(|s| s.as_ref())
                        .filter(|p| p.path_mask != 0)
                        .map(|_| idx)
                })
                .collect();
            if active_indices.is_empty() {
                for l in lanes.iter_mut() {
                    if let Some(slot) = l.state.metal_pending_gdn.get_mut(i) {
                        *slot = None;
                    }
                }
                continue;
            }
            let n = active_indices.len();
            let mut states_in = Vec::with_capacity(n);
            let mut convs_in = Vec::with_capacity(n);
            let mut pqkvs = Vec::with_capacity(n);
            let mut pks = Vec::with_capacity(n);
            let mut pvs = Vec::with_capacity(n);
            let mut pgs = Vec::with_capacity(n);
            let mut pbs = Vec::with_capacity(n);
            let mut proffs = Vec::with_capacity(n + 1);
            let mut pkeeps: Vec<u32> = Vec::with_capacity(n);
            proffs.push(0i32);
            let mut cursor = 0i32;
            for &idx in &active_indices {
                let st = &lanes[idx].state;
                let p = st.metal_pending_gdn[i].as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 batched GDN settle lost pending entry")
                })?;
                let s_in = match &st.caches[i].recurrent {
                    Some(s) => s.clone(),
                    None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
                };
                let c_in = match &st.caches[i].conv {
                    Some(h) => h.reshape(&[1, hist_len, width])?,
                    None => MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?,
                };
                let rows = p.qkv.shape_at(0)? as i32;
                cursor += rows;
                proffs.push(cursor);
                pkeeps.push(p.path_mask);
                states_in.push(s_in);
                convs_in.push(c_in);
                pqkvs.push(p.qkv.clone());
                pks.push(p.k.clone());
                pvs.push(p.v.clone());
                pgs.push(p.g.clone());
                pbs.push(p.beta.clone());
            }
            let cat = |items: &[MxArray]| -> Result<MxArray> {
                if items.len() == 1 {
                    Ok(items[0].clone())
                } else {
                    MxArray::concatenate_many(items.iter().collect(), Some(0))
                }
            };
            let state_batch = cat(&states_in)?;
            let conv_batch = cat(&convs_in)?;
            let pqkv_batch = cat(&pqkvs)?;
            let pk_batch = cat(&pks)?;
            let pv_batch = cat(&pvs)?;
            let pg_batch = cat(&pgs)?;
            let pb_batch = cat(&pbs)?;
            let proff_arr = MxArray::from_int32(&proffs, &[proffs.len() as i64])?;
            let pkeep_arr = MxArray::from_uint32(&pkeeps, &[pkeeps.len() as i64])?;
            let (state_out, conv_out) = crate::kernels::qwen4::metal::gdn_replay_settle(
                &state_batch,
                &conv_batch,
                &pqkv_batch,
                &pk_batch,
                &pv_batch,
                &pg_batch,
                &pb_batch,
                &proff_arr,
                &pkeep_arr,
                tiled,
            )?
            .ok_or_else(|| Error::from_reason("Qwen4 batched Metal GDN settle replay failed"))?;
            let mut updates = Vec::with_capacity(n);
            for slot_idx in 0..n {
                let s_l = if n == 1 {
                    state_out.clone()
                } else {
                    state_out.slice_axis(0, slot_idx as i64, slot_idx as i64 + 1)?
                };
                let c_l = conv_out
                    .slice_axis(0, slot_idx as i64, slot_idx as i64 + 1)?
                    .reshape(&[hist_len, width])?;
                updates.push((s_l, c_l));
            }
            for (&lane_idx, (s_l, c_l)) in active_indices.iter().zip(updates) {
                lanes[lane_idx].state.caches[i].recurrent = Some(s_l);
                lanes[lane_idx].state.caches[i].conv = Some(c_l);
                lanes[lane_idx].state.metal_pending_gdn[i] = None;
            }
            for l in lanes.iter_mut() {
                if let Some(slot) = l.state.metal_pending_gdn.get_mut(i)
                    && slot.as_ref().is_some_and(|p| p.path_mask == 0)
                {
                    *slot = None;
                }
            }
        }
        Ok(())
    }

    /// Batched multi-lane deferred-fold GDN for `verify_lanes` (`L ∈ 1..=4`).
    /// Runs ONE AOT `qwen4_gdn_verify_batch_deferred` dispatch per GDN layer
    /// (36 dispatches/wave), staging settled pre-wave `(state_out, conv_out)`
    /// and the lightweight per-row tape on `GdnVerifyTape::Deferred` inside
    /// `lane.ticket` without mutating `lane.state` before `verify_lanes_pass`
    /// completes — ZERO speculative state DRAM writes!
    pub(super) fn gdn_verify_lanes_layer(
        &mut self,
        dtype: DType,
        projections: &GdnProjections,
        lanes: &mut [VerifyLane],
        i: usize,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let nh = c.linear_num_value_heads as i64;
        let kh = c.linear_num_key_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        let conv_w = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ssm_conv1d.weight"),
        )?;

        let metal_eligible = (kh, nh, kd, vd) == (16, 48, 128, 128)
            && (2..=8).contains(&c.linear_conv_kernel_dim)
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && c.output_gate_type == "sigmoid"
            && projections.qkv.dtype()? == DType::BFloat16
            && projections.z.dtype()? == DType::BFloat16
            && conv_w.dtype()? == DType::Float32
            && crate::engine::persistence::compiled_forward_backend_available();

        if metal_eligible {
            let (scale, dt) = self.gdn_scale_dt(i, &p, &g)?;
            let norm_w =
                self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?;
            if norm_w.dtype()? == DType::Float32 {
                let num_lanes = lanes.len();
                let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
                let width = 10240i64;
                let mut states_in = Vec::with_capacity(num_lanes);
                let mut convs_in = Vec::with_capacity(num_lanes);
                let mut row_offsets = Vec::with_capacity(num_lanes + 1);
                let mut prev_row_offsets = Vec::with_capacity(num_lanes + 1);
                let mut prev_keep: Vec<u32> = Vec::with_capacity(num_lanes);
                let mut pqkvs = Vec::new();
                let mut pks = Vec::new();
                let mut pvs = Vec::new();
                let mut pgs = Vec::new();
                let mut pbs = Vec::new();
                row_offsets.push(0i32);
                prev_row_offsets.push(0i32);
                let mut row_cursor = 0i32;
                let mut prev_cursor = 0i32;
                for lane in lanes.iter() {
                    row_cursor += lane.tokens.len() as i32;
                    row_offsets.push(row_cursor);
                    let s_in = match &lane.state.caches[i].recurrent {
                        Some(s) => s.clone(),
                        None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
                    };
                    let c_in = match &lane.state.caches[i].conv {
                        Some(h) => h.reshape(&[1, hist_len, width])?,
                        None => MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?,
                    };
                    states_in.push(s_in);
                    convs_in.push(c_in);
                    if let Some(pend) = lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                        && pend.path_mask != 0
                    {
                        let p_rows = pend.qkv.shape_at(0)? as i32;
                        prev_cursor += p_rows;
                        prev_row_offsets.push(prev_cursor);
                        prev_keep.push(pend.path_mask);
                        pqkvs.push(pend.qkv.clone());
                        pks.push(pend.k.clone());
                        pvs.push(pend.v.clone());
                        pgs.push(pend.g.clone());
                        pbs.push(pend.beta.clone());
                    } else {
                        prev_row_offsets.push(prev_cursor);
                        prev_keep.push(0u32);
                    }
                }
                let cat = |items: &[MxArray]| -> Result<MxArray> {
                    if items.len() == 1 {
                        Ok(items[0].clone())
                    } else {
                        MxArray::concatenate_many(items.iter().collect(), Some(0))
                    }
                };
                let state_batch = cat(&states_in)?;
                let conv_batch = cat(&convs_in)?;
                let (pqkv_b, pk_b, pv_b, pg_b, pb_b) = if pqkvs.is_empty() {
                    (
                        MxArray::zeros(&[1, width], Some(DType::BFloat16))?,
                        MxArray::zeros(&[1, kh, kd], Some(DType::BFloat16))?,
                        MxArray::zeros(&[1, nh, vd], Some(DType::BFloat16))?,
                        MxArray::zeros(&[1, nh], Some(DType::Float32))?,
                        MxArray::zeros(&[1, nh], Some(DType::Float32))?,
                    )
                } else {
                    (cat(&pqkvs)?, cat(&pks)?, cat(&pvs)?, cat(&pgs)?, cat(&pbs)?)
                };
                let roff_arr = MxArray::from_int32(&row_offsets, &[row_offsets.len() as i64])?;
                let proff_arr =
                    MxArray::from_int32(&prev_row_offsets, &[prev_row_offsets.len() as i64])?;
                let pkeep_arr = MxArray::from_uint32(&prev_keep, &[prev_keep.len() as i64])?;
                if let Some(res) = crate::kernels::qwen4::metal::gdn_verify_batch_deferred(
                    &projections.qkv,
                    &projections.z,
                    &projections.a,
                    &projections.b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    &state_batch,
                    &conv_batch,
                    &pqkv_b,
                    &pk_b,
                    &pv_b,
                    &pg_b,
                    &pb_b,
                    &roff_arr,
                    &proff_arr,
                    &pkeep_arr,
                    c.rms_norm_eps,
                    self.gguf(),
                )? {
                    let qkv_2d = projections.qkv.reshape(&[row_cursor as i64, width])?;
                    let mut updates = Vec::with_capacity(num_lanes);
                    for l in 0..num_lanes {
                        let lo = row_offsets[l] as i64;
                        let hi = row_offsets[l + 1] as i64;
                        let s_l = if num_lanes == 1 {
                            res.state_out.clone()
                        } else {
                            res.state_out.slice_axis(0, l as i64, l as i64 + 1)?
                        };
                        let c_l = res
                            .conv_out
                            .slice_axis(0, l as i64, l as i64 + 1)?
                            .reshape(&[hist_len, width])?;
                        let tape = if num_lanes == 1 {
                            GdnVerifyTape::Deferred {
                                settled_state: s_l,
                                settled_conv: c_l,
                                qkv: qkv_2d.clone(),
                                k: res.k_tape.clone(),
                                v: res.v_tape.clone(),
                                g: res.g_tape.clone(),
                                beta: res.beta_tape.clone(),
                            }
                        } else {
                            GdnVerifyTape::Deferred {
                                settled_state: s_l,
                                settled_conv: c_l,
                                qkv: qkv_2d.slice_axis(0, lo, hi)?,
                                k: res.k_tape.slice_axis(0, lo, hi)?,
                                v: res.v_tape.slice_axis(0, lo, hi)?,
                                g: res.g_tape.slice_axis(0, lo, hi)?,
                                beta: res.beta_tape.slice_axis(0, lo, hi)?,
                            }
                        };
                        updates.push(tape);
                    }
                    // Stage on `lane.ticket` only; leave `lane.state.caches[i]`
                    // and `lane.state.metal_pending_gdn[i]` untouched until
                    // `commit_mtp` so a mid-wave failure preserves the exact
                    // original evaluated state and replay tape for clean retry.
                    for (lane, tape) in lanes.iter_mut().zip(updates) {
                        if let Some(ticket) = lane.ticket.as_mut() {
                            ticket.gdn_tapes[i] = Some(tape);
                        }
                    }
                    return Ok(res.out);
                }
            }
        }

        // Fallback (tiny fixture dims / non-Metal): run row-by-row `gdn_mix`
        // while keeping `lane.state.caches[i]` at its pre-wave frontier.
        let mut outputs = Vec::with_capacity(lanes.len());
        let mut offset = 0usize;
        for lane in lanes.iter_mut() {
            if lane.state.metal_pending_gdn.iter().any(Option::is_some) {
                self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                    d.settle_metal_pending_gdn()
                })?;
            }
            let r_l = lane.tokens.len();
            let mut lane_outputs = Vec::with_capacity(r_l);
            let mut after = Vec::with_capacity(r_l);
            let pre_conv = lane.state.caches[i].conv.clone();
            let pre_recurrent = lane.state.caches[i].recurrent.clone();
            let loop_res: Result<()> = (|| {
                for j in 0..r_l {
                    let proj = projections.row(offset + j)?;
                    let (out, conv, rec) =
                        self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                            let mut cache = std::mem::take(&mut d.caches[i]);
                            let out = d.gdn_mix(dtype, &proj, i, &mut cache);
                            let (conv, rec) = (cache.conv.clone(), cache.recurrent.clone());
                            d.caches[i] = cache;
                            out.map(|o| (o, conv, rec))
                        })?;
                    lane_outputs.push(out);
                    after.push((conv, rec));
                }
                Ok(())
            })();
            // Leave `lane.state.caches[i]` at the pre-wave frontier on BOTH `Ok` and `Err`.
            lane.state.caches[i].conv = pre_conv.clone();
            lane.state.caches[i].recurrent = pre_recurrent.clone();
            loop_res?;
            if let Some(ticket) = lane.ticket.as_mut() {
                ticket.gdn_tapes[i] = Some(GdnVerifyTape::Fallback {
                    pre_conv,
                    pre_recurrent,
                    after,
                });
            }
            outputs.push(if lane_outputs.len() == 1 {
                lane_outputs.remove(0)
            } else {
                MxArray::concatenate_many(lane_outputs.iter().collect(), Some(1))?
            });
            offset += r_l;
        }
        if outputs.len() == 1 {
            Ok(outputs.remove(0))
        } else {
            MxArray::concatenate_many(outputs.iter().collect(), Some(1))
        }
    }

    /// Whether the AOT `qwen4_paged_qsa_attention_batch` kernel can serve
    /// paged QSA on this decoder configuration and activation dtype.
    pub(super) fn can_use_paged_qsa_batch(&self, dtype: DType) -> bool {
        let c = &self.config;
        self.paged.is_some()
            && self.position_override.is_none()
            && crate::engine::persistence::compiled_forward_backend_available()
            && dtype == DType::BFloat16
            && (c.head_dim == 256 || c.head_dim == 128)
            && c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
            && c.indexer_compress_ratio > 0
            && c.indexer_compress_ratio <= 32
    }

    /// Apply multi-lane RoPE across `x [1, H, T_tot, D]` with explicit per-row
    /// 3D positions `positions` (length `T_tot`), matching `attention_norm_rotary`.
    pub(super) fn apply_rotary_explicit(
        &self,
        x: &MxArray,
        positions: Vec<[i64; 3]>,
        any_media: bool,
    ) -> Result<MxArray> {
        let v = &self.config.rope_parameters;
        let sections = std::array::from_fn(|k| {
            if any_media {
                v["mrope_section"][k].as_u64().unwrap_or(0) as usize
            } else {
                0
            }
        });
        let interleaved = v["mrope_interleaved"].as_bool().unwrap_or(true);
        self.rotary_tables.borrow_mut().apply(
            x,
            positions,
            self.config.rope_dims(),
            self.config.rope_theta(),
            sections,
            interleaved,
            self.yarn.as_ref(),
        )
    }

    /// Single-row gated paged QSA attention through AOT
    /// `qwen4_paged_qsa_attention_gated_batch` (emitting token-major BF16
    /// `[1, 1, num_q_heads * head_dim]` directly for `o_proj`, with ungated
    /// `paged_qsa_attention_batch` + `math::attention_output` fallback).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qsa_paged_attention_single_gated(
        &self,
        q: &MxArray,
        qg_raw: &MxArray,
        layer: u32,
        pos: usize,
        selected_block_ids: Option<&MxArray>,
        scale: f32,
    ) -> Result<Option<MxArray>> {
        let adapter = match &self.paged {
            Some(a) => a,
            None => return Ok(None),
        };
        let table = adapter
            .block_table()
            .ok_or_else(|| Error::from_reason("Qwen4 paged QSA missing page table"))?;
        let page_size = adapter.block_size() as usize;
        // Reuse cached `[1, num_pages]` block-table view keyed on
        // `(metadata_identity, physical_revision, num_blocks)` so solo AR decode
        // avoids rebuilding and copying `bt` 12x per step (and 384x per page!).
        let bt =
            self.gather_block_cache
                .borrow_mut()
                .get_or_build_row(table, page_size, pos + 1)?;
        let r2l = MxArray::from_int32(&[0], &[1])?;
        let qends = MxArray::from_int32(&[(pos + 1) as i32], &[1])?;
        let (sel, dense) = match selected_block_ids {
            Some(ids) => {
                let topk = ids.size()? as i64;
                (
                    ids.reshape(&[1, topk])?.astype(DType::Int32)?,
                    MxArray::from_int32(&[0], &[1])?,
                )
            }
            None => (
                MxArray::zeros(&[1, 1], Some(DType::Int32))?,
                MxArray::from_int32(&[1], &[1])?,
            ),
        };
        let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
        let vp = adapter
            .value_pool_array(layer)
            .map_err(Error::from_reason)?;
        let (ks, vs) = adapter
            .scale_pool_arrays(layer)
            .map_err(Error::from_reason)?;
        if let Some(out) = crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch(
            q,
            &kp,
            &vp,
            &ks,
            &vs,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            scale,
            page_size,
            self.config.indexer_compress_ratio,
            qg_raw,
            crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
        )? {
            return Ok(Some(out));
        }
        let Some(attn) = crate::kernels::qwen4::metal::paged_qsa_attention_batch(
            q,
            &kp,
            &vp,
            &ks,
            &vs,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            scale,
            page_size,
            self.config.indexer_compress_ratio,
        )?
        else {
            return Ok(None);
        };
        let qg = qg_raw.reshape(&[
            1,
            1,
            self.config.num_attention_heads as i64,
            2 * self.config.head_dim as i64,
        ])?;
        math::attention_output(&attn, &qg).map(Some)
    }

    /// Batched paged QSA for `verify_lanes` (`L ∈ 1..=4`, `T_tot ∈ 1..=16`):
    /// - 1 batched `q_norm` + `k_norm` + multi-lane RoPE across all `T_tot` rows
    /// - `L` per-lane `paged::write_rows` + indexer compression & scoring
    /// - 1 AOT `qwen4_paged_qsa_attention_batch` dispatch reading directly from
    ///   the KV pool (12 dispatches/wave, 0 `gather_window` intermediate copies,
    ///   reusing wave-level `WaveQsaLayout` across all 12 QSA layers!)
    /// - 1 batched `math::attention_output` across all `T_tot` rows
    /// - Saves lightweight `QsaVerifyTape` (zero `LayerCache` clones!) and falls
    ///   back seamlessly to `qsa_verify_lanes_fallback` if the kernel declines.
    pub(super) fn qsa_verify_lanes_layer(
        &mut self,
        mixed: &MxArray,
        projections: &AttentionProjections,
        lanes: &mut [VerifyLane],
        i: usize,
        wave_layout: Option<&WaveQsaLayout>,
    ) -> Result<MxArray> {
        let dtype = mixed.dtype()?;
        if !self.can_use_paged_qsa_batch(dtype) {
            return self.qsa_verify_lanes_fallback(mixed, projections, lanes, i);
        }

        let c = self.config.clone();
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let kh = c.num_key_value_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        let num_lanes = lanes.len();

        // 1. Reuse wave-invariant page tables & positions built once per wave
        //    (or build on-the-fly when invoked directly outside `verify_lanes_pass`).
        let owned_layout;
        let layout = match wave_layout {
            Some(l) => l,
            None => {
                let adapter = self
                    .paged
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 batched QSA missing paged cache"))?;
                owned_layout = WaveQsaLayout::from_verify_lanes(
                    adapter,
                    lanes,
                    Some(&mut self.gather_block_cache.borrow_mut()),
                )?;
                &owned_layout
            }
        };

        // 2. Single-dispatch fused Q/K RMSNorm + 1D/mRoPE + head-major Q staging +
        //    slot-indexed paged KV store across ALL T_tot rows (with unfused fallback).
        let layer = self.pool_layer(i);
        let (q_all, fallback_kv_writes) = if let Some(q_staged) = self
            .metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &layout.slot_mapping,
                &layout.all_positions,
                layout.any_media,
                layout.positions_1d.as_ref(),
            )? {
            (q_staged, None)
        } else {
            let qg_all = projections
                .qg
                .reshape(&[1, total_rows as i64, nh, 2 * hd])?;
            let q_pre = qg_all
                .slice_axis(3, 0, hd)?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_pre = projections
                .k
                .reshape(&[1, total_rows as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let v_all = projections
                .v
                .reshape(&[1, total_rows as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;

            let q_normed = self.norm(
                &q_pre,
                &format!("{p}.q_norm.weight"),
                &format!("{g}.attn_q_norm.weight"),
                c.head_dim,
                true,
            )?;
            let k_normed = self.norm(
                &k_pre,
                &format!("{p}.k_norm.weight"),
                &format!("{g}.attn_k_norm.weight"),
                c.head_dim,
                true,
            )?;
            let q_all = self.apply_rotary_explicit(
                &q_normed,
                layout.all_positions.clone(),
                layout.any_media,
            )?;
            let k_all = self.apply_rotary_explicit(
                &k_normed,
                layout.all_positions.clone(),
                layout.any_media,
            )?;
            let k_write_all =
                k_all
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[total_rows as i64, kh, hd])?;
            let v_write_all =
                v_all
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[total_rows as i64, kh, hd])?;
            (q_all, Some((k_write_all, v_write_all)))
        };

        // 3. Per-lane fallback KV write (if fused prep declined), batched per-lane
        //    indexer compression, and batched sparse indexer selection (when nb > topk).
        //    Keep `pending_planes` and `pending_qsa_tapes` local until the Metal kernel
        //    succeeds so an `Ok(None)` decline falls back cleanly without side effects.
        let mut dense_mode = vec![1i32; total_rows];
        let mut per_row_selected: Vec<Option<MxArray>> = (0..total_rows).map(|_| None).collect();
        let mut any_sparse = false;
        let mut pending_planes: Vec<MxArray> = Vec::new();
        let mut pending_qsa_tapes: Vec<QsaVerifyTape> = Vec::with_capacity(num_lanes);
        let mut lane_nb_after_row: Vec<(usize, usize, Vec<usize>, bool)> =
            Vec::with_capacity(num_lanes);
        let defer_planes = self.index_planes.is_some();

        let mut offset = 0usize;
        for lane in lanes.iter_mut() {
            let r_l = lane.tokens.len();
            let base = lane.state.history.len();
            let lo = offset as i64;
            let hi = (offset + r_l) as i64;
            let ik_rows = projections
                .ik
                .slice_axis(1, lo, hi)?
                .reshape(&[r_l as i64, id])?;
            let pre_index_blocks = lane.state.caches[i].index_blocks;
            let pre_index_tail = lane.state.caches[i].index_tail.clone();

            if let Some((k_write_all, v_write_all)) = &fallback_kv_writes {
                let k_slice = if num_lanes == 1 {
                    k_write_all.clone()
                } else {
                    k_write_all.slice_axis(0, lo, hi)?
                };
                let v_slice = if num_lanes == 1 {
                    v_write_all.clone()
                } else {
                    v_write_all.slice_axis(0, lo, hi)?
                };
                let adapter = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 batched QSA lost paged cache"))?;
                adapter
                    .activate_request(lane.seq)
                    .map_err(Error::from_reason)?;
                paged::write_rows(adapter, layer, &k_slice, &v_slice, base as u32, base as u32)?;
            }

            // Batched indexer compression across all newly completed blocks of this lane.
            // Keeps `lane.state.caches[i]` at its pre-wave frontier so `prepare_commit(keep)`
            // owns final state!
            let tail_len = pre_index_tail.len();
            let total_blocks_new = (tail_len + r_l) / ratio;
            let lane_media = !lane.state.positions.is_empty() || lane.state.rope_delta != 0;
            let nb_after_row: Vec<usize> = (0..r_l)
                .map(|j| pre_index_blocks + (tail_len + j + 1) / ratio)
                .collect();
            if total_blocks_new > 0 {
                let raw = if tail_len == 0 {
                    ik_rows.clone()
                } else {
                    let mut parts: Vec<&MxArray> = pre_index_tail.iter().collect();
                    parts.push(&ik_rows);
                    MxArray::concatenate_many(parts, Some(0))?
                };
                let block_positions: Vec<[i64; 3]> = (0..total_blocks_new)
                    .map(|b| {
                        let pos_idx = base - tail_len + b * ratio;
                        if lane_media {
                            lane.state
                                .positions
                                .get(pos_idx)
                                .copied()
                                .unwrap_or([pos_idx as i64 + lane.state.rope_delta; 3])
                        } else {
                            [pos_idx as i64; 3]
                        }
                    })
                    .collect();
                let blocks_all = if let Some(fused) = self.metal_block_indexer_k_pool_explicit(
                    i,
                    &raw,
                    None,
                    total_blocks_new,
                    ratio,
                    &block_positions,
                    lane_media,
                )? {
                    fused
                } else {
                    let used = (total_blocks_new * ratio) as i64;
                    let means = raw
                        .slice_axis(0, 0, used)?
                        .reshape(&[total_blocks_new as i64, ratio as i64, id])?
                        .astype(DType::Float32)?
                        .mean(Some(&[1]), Some(false))?
                        .astype(dtype)?;
                    let normed = self.norm(
                        &means,
                        &format!("{p}.indexer.k_layernorm.weight"),
                        &format!("{g}.indexer.k_norm.weight"),
                        c.indexer_head_dim,
                        true,
                    )?;
                    self.apply_rotary_explicit(
                        &normed.reshape(&[1, 1, total_blocks_new as i64, id])?,
                        block_positions,
                        lane_media,
                    )?
                    .reshape(&[total_blocks_new as i64, id])?
                };
                let plane = {
                    let adapter = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 batched QSA lost paged cache"))?;
                    adapter
                        .activate_request(lane.seq)
                        .map_err(Error::from_reason)?;
                    adapter
                        .store_index_rows(layer, &blocks_all, pre_index_blocks as u32)
                        .map_err(Error::from_reason)?
                };
                pending_planes.push(plane.clone());
                if !defer_planes {
                    self.submit_state(&[&plane], "qwen4::decoder::block")?;
                }
            }
            lane_nb_after_row.push((offset, base, nb_after_row, lane_media));
            pending_qsa_tapes.push(QsaVerifyTape {
                pre_index_blocks,
                pre_index_tail,
                ik_rows,
                flat_fallback: None,
            });
            offset += r_l;
        }

        // Batched paged indexer scoring ONCE across ALL sparse rows of ALL lanes:
        // reads directly from `adapter.index_pool_array(layer)` in BF16 (zero
        // `index_rows().take()`, zero `.astype(F32)`, zero per-lane argpartition!).
        struct SparseRowInfo {
            lane_idx: usize,
            global_row: usize,
            nb: usize,
            pos: [i64; 3],
        }
        let mut sparse_rows: Vec<SparseRowInfo> = Vec::new();
        let mut any_sparse_media = false;
        let mut max_nb_all = 0usize;
        for (l_idx, (lane_offset, base, nb_after_row, lane_media)) in
            lane_nb_after_row.iter().enumerate()
        {
            for (j, &nb) in nb_after_row.iter().enumerate() {
                if nb > topk {
                    any_sparse = true;
                    let r = lane_offset + j;
                    dense_mode[r] = 0;
                    max_nb_all = max_nb_all.max(nb);
                    let pos_idx = base + j;
                    let pos = if *lane_media {
                        any_sparse_media = true;
                        lanes[l_idx]
                            .state
                            .positions
                            .get(pos_idx)
                            .copied()
                            .unwrap_or([pos_idx as i64 + lanes[l_idx].state.rope_delta; 3])
                    } else {
                        [pos_idx as i64; 3]
                    };
                    sparse_rows.push(SparseRowInfo {
                        lane_idx: l_idx,
                        global_row: r,
                        nb,
                        pos,
                    });
                }
            }
        }

        let mut selected_blocks_fast: Option<MxArray> = None;
        if !sparse_rows.is_empty() {
            let s_count = sparse_rows.len();
            let iq_cat = if s_count == total_rows {
                projections.iq.clone()
            } else if s_count == 1 {
                let r = sparse_rows[0].global_row as i64;
                projections.iq.slice_axis(1, r, r + 1)?
            } else {
                let iq_rows_list: Vec<MxArray> = sparse_rows
                    .iter()
                    .map(|s| {
                        projections
                            .iq
                            .slice_axis(1, s.global_row as i64, s.global_row as i64 + 1)
                    })
                    .collect::<Result<Vec<_>>>()?;
                MxArray::concatenate_many(iq_rows_list.iter().collect(), Some(1))?
            };
            let sparse_pos: Vec<[i64; 3]> = sparse_rows.iter().map(|s| s.pos).collect();
            let prebuilt_pos = (s_count == total_rows)
                .then_some(layout.positions_1d.as_ref())
                .flatten();
            let iq_rot_bf16 = if let Some(q_prep) = self.metal_block_indexer_q_prep_explicit(
                i,
                &iq_cat,
                &sparse_pos,
                any_sparse_media,
                prebuilt_pos,
                None,
            )? {
                q_prep
            } else {
                let iq_4d = iq_cat
                    .reshape(&[1, s_count as i64, ih, id])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let iq_norm = self.norm(
                    &iq_4d,
                    &format!("{p}.indexer.q_layernorm.weight"),
                    &format!("{g}.indexer.q_norm.weight"),
                    c.indexer_head_dim,
                    true,
                )?;
                self.apply_rotary_explicit(&iq_norm, sparse_pos, any_sparse_media)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[s_count as i64, ih, id])?
            };

            let mut used_fused = false;
            if dtype == DType::BFloat16
                && c.indexer_n_heads == 4
                && c.indexer_head_dim == 128
                && let Some(plane) = self
                    .paged
                    .as_ref()
                    .and_then(|a| a.index_pool_array(layer).ok())
            {
                let r2l_vals: Vec<i32> = sparse_rows.iter().map(|s| s.lane_idx as i32).collect();
                let nb_vals: Vec<i32> = sparse_rows.iter().map(|s| s.nb as i32).collect();
                let r2l_arr = MxArray::from_int32(&r2l_vals, &[s_count as i64])?;
                let nb_arr = MxArray::from_int32(&nb_vals, &[s_count as i64])?;
                if let Some(sel_all) = crate::kernels::qwen4::metal::paged_indexer_select(
                    &iq_rot_bf16,
                    &plane,
                    &layout.block_tables,
                    &r2l_arr,
                    &nb_arr,
                    topk,
                    max_nb_all,
                )? {
                    used_fused = true;
                    if s_count == total_rows {
                        selected_blocks_fast = Some(sel_all);
                    } else {
                        for (idx, s) in sparse_rows.iter().enumerate() {
                            per_row_selected[s.global_row] =
                                Some(sel_all.slice_axis(0, idx as i64, idx as i64 + 1)?);
                        }
                    }
                }
            }

            if !used_fused {
                // Fallback for non-Flash-Next indexer geometry (e.g. tiny fixture).
                let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                for (l_idx, lane) in lanes.iter().enumerate() {
                    let lane_sparse: Vec<(usize, &SparseRowInfo)> = sparse_rows
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.lane_idx == l_idx)
                        .collect();
                    if lane_sparse.is_empty() {
                        continue;
                    }
                    let max_nb = lane_sparse.iter().map(|(_, s)| s.nb).max().unwrap_or(0);
                    {
                        let adapter = self.paged.as_mut().ok_or_else(|| {
                            Error::from_reason("Qwen4 batched QSA lost paged cache")
                        })?;
                        adapter
                            .activate_request(lane.seq)
                            .map_err(Error::from_reason)?;
                    }
                    let index_keys = self
                        .paged
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Qwen4 batched QSA lost paged cache"))?
                        .index_rows(layer, max_nb as u32)
                        .map_err(Error::from_reason)?;
                    let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                    for (idx, s) in lane_sparse {
                        let nb_j = s.nb as i64;
                        let iq_j = iq_rot_f32.slice_axis(0, idx as i64, idx as i64 + 1)?;
                        let scores = iq_j
                            .matmul(&blocks_t)?
                            .clip(Some(0.0), None)?
                            .sum(Some(&[1]), Some(false))?
                            .div_scalar((c.indexer_head_dim as f64).sqrt())?
                            .slice_axis(1, 0, nb_j)?;
                        let topk_j = scores
                            .argpartition(-(topk as i32), Some(-1))?
                            .slice_axis(1, nb_j - topk as i64, nb_j)?
                            .astype(DType::Int32)?
                            .sort(Some(1))?;
                        per_row_selected[s.global_row] = Some(topk_j);
                    }
                }
            }
        }

        // 4. Build per-layer `[T_tot, topk]` selection & run ONE AOT
        //    `qwen4_paged_qsa_attention_batch` dispatch using the wave's cached
        //    `block_tables` / `row_to_lane` / `query_ends`!
        let dense_arr = MxArray::from_int32(&dense_mode, &[total_rows as i64])?;
        let selected_blocks = if let Some(fast) = selected_blocks_fast {
            fast
        } else if any_sparse {
            let pad = MxArray::full(&[1, topk as i64], napi::Either::A(-1.0), Some(DType::Int32))?;
            let rows: Vec<MxArray> = per_row_selected
                .into_iter()
                .map(|opt| opt.unwrap_or_else(|| pad.clone()))
                .collect();
            if rows.len() == 1 {
                rows[0].clone()
            } else {
                MxArray::concatenate_many(rows.iter().collect(), Some(0))?
            }
        } else {
            MxArray::zeros(&[total_rows as i64, 1], Some(DType::Int32))?
        };

        let adapter = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 batched QSA lost paged cache"))?;
        let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
        let vp = adapter
            .value_pool_array(layer)
            .map_err(Error::from_reason)?;
        let (ks, vs) = adapter
            .scale_pool_arrays(layer)
            .map_err(Error::from_reason)?;
        let scale = (c.head_dim as f32).powf(-0.5);
        let out = if let Some(gated) =
            crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                &layout.block_tables,
                &layout.row_to_lane,
                &layout.query_ends,
                &selected_blocks,
                &dense_arr,
                scale,
                layout.page_size,
                ratio,
                &projections.qg,
                crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
            )? {
            gated
        } else if let Some(attn_all) = crate::kernels::qwen4::metal::paged_qsa_attention_batch(
            &q_all,
            &kp,
            &vp,
            &ks,
            &vs,
            &layout.block_tables,
            &layout.row_to_lane,
            &layout.query_ends,
            &selected_blocks,
            &dense_arr,
            scale,
            layout.page_size,
            ratio,
        )? {
            let qg_all = projections
                .qg
                .reshape(&[1, total_rows as i64, nh, 2 * hd])?;
            math::attention_output(&attn_all, &qg_all)?
        } else {
            // Kernel declined (`Ok(None)`): neither `self.index_planes` nor
            // `lane.ticket.qsa_tapes[i]` nor `lane.state.caches[i]` was
            // mutated, and pool KV/index writes are idempotent overwrites.
            // Seamlessly fall back to per-lane `verify_qsa_rows`!
            return self.qsa_verify_lanes_fallback(mixed, projections, lanes, i);
        };

        // 5. Commit `pending_planes` and `pending_qsa_tapes`!
        if let Some(planes) = &mut self.index_planes {
            planes.extend(pending_planes);
        }
        for (lane, tape) in lanes.iter_mut().zip(pending_qsa_tapes) {
            if let Some(ticket) = lane.ticket.as_mut() {
                ticket.qsa_tapes[i] = Some(tape);
            }
        }
        Ok(out)
    }

    /// Fallback for `qsa_verify_lanes_layer` when non-paged, tiny fixture
    /// `head_dim` (< 128), non-Metal, or when `paged_qsa_attention_batch`
    /// declines: preserves zero-clone `VerifyLaneTicket` semantics while
    /// keeping full compatibility with every fixture test.
    fn qsa_verify_lanes_fallback(
        &mut self,
        mixed: &MxArray,
        projections: &AttentionProjections,
        lanes: &mut [VerifyLane],
        i: usize,
    ) -> Result<MxArray> {
        let id = self.config.indexer_head_dim as i64;
        let is_paged = self.paged.is_some();
        let mut outputs = Vec::with_capacity(lanes.len());
        let mut offset = 0usize;
        for lane in lanes.iter_mut() {
            let r_l = lane.tokens.len();
            let lo = offset as i64;
            let hi = (offset + r_l) as i64;
            let lane_mixed = mixed.slice_axis(1, lo, hi)?;
            let lane_projs = AttentionProjections {
                qg: projections.qg.slice_axis(1, lo, hi)?,
                k: projections.k.slice_axis(1, lo, hi)?,
                v: projections.v.slice_axis(1, lo, hi)?,
                iq: projections.iq.slice_axis(1, lo, hi)?,
                ik: projections.ik.slice_axis(1, lo, hi)?,
            };
            let ik_rows = lane_projs.ik.reshape(&[r_l as i64, id])?;
            let pre_history_len = lane.state.history.len();
            let pre_index_blocks = lane.state.caches[i].index_blocks;
            let pre_index_tail = lane.state.caches[i].index_tail.clone();
            let pre_flat_kv_rows = lane.state.caches[i].flat_kv_rows;
            let pre_flat_index_blocks = lane.state.caches[i].flat_index_blocks;
            let pre_keys = if is_paged {
                None
            } else {
                lane.state.caches[i].keys.clone()
            };
            let pre_values = if is_paged {
                None
            } else {
                lane.state.caches[i].values.clone()
            };
            let pre_index_keys = if is_paged {
                None
            } else {
                lane.state.caches[i].index_keys.clone()
            };

            let lane_tokens = lane.tokens.clone();
            let result = self.as_seq_state(lane.seq, &mut lane.state, is_paged, |d| {
                d.paged_chunk_start = d.history.len();
                let mut cache = std::mem::take(&mut d.caches[i]);
                let mut saved = vec![LayerCache::default(); r_l];
                let out = d.verify_qsa_rows(
                    &lane_mixed,
                    &lane_tokens,
                    i,
                    &mut cache,
                    &lane_projs,
                    &mut saved,
                    false,
                );
                d.caches[i] = cache;
                out.map(|o| (o, saved))
            });

            // Keep `lane.state` at pre-wave frontier on BOTH `Ok` and `Err`.
            lane.state.history.truncate(pre_history_len);
            lane.state.caches[i].index_blocks = pre_index_blocks;
            lane.state.caches[i].index_tail = pre_index_tail.clone();
            if !is_paged {
                lane.state.caches[i].keys = pre_keys;
                lane.state.caches[i].values = pre_values;
                lane.state.caches[i].flat_kv_rows = pre_flat_kv_rows;
                lane.state.caches[i].index_keys = pre_index_keys;
                lane.state.caches[i].flat_index_blocks = pre_flat_index_blocks;
            }
            let (out, saved) = result?;
            if let Some(ticket) = lane.ticket.as_mut() {
                ticket.qsa_tapes[i] = Some(QsaVerifyTape {
                    pre_index_blocks,
                    pre_index_tail,
                    ik_rows,
                    flat_fallback: (!is_paged).then_some(saved),
                });
            }
            outputs.push(out);
            offset += r_l;
        }
        if outputs.len() == 1 {
            Ok(outputs.remove(0))
        } else {
            MxArray::concatenate_many(outputs.iter().collect(), Some(1))
        }
    }

    /// Batched paged QSA for multi-lane AR `lanes_step` (`L ∈ 2..=4, r_l == 1`):
    /// uses the exact same AOT `qwen4_paged_qsa_attention_batch` dispatch as
    /// `verify_lanes` and solo `step` (12 dispatches/step, bit-for-bit identical,
    /// reusing wave-level `WaveQsaLayout` across all 12 QSA layers!).
    pub(super) fn qsa_lanes_step_layer(
        &mut self,
        mixed: &MxArray,
        projections: &AttentionProjections,
        lanes: &mut [Lane],
        i: usize,
        wave_layout: Option<&WaveQsaLayout>,
    ) -> Result<Option<MxArray>> {
        let dtype = mixed.dtype()?;
        if !self.can_use_paged_qsa_batch(dtype) {
            return Ok(None);
        }
        let c = self.config.clone();
        let p = format!("layers.{i}.self_attn");
        let g = format!("blk.{i}");
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let kh = c.num_key_value_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let num_lanes = lanes.len();

        let owned_layout;
        let layout = match wave_layout {
            Some(l) => l,
            None => {
                let adapter = self.paged.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 lanes_step QSA missing paged cache")
                })?;
                owned_layout = WaveQsaLayout::from_step_lanes(adapter, lanes)?;
                &owned_layout
            }
        };

        let layer = self.pool_layer(i);
        let (q_all, fallback_kv_writes) = if let Some(q_staged) = self
            .metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &layout.slot_mapping,
                &layout.all_positions,
                layout.any_media,
                layout.positions_1d.as_ref(),
            )? {
            (q_staged, None)
        } else {
            let qg_all = projections.qg.reshape(&[1, num_lanes as i64, nh, 2 * hd])?;
            let q_pre = qg_all
                .slice_axis(3, 0, hd)?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_pre = projections
                .k
                .reshape(&[1, num_lanes as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let v_all = projections
                .v
                .reshape(&[1, num_lanes as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;

            let q_normed = self.norm(
                &q_pre,
                &format!("{p}.q_norm.weight"),
                &format!("{g}.attn_q_norm.weight"),
                c.head_dim,
                true,
            )?;
            let k_normed = self.norm(
                &k_pre,
                &format!("{p}.k_norm.weight"),
                &format!("{g}.attn_k_norm.weight"),
                c.head_dim,
                true,
            )?;
            let q_all = self.apply_rotary_explicit(
                &q_normed,
                layout.all_positions.clone(),
                layout.any_media,
            )?;
            let k_all = self.apply_rotary_explicit(
                &k_normed,
                layout.all_positions.clone(),
                layout.any_media,
            )?;

            let k_write_all =
                k_all
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[num_lanes as i64, kh, hd])?;
            let v_write_all =
                v_all
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[num_lanes as i64, kh, hd])?;
            (q_all, Some((k_write_all, v_write_all)))
        };

        let mut dense_mode = vec![1i32; num_lanes];
        let mut per_row_selected: Vec<Option<MxArray>> = (0..num_lanes).map(|_| None).collect();
        let mut any_sparse = false;
        let mut next_index_states: Vec<(usize, Vec<MxArray>)> = Vec::with_capacity(num_lanes);
        let mut pending_planes: Vec<MxArray> = Vec::new();
        let defer_planes = self.index_planes.is_some();

        for (l_idx, lane) in lanes.iter_mut().enumerate() {
            let pos = lane.state.history.len();
            let lo = l_idx as i64;
            let hi = lo + 1;
            let ik = projections.ik.slice_axis(1, lo, hi)?.reshape(&[1, id])?;

            if let Some((k_write_all, v_write_all)) = &fallback_kv_writes {
                let k_slice = k_write_all.slice_axis(0, lo, hi)?;
                let v_slice = v_write_all.slice_axis(0, lo, hi)?;
                let adapter = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost paged cache"))?;
                adapter
                    .activate_request(lane.seq)
                    .map_err(Error::from_reason)?;
                paged::write_rows(adapter, layer, &k_slice, &v_slice, pos as u32, pos as u32)?;
            }

            let mut cur_blocks = lane.state.caches[i].index_blocks;
            let mut cur_tail = lane.state.caches[i].index_tail.clone();
            cur_tail.push(ik);
            if cur_tail.len() == ratio {
                let tail_cat = MxArray::concatenate_many(cur_tail.iter().collect(), Some(0))?;
                let block_pos = pos + 1 - ratio;
                let lane_media = !lane.state.positions.is_empty() || lane.state.rope_delta != 0;
                let p3 = if lane_media {
                    lane.state
                        .positions
                        .get(block_pos)
                        .copied()
                        .unwrap_or([block_pos as i64 + lane.state.rope_delta; 3])
                } else {
                    [block_pos as i64; 3]
                };
                let block = if let Some(fused) = self.metal_block_indexer_k_pool_explicit(
                    i,
                    &tail_cat,
                    None,
                    1,
                    ratio,
                    &[p3],
                    lane_media,
                )? {
                    fused
                } else {
                    let raw = tail_cat
                        .astype(DType::Float32)?
                        .mean(Some(&[0]), Some(true))?
                        .astype(dtype)?;
                    let raw = self.norm(
                        &raw,
                        &format!("{p}.indexer.k_layernorm.weight"),
                        &format!("{g}.indexer.k_norm.weight"),
                        c.indexer_head_dim,
                        true,
                    )?;
                    self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                        d.rope(&raw, block_pos)
                    })?
                };
                let plane = {
                    let adapter = self.paged.as_mut().ok_or_else(|| {
                        Error::from_reason("Qwen4 lanes_step QSA lost paged cache")
                    })?;
                    adapter
                        .activate_request(lane.seq)
                        .map_err(Error::from_reason)?;
                    adapter
                        .store_index_rows(layer, &block, cur_blocks as u32)
                        .map_err(Error::from_reason)?
                };
                cur_blocks += 1;
                pending_planes.push(plane.clone());
                if !defer_planes {
                    self.submit_state(&[&plane], "qwen4::decoder::block")?;
                }
                cur_tail.clear();
            }
            next_index_states.push((cur_blocks, cur_tail));
        }

        // Batched paged indexer scoring ONCE across all sparse lanes.
        let mut sparse_lanes: Vec<(usize, usize, [i64; 3])> = Vec::new();
        let mut any_sparse_media = false;
        let mut max_nb_all = 0usize;
        for (l_idx, (nb, _)) in next_index_states.iter().enumerate() {
            if *nb > topk {
                any_sparse = true;
                dense_mode[l_idx] = 0;
                max_nb_all = max_nb_all.max(*nb);
                let pos = lanes[l_idx].state.history.len();
                let lane_media =
                    !lanes[l_idx].state.positions.is_empty() || lanes[l_idx].state.rope_delta != 0;
                let p3 = if lane_media {
                    any_sparse_media = true;
                    lanes[l_idx]
                        .state
                        .positions
                        .get(pos)
                        .copied()
                        .unwrap_or([pos as i64 + lanes[l_idx].state.rope_delta; 3])
                } else {
                    [pos as i64; 3]
                };
                sparse_lanes.push((l_idx, *nb, p3));
            }
        }

        let mut selected_blocks_fast: Option<MxArray> = None;
        if !sparse_lanes.is_empty() {
            let s_count = sparse_lanes.len();
            let iq_cat = if s_count == num_lanes {
                projections.iq.clone()
            } else if s_count == 1 {
                let l_idx = sparse_lanes[0].0 as i64;
                projections.iq.slice_axis(1, l_idx, l_idx + 1)?
            } else {
                let iq_rows: Vec<MxArray> = sparse_lanes
                    .iter()
                    .map(|&(l_idx, _, _)| {
                        projections.iq.slice_axis(1, l_idx as i64, l_idx as i64 + 1)
                    })
                    .collect::<Result<Vec<_>>>()?;
                MxArray::concatenate_many(iq_rows.iter().collect(), Some(1))?
            };
            let sparse_pos: Vec<[i64; 3]> = sparse_lanes.iter().map(|&(_, _, p3)| p3).collect();
            let prebuilt_pos = (s_count == num_lanes)
                .then_some(layout.positions_1d.as_ref())
                .flatten();
            let iq_rot_bf16 = if let Some(q_prep) = self.metal_block_indexer_q_prep_explicit(
                i,
                &iq_cat,
                &sparse_pos,
                any_sparse_media,
                prebuilt_pos,
                None,
            )? {
                q_prep
            } else {
                let iq_4d = iq_cat
                    .reshape(&[1, s_count as i64, ih, id])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let iq_norm = self.norm(
                    &iq_4d,
                    &format!("{p}.indexer.q_layernorm.weight"),
                    &format!("{g}.indexer.q_norm.weight"),
                    c.indexer_head_dim,
                    true,
                )?;
                self.apply_rotary_explicit(&iq_norm, sparse_pos, any_sparse_media)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[s_count as i64, ih, id])?
            };

            let mut used_fused = false;
            if dtype == DType::BFloat16
                && c.indexer_n_heads == 4
                && c.indexer_head_dim == 128
                && let Some(plane) = self
                    .paged
                    .as_ref()
                    .and_then(|a| a.index_pool_array(layer).ok())
            {
                let r2l_vals: Vec<i32> = sparse_lanes.iter().map(|&(l, _, _)| l as i32).collect();
                let nb_vals: Vec<i32> = sparse_lanes.iter().map(|&(_, nb, _)| nb as i32).collect();
                let r2l_arr = MxArray::from_int32(&r2l_vals, &[s_count as i64])?;
                let nb_arr = MxArray::from_int32(&nb_vals, &[s_count as i64])?;
                if let Some(sel_all) = crate::kernels::qwen4::metal::paged_indexer_select(
                    &iq_rot_bf16,
                    &plane,
                    &layout.block_tables,
                    &r2l_arr,
                    &nb_arr,
                    topk,
                    max_nb_all,
                )? {
                    used_fused = true;
                    if s_count == num_lanes {
                        selected_blocks_fast = Some(sel_all);
                    } else {
                        for (idx, &(l_idx, _, _)) in sparse_lanes.iter().enumerate() {
                            per_row_selected[l_idx] =
                                Some(sel_all.slice_axis(0, idx as i64, idx as i64 + 1)?);
                        }
                    }
                }
            }

            if !used_fused {
                let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                for (idx, &(l_idx, nb, _)) in sparse_lanes.iter().enumerate() {
                    {
                        let adapter = self.paged.as_mut().ok_or_else(|| {
                            Error::from_reason("Qwen4 lanes_step QSA lost paged cache")
                        })?;
                        adapter
                            .activate_request(lanes[l_idx].seq)
                            .map_err(Error::from_reason)?;
                    }
                    let index_keys = self
                        .paged
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost paged cache"))?
                        .index_rows(layer, nb as u32)
                        .map_err(Error::from_reason)?;
                    let iq_row = iq_rot_f32
                        .slice_axis(0, idx as i64, idx as i64 + 1)?
                        .reshape(&[ih, id])?;
                    let blocks_t = index_keys.astype(DType::Float32)?.transpose(None)?;
                    let scores = iq_row
                        .matmul(&blocks_t)?
                        .clip(Some(0.0), None)?
                        .sum(Some(&[0]), Some(false))?
                        .div_scalar((c.indexer_head_dim as f64).sqrt())?
                        .reshape(&[1, nb as i64])?;
                    let topk_ids = scores
                        .argpartition(-(topk as i32), Some(-1))?
                        .slice_axis(1, nb as i64 - topk as i64, nb as i64)?
                        .astype(DType::Int32)?
                        .sort(Some(1))?;
                    per_row_selected[l_idx] = Some(topk_ids);
                }
            }
        }

        let dense_arr = MxArray::from_int32(&dense_mode, &[num_lanes as i64])?;
        let selected_blocks = if let Some(fast) = selected_blocks_fast {
            fast
        } else if any_sparse {
            let pad = MxArray::full(&[1, topk as i64], napi::Either::A(-1.0), Some(DType::Int32))?;
            let rows: Vec<MxArray> = per_row_selected
                .into_iter()
                .map(|opt| opt.unwrap_or_else(|| pad.clone()))
                .collect();
            MxArray::concatenate_many(rows.iter().collect(), Some(0))?
        } else {
            MxArray::zeros(&[num_lanes as i64, 1], Some(DType::Int32))?
        };

        let adapter = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost paged cache"))?;
        let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
        let vp = adapter
            .value_pool_array(layer)
            .map_err(Error::from_reason)?;
        let (ks, vs) = adapter
            .scale_pool_arrays(layer)
            .map_err(Error::from_reason)?;
        let scale = (c.head_dim as f32).powf(-0.5);
        let out = if let Some(gated) =
            crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                &layout.block_tables,
                &layout.row_to_lane,
                &layout.query_ends,
                &selected_blocks,
                &dense_arr,
                scale,
                layout.page_size,
                ratio,
                &projections.qg,
                crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
            )? {
            gated
        } else if let Some(attn_all) = crate::kernels::qwen4::metal::paged_qsa_attention_batch(
            &q_all,
            &kp,
            &vp,
            &ks,
            &vs,
            &layout.block_tables,
            &layout.row_to_lane,
            &layout.query_ends,
            &selected_blocks,
            &dense_arr,
            scale,
            layout.page_size,
            ratio,
        )? {
            let qg_all = projections.qg.reshape(&[1, num_lanes as i64, nh, 2 * hd])?;
            math::attention_output(&attn_all, &qg_all)?
        } else {
            return Ok(None);
        };
        if let Some(planes) = &mut self.index_planes {
            planes.extend(pending_planes);
        }
        for (lane, (next_blocks, next_tail)) in lanes.iter_mut().zip(next_index_states) {
            lane.state.caches[i].index_blocks = next_blocks;
            lane.state.caches[i].index_tail = next_tail;
        }
        Ok(Some(out))
    }
}
