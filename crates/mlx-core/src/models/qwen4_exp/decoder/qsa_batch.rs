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

/// Shared wave-level GDN speculative tape `[T_prev_tot, ...]` held by all
/// lanes produced in the same verify wave (0 extra GPU bytes: each lane's
/// `qkv/k/v/g/beta` are zero-copy views into these tensors). When the next
/// wave's active lanes all come from the same prior wave (`Arc::ptr_eq`),
/// `gdn_verify_batch_deferred_lanes` reads `shared.qkv/k/v/g/beta` directly
/// at each lane's `prev_row_offset` with zero cross-lane `Concatenate`s.
#[derive(Clone)]
pub struct SharedGdnBatchTape {
    pub(in super::super) qkv: MxArray,
    pub(in super::super) k: MxArray,
    pub(in super::super) v: MxArray,
    pub(in super::super) g: MxArray,
    pub(in super::super) beta: MxArray,
}

/// Pending Metal deferred GDN recurrent + conv update from the last committed
/// speculative verify wave. Folded in-register by the next wave's
/// `qwen4_gdn_verify_batch_deferred`, or lazily settled via
/// `qwen4_gdn_replay_settle` before any path reads `caches[i]` outside verify.
#[derive(Clone)]
pub struct MetalPendingGdn {
    pub qkv: MxArray,
    pub k: MxArray,
    pub v: MxArray,
    pub g: MxArray,
    pub beta: MxArray,
    /// Bitmask of accepted rows from the prior speculative wave/tree:
    /// bit `r` set means row `r` (`0..32`) was committed along the accepted
    /// path. Contiguous 1D commits use `(1u32 << keep) - 1`; tree commits set
    /// the bits of `accepted_nodes` in strictly ascending order.
    pub path_mask: u32,
    /// Optional shared prior-wave tape and this lane's starting row offset
    /// inside it, enabling zero-concat multi-lane folding on Metal.
    pub shared_batch: Option<(std::sync::Arc<SharedGdnBatchTape>, i32)>,
}

impl MetalPendingGdn {
    pub fn mask_from_keep(keep: usize) -> u32 {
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

    /// If `path_mask` represents a contiguous 1D prefix `0..keep`, return
    /// `Some(keep)` (required by CUDA's `Int32` keep-count ABI). Non-contiguous
    /// tree bitmasks return `None`.
    pub(super) fn contiguous_keep(&self) -> Option<usize> {
        let keep = self.path_mask.count_ones() as usize;
        (Self::mask_from_keep(keep) == self.path_mask).then_some(keep)
    }

    /// Number of rows needed from this lane's pending tape when materializing
    /// per-lane slices (non-coalesced fallback / settle / snapshot paths).
    pub(super) fn lane_row_count(&self) -> Result<i32> {
        if self.shared_batch.is_some() {
            if self.path_mask == 0 {
                Ok(0)
            } else {
                Ok((32 - self.path_mask.leading_zeros()) as i32)
            }
        } else {
            Ok(self.qkv.shape_at(0)? as i32)
        }
    }

    /// Returns this lane's `(qkv, k, v, g, beta)` rows starting at row 0,
    /// slicing `shared_batch` lazily only when a fallback / settle / snapshot
    /// path cannot read the coalesced wave tape directly.
    pub(super) fn lane_slices(&self) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
        if let Some((sb, row_off)) = &self.shared_batch
            && self.path_mask != 0
        {
            let needed = (32 - self.path_mask.leading_zeros()) as i64;
            let lo = i64::from(*row_off);
            let hi = lo + needed;
            let sb_rows = sb.qkv.shape_at(0)?;
            if lo == 0 && hi == sb_rows {
                return Ok((
                    sb.qkv.clone(),
                    sb.k.clone(),
                    sb.v.clone(),
                    sb.g.clone(),
                    sb.beta.clone(),
                ));
            }
            if lo >= 0 && hi <= sb_rows {
                return Ok((
                    sb.qkv.slice_axis(0, lo, hi)?,
                    sb.k.slice_axis(0, lo, hi)?,
                    sb.v.slice_axis(0, lo, hi)?,
                    sb.g.slice_axis(0, lo, hi)?,
                    sb.beta.slice_axis(0, lo, hi)?,
                ));
            }
        }
        Ok((
            self.qkv.clone(),
            self.k.clone(),
            self.v.clone(),
            self.g.clone(),
            self.beta.clone(),
        ))
    }

    pub(super) fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        [&self.qkv, &self.k, &self.v, &self.g, &self.beta].into_iter()
    }
}

/// Per-layer GDN speculative tape captured for one lane during `verify_lanes`.
pub enum GdnVerifyTape {
    /// Deferred Metal/CUDA path: stages the settled pre-wave `(settled_state,
    /// settled_conv)` (without mutating `lane.state` before `verify_lanes_pass`
    /// completes) plus the lightweight per-row speculative tape `(qkv, k, v, g,
    /// beta)`. Zero speculative states!
    ///
    /// When `settled_conv_origin` is `Some((shared_conv_out_batch, lane_slot))`,
    /// `settled_conv` holds a direct handle clone of `shared_conv_out_batch` so
    /// `verify_lanes_pass` creates zero per-lane `slice_axis` + `reshape` ops
    /// and evaluates `conv_out` once per layer across all lanes; `prepare_commit`
    /// resolves the `[hist_len, width]` per-lane view lazily from the evaluated
    /// `shared_conv_out_batch`.
    Deferred {
        settled_state: MxArray,
        settled_conv: MxArray,
        /// Optional `(shared_conv_out_batch, lane_slot)` backing `settled_conv`
        /// so the next wave can coalesce `conv_in` via `conv_in_lane_idx` with
        /// zero `Concatenate`.
        settled_conv_origin: Option<(std::sync::Arc<MxArray>, u32)>,
        qkv: MxArray,
        k: MxArray,
        v: MxArray,
        g: MxArray,
        beta: MxArray,
        /// Optional shared wave tape and this lane's starting row offset inside
        /// it for zero-concat multi-lane folding on the next wave.
        shared_batch: Option<(std::sync::Arc<SharedGdnBatchTape>, i32)>,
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
                ..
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
pub struct PleVerifyTape {
    pub pre_conv: Option<MxArray>,
    /// `[r_l, 4H]` post-`norm_conv` rows before dilated causal convolution.
    pub conv_in: MxArray,
}

/// Per-layer QSA speculative tape captured for one lane during `verify_lanes`.
pub struct QsaVerifyTape {
    pub(in super::super) pre_index_blocks: usize,
    pub(in super::super) pre_index_tail: Vec<MxArray>,
    /// `[r_l, indexer_head_dim]` indexer key rows for this wave.
    pub(in super::super) ik_rows: MxArray,
    /// Only populated by the non-paged flat-cache fallback.
    pub(in super::super) flat_fallback: Option<Vec<LayerCache>>,
}

/// Zero-clone speculative verification ticket for one lane.
/// Replaces `VerifyLane::after: Vec<DecoderState>` and `Pending::after`.
pub struct VerifyLaneTicket {
    pub(in super::super) base_history_len: usize,
    pub(in super::super) tokens: Vec<u32>,
    /// Shared `[1, total_rows, 4H]` post-layer hidden tensor + `(row_offset, row_count)`
    /// span for this lane, mirroring `MetalTreeVerifyTicket::hidden_x` so
    /// `prepare_commit` lazily slices only row `row_offset + keep - 1`.
    pub(in super::super) hidden_x: Option<(MxArray, i64, usize)>,
    /// Eagerly materialized per-row `[1, 1, 4H]` slices, populated only when
    /// `include_hidden_rows == true` (inline MTP without taps) or in unit tests.
    pub hidden_rows: Vec<MxArray>,
    pub taps: Option<TappedRows>,
    pub(in super::super) gdn_tapes: Vec<Option<GdnVerifyTape>>,
    pub ple_tapes: Vec<Option<PleVerifyTape>>,
    pub(in super::super) qsa_tapes: Vec<Option<QsaVerifyTape>>,
}

impl VerifyLaneTicket {
    pub fn new(base_history_len: usize, tokens: Vec<u32>, layers: usize) -> Self {
        Self {
            base_history_len,
            tokens,
            hidden_x: None,
            hidden_rows: Vec::new(),
            taps: None,
            gdn_tapes: (0..layers).map(|_| None).collect(),
            ple_tapes: (0..layers).map(|_| None).collect(),
            qsa_tapes: (0..layers).map(|_| None).collect(),
        }
    }

    /// Attach the shared wave `[1, total_rows, 4H]` hidden tensor and this lane's
    /// `[row_offset, row_offset + row_count)` slice range for lazy slicing on commit.
    pub(in super::super) fn set_hidden_x(
        &mut self,
        hidden_x: MxArray,
        row_offset: i64,
        row_count: usize,
    ) {
        self.hidden_x = Some((hidden_x, row_offset, row_count));
    }

    /// Test hook: attach the shared `[1, total_rows, 4H]` hidden tensor + per-lane
    /// `(row_offset, row_count)` span without eagerly materializing `hidden_rows`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_hidden_x_for_test(&mut self, hidden_x: MxArray, row_offset: i64, row_count: usize) {
        self.set_hidden_x(hidden_x, row_offset, row_count);
    }

    fn hidden_row_count(&self) -> usize {
        self.hidden_rows
            .len()
            .max(self.hidden_x.as_ref().map_or(0, |(_, _, count)| *count))
    }

    /// Return the `[1, 1, 4H]` hidden row at `idx`, reusing `hidden_rows[idx]`
    /// if already materialized or lazily slicing `hidden_x` at `row_offset + idx`.
    pub(in super::super) fn hidden_row(&self, idx: usize) -> Result<MxArray> {
        if let Some(row) = self.hidden_rows.get(idx) {
            return Ok(row.clone());
        }
        if let Some((hidden_x, row_offset, row_count)) = &self.hidden_x
            && idx < *row_count
        {
            let pos = *row_offset + idx as i64;
            if pos == 0 && hidden_x.shape_at(1)? == 1 {
                return Ok(hidden_x.clone());
            }
            return hidden_x.slice_axis(1, pos, pos + 1);
        }
        Err(Error::from_reason(
            "Qwen4 VerifyLaneTicket missing hidden rows for commit",
        ))
    }

    /// Return the contiguous `[1, keep, 4H]` hidden window for `0..keep` from
    /// `hidden_x` (used if `observe_mtp_window` runs on a ticket without eager
    /// `hidden_rows`).
    pub(in super::super) fn hidden_window(&self, keep: usize) -> Result<MxArray> {
        if let Some((hidden_x, row_offset, row_count)) = &self.hidden_x
            && keep <= *row_count
        {
            if *row_offset == 0 && keep as i64 == hidden_x.shape_at(1)? {
                return Ok(hidden_x.clone());
            }
            return hidden_x.slice_axis(1, *row_offset, *row_offset + keep as i64);
        }
        Err(Error::from_reason(
            "Qwen4 VerifyLaneTicket missing hidden window for commit",
        ))
    }

    /// Test hook: install a `GdnVerifyTape` on `layer` to exercise ticket
    /// deduplication and deferred `settled_conv_origin` resolution.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_gdn_tape_for_test(&mut self, layer: usize, tape: GdnVerifyTape) {
        self.gdn_tapes[layer] = Some(tape);
    }

    /// Test hook: collect deduplicated unevaluated arrays across a slice of
    /// verify-lane tickets using the exact production `push_eval_arrays` path.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn collect_eval_arrays_dedup_for_test(
        tickets: &[Self],
        include_hidden_rows: bool,
    ) -> Vec<&MxArray> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for ticket in tickets {
            ticket.push_eval_arrays(&mut out, &mut seen, include_hidden_rows);
        }
        out
    }

    /// Append this ticket's unevaluated arrays into `out`, deduplicating by raw
    /// MLX handle pointer (`seen`) so shared multi-lane GDN batch tapes
    /// (`conv_out`, `qkv`, `k`, `v`, `g`, `beta`) and already-queued pre-wave
    /// cache handles are submitted at most once per wave.
    pub(super) fn push_eval_arrays<'a>(
        &'a self,
        out: &mut Vec<&'a MxArray>,
        seen: &mut std::collections::HashSet<usize>,
        include_hidden_rows: bool,
    ) {
        let mut push = |arr: &'a MxArray| {
            let ptr = arr.as_raw_ptr() as usize;
            if seen.insert(ptr) && !unsafe { mlx_sys::mlx_array_is_available(arr.as_raw_ptr()) } {
                out.push(arr);
            }
        };
        if let Some((hidden_x, _, _)) = &self.hidden_x {
            push(hidden_x);
        }
        if include_hidden_rows {
            for h in &self.hidden_rows {
                push(h);
            }
        }
        if let Some(taps) = &self.taps {
            for h in &taps.hidden {
                push(h);
            }
        }
        for tape in self.gdn_tapes.iter().flatten() {
            match tape {
                GdnVerifyTape::Deferred {
                    settled_state,
                    settled_conv,
                    qkv,
                    k,
                    v,
                    g,
                    beta,
                    ..
                } => {
                    push(settled_state);
                    push(settled_conv);
                    push(qkv);
                    push(k);
                    push(v);
                    push(g);
                    push(beta);
                }
                GdnVerifyTape::Fallback {
                    pre_conv,
                    pre_recurrent,
                    after,
                } => {
                    if let Some(a) = pre_conv {
                        push(a);
                    }
                    if let Some(a) = pre_recurrent {
                        push(a);
                    }
                    for (c, r) in after {
                        if let Some(a) = c {
                            push(a);
                        }
                        if let Some(a) = r {
                            push(a);
                        }
                    }
                }
            }
        }
        for tape in self.ple_tapes.iter().flatten() {
            push(&tape.conv_in);
            if let Some(pre) = &tape.pre_conv {
                push(pre);
            }
        }
        for tape in self.qsa_tapes.iter().flatten() {
            push(&tape.ik_rows);
            for a in &tape.pre_index_tail {
                push(a);
            }
            if let Some(flat) = &tape.flat_fallback {
                for c in flat {
                    for a in c.arrays() {
                        push(a);
                    }
                }
            }
        }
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
        settled_conv_origin: Option<(std::sync::Arc<MxArray>, u32)>,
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
                    ..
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
                    settled_conv_origin,
                    pending,
                } => {
                    caches[i].recurrent = Some(settled_state);
                    let origin = settled_conv_origin.map(|(buf, lane_idx)| {
                        (
                            std::sync::Arc::downgrade(&settled_conv.handle),
                            buf,
                            lane_idx,
                        )
                    });
                    caches[i].conv = Some(settled_conv);
                    caches[i].conv_origin = origin;
                    metal_pending_gdn[i] = pending;
                }
                PreparedGdnUpdate::Fallback { conv, recurrent } => {
                    metal_pending_gdn[i] = None;
                    caches[i].conv = conv;
                    caches[i].conv_origin = None;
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
    #[cfg(any(test, feature = "test-hooks"))]
    pub(in super::super) fn apply_to_state(self, state: &mut DecoderState) {
        self.apply_parts(
            &mut state.history,
            &mut state.last_chunk_hidden,
            &mut state.caches,
            &mut state.metal_pending_gdn,
        );
    }
}

/// Wave-invariant GDN routing metadata built ONCE per `lanes_step` or
/// `verify_lanes` wave and shared across all 36 GDN layers (eliminating 36x
/// redundant CPU->GPU `from_int32`/`from_uint32` allocations).
pub(super) struct WaveGdnLayout {
    pub(super) roff_arr: MxArray,
    pub(super) prev_row_offsets: Vec<i32>,
    pub(super) prev_masks: Vec<u32>,
    pub(super) proff_arr: Option<MxArray>,
    /// Coalesced per-lane start offsets `[row_off_0..row_off_{L-1}, shared_p_tot]`
    /// into a wave-shared `SharedGdnBatchTape` on CUDA (`GDN_LANES_FLAG_SHARED_PREV_OFFS`).
    pub(super) shared_prev_offs: Vec<i32>,
    pub(super) shared_proff_arr: Option<MxArray>,
    /// `Int32` contiguous keep counts for CUDA deferred GDN kernels.
    pub(super) pkeep_i32_arr: Option<MxArray>,
    /// `Uint32` path bitmasks for Metal deferred GDN kernels.
    pub(super) pkeep_u32_arr: Option<MxArray>,
}

impl WaveGdnLayout {
    pub(super) fn from_step_lanes(num_lanes: usize) -> Result<Self> {
        let row_offsets: Vec<i32> = (0..=num_lanes).map(|l| l as i32).collect();
        let roff_arr = MxArray::from_int32(&row_offsets, &[row_offsets.len() as i64])?;
        Ok(Self {
            roff_arr,
            prev_row_offsets: Vec::new(),
            prev_masks: Vec::new(),
            proff_arr: None,
            shared_prev_offs: Vec::new(),
            shared_proff_arr: None,
            pkeep_i32_arr: None,
            pkeep_u32_arr: None,
        })
    }

    pub(super) fn from_verify_lanes(
        lanes: &[VerifyLane],
        first_linear_layer: Option<usize>,
    ) -> Result<Self> {
        let num_lanes = lanes.len();
        let mut row_offsets = Vec::with_capacity(num_lanes + 1);
        row_offsets.push(0i32);
        let mut row_cursor = 0i32;
        for lane in lanes {
            row_cursor += lane.tokens.len() as i32;
            row_offsets.push(row_cursor);
        }
        let roff_arr = MxArray::from_int32(&row_offsets, &[row_offsets.len() as i64])?;
        let is_cuda_backend =
            crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu;
        let (
            prev_row_offsets,
            prev_masks,
            proff_arr,
            shared_prev_offs,
            shared_proff_arr,
            pkeep_i32_arr,
            pkeep_u32_arr,
        ) = if let Some(li) = first_linear_layer {
            let mut proff = Vec::with_capacity(num_lanes + 1);
            let mut pmasks = Vec::with_capacity(num_lanes);
            let mut pkeep_i32 = Vec::with_capacity(num_lanes);
            let mut all_contiguous = true;
            let mut shared_sb: Option<std::sync::Arc<SharedGdnBatchTape>> = None;
            let mut shared_p_tot = 0i32;
            let mut shared_offs = vec![0i32; num_lanes + 1];
            let mut any_active = false;
            let mut shared_ok = is_cuda_backend;
            proff.push(0i32);
            let mut prev_cursor = 0i32;
            for (l, lane) in lanes.iter().enumerate() {
                if let Some(pend) = lane
                    .state
                    .metal_pending_gdn
                    .get(li)
                    .and_then(Option::as_ref)
                    && pend.path_mask != 0
                {
                    any_active = true;
                    prev_cursor += pend.lane_row_count()?;
                    proff.push(prev_cursor);
                    pmasks.push(pend.path_mask);
                    if let Some(k) = pend.contiguous_keep() {
                        pkeep_i32.push(k as i32);
                    } else {
                        all_contiguous = false;
                        pkeep_i32.push(0i32);
                    }
                    if shared_ok {
                        if let Some((sb, row_off)) = &pend.shared_batch {
                            match &shared_sb {
                                None => {
                                    if sb.qkv.ndim()? != 2 {
                                        shared_ok = false;
                                    } else {
                                        shared_p_tot = sb.qkv.shape_at(0)? as i32;
                                        if shared_p_tot < 1 {
                                            shared_ok = false;
                                        } else {
                                            shared_sb = Some(std::sync::Arc::clone(sb));
                                        }
                                    }
                                }
                                Some(first) => {
                                    if !std::sync::Arc::ptr_eq(first, sb) {
                                        shared_ok = false;
                                    }
                                }
                            }
                            if shared_ok {
                                let hi_bit = 31 - pend.path_mask.leading_zeros() as i32;
                                if *row_off < 0 || *row_off + hi_bit >= shared_p_tot {
                                    shared_ok = false;
                                } else {
                                    shared_offs[l] = *row_off;
                                }
                            }
                        } else {
                            shared_ok = false;
                        }
                    }
                } else {
                    proff.push(prev_cursor);
                    pmasks.push(0u32);
                    pkeep_i32.push(0i32);
                }
            }
            let proff_a = MxArray::from_int32(&proff, &[proff.len() as i64])?;
            let (shared_offs_out, shared_proff_a) = if shared_ok && any_active {
                shared_offs[num_lanes] = shared_p_tot;
                let arr = if shared_offs == proff {
                    proff_a.clone()
                } else {
                    MxArray::from_int32(&shared_offs, &[shared_offs.len() as i64])?
                };
                (shared_offs, Some(arr))
            } else {
                (Vec::new(), None)
            };
            let pkeep_i32_a = if is_cuda_backend && all_contiguous {
                Some(MxArray::from_int32(&pkeep_i32, &[pkeep_i32.len() as i64])?)
            } else {
                None
            };
            let pkeep_u32_a = if !is_cuda_backend {
                Some(MxArray::from_uint32(&pmasks, &[pmasks.len() as i64])?)
            } else {
                None
            };
            (
                proff,
                pmasks,
                Some(proff_a),
                shared_offs_out,
                shared_proff_a,
                pkeep_i32_a,
                pkeep_u32_a,
            )
        } else {
            (Vec::new(), Vec::new(), None, Vec::new(), None, None, None)
        };
        Ok(Self {
            roff_arr,
            prev_row_offsets,
            prev_masks,
            proff_arr,
            shared_prev_offs,
            shared_proff_arr,
            pkeep_i32_arr,
            pkeep_u32_arr,
        })
    }
}

/// Cached batched CUDA index-block gather/store metadata across all QSA layers
/// in a 1D wave (`verify_lanes` or `lanes_step`).
struct CudaIndexBatchCacheEntry {
    src_indices: Vec<i32>,
    block_positions: Vec<i32>,
    plane_slots: Vec<i32>,
    arrays: (MxArray, MxArray, MxArray),
}

/// Wave-invariant QSA page-table & routing metadata built ONCE per wave (after
/// `record_tokens` allocates physical pages for every lane) and shared across
/// all QSA layers in that wave — eliminating 12x redundant CPU->GPU copies.
pub(super) struct WaveQsaLayout {
    pub(super) page_size: usize,
    pub(super) max_pages: usize,
    pub(super) all_positions: Vec<[i64; 3]>,
    pub(super) any_media: bool,
    pub(super) block_tables: MxArray,
    pub(super) row_to_lane: MxArray,
    pub(super) query_ends: MxArray,
    /// Per-row absolute physical KV slot indices `[T_tot]` Int64 for fused
    /// Metal `metal_qsa_qkv_prep_store_indexed`.
    pub(super) slot_mapping: MxArray,
    /// Per-row absolute physical KV slot indices `[T_tot]` Int32 for fused
    /// CUDA `paged_qk_norm_rope_kv_write_cuda` across all lanes in 1 launch.
    pub(super) slot_mapping_i32: Option<MxArray>,
    /// Per-row 1D logical positions `[T_tot]` Int32 (present when all rows are 1D).
    pub(super) positions_1d: Option<MxArray>,
    /// Cached `(lane_num_blocks, Int32[L])` shared across all 12 QSA layers in a wave.
    lane_nb_cache: std::cell::RefCell<Option<(Vec<i32>, MxArray)>>,
    /// Cached `(r2l_vals, Int32[S])` for sparse indexer rows across QSA layers.
    sparse_r2l_cache: std::cell::RefCell<Option<(Vec<i32>, MxArray)>>,
    /// Cached `(nb_vals, Int32[S])` for sparse indexer block counts across QSA layers.
    sparse_nb_cache: std::cell::RefCell<Option<(Vec<i32>, MxArray)>>,
    /// Cached `(dense_mode, Int32[T_tot])` across QSA layers.
    dense_mode_cache: std::cell::RefCell<Option<(Vec<i32>, MxArray)>>,
    /// Cached `Int32[rows, 1]` zero placeholder for all-dense QSA waves.
    dense_selected_zeros_cache: std::cell::RefCell<Option<(usize, MxArray)>>,
    /// Cached `((seq, first_block, num_blocks, index_rows), Int32[num_blocks])`
    /// index-plane write slots shared across all 12 QSA layers in a wave.
    index_write_slots_cache: std::cell::RefCell<
        Vec<(
            (
                crate::transformer::paged_kv_cache_adapter::SeqId,
                u32,
                u32,
                u32,
            ),
            MxArray,
        )>,
    >,
    /// Cached batched CUDA index-block gather/store metadata across all QSA
    /// layers in a wave.
    cuda_index_batch_cache: std::cell::RefCell<Option<CudaIndexBatchCacheEntry>>,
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
        mut block_cache: Option<&mut paged::GatherBlockTableCache>,
    ) -> Result<Self> {
        let page_size = adapter.block_size() as usize;
        let mut all_positions: Vec<[i64; 3]> = Vec::with_capacity(total_rows);
        let mut positions_1d_vals: Vec<i32> = Vec::with_capacity(total_rows);
        let mut all_1d = true;
        let mut slot_vec: Vec<i32> = Vec::with_capacity(total_rows);
        let mut slots_ok = page_size == 32;
        let mut any_media = false;
        let mut row_to_lane = Vec::with_capacity(total_rows);
        let mut query_ends = Vec::with_capacity(total_rows);
        let mut slot_vals: Vec<i64> = Vec::with_capacity(total_rows);
        let mut lane_block_ids: Vec<Vec<i32>> = Vec::new();
        let mut lane_tables: Vec<(&mlx_paged_attn::SequenceBlockTable, usize)> =
            if num_lanes >= 2 && block_cache.is_some() {
                Vec::with_capacity(num_lanes)
            } else {
                Vec::new()
            };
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
                if slots_ok {
                    if let Ok(slot_i32) = i32::try_from(slot) {
                        slot_vec.push(slot_i32);
                    } else {
                        slots_ok = false;
                    }
                }
                row_to_lane.push(l_idx as i32);
                query_ends.push((pos + 1) as i32);
            }
            if num_lanes == 1
                && let Some(cache) = block_cache.as_deref_mut()
            {
                cached_single_bt = Some(cache.get_or_build_row(table, page_size, base + r_l)?);
            } else if block_cache.is_some() {
                lane_tables.push((table, base + r_l));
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
        } else if let Some(cache) = block_cache {
            cache.get_or_build_batch(&lane_tables, page_size)?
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
        let max_pages = block_tables.shape_at(1)? as usize;
        let row_to_lane = MxArray::from_int32(&row_to_lane, &[total_rows as i64])?;
        let query_ends = MxArray::from_int32(&query_ends, &[total_rows as i64])?;
        let slot_mapping = MxArray::from_int64(&slot_vals, &[total_rows as i64])?;
        let slot_mapping_i32 = if !crate::engine::persistence::compiled_forward_backend_available()
            && super::super::cuda_qwen4_fast_enabled()
            && !any_media
            && slots_ok
            && slot_vec.len() == total_rows
        {
            Some(MxArray::from_int32(&slot_vec, &[total_rows as i64])?)
        } else {
            None
        };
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
            max_pages,
            all_positions,
            any_media,
            block_tables,
            row_to_lane,
            query_ends,
            slot_mapping,
            slot_mapping_i32,
            positions_1d,
            lane_nb_cache: std::cell::RefCell::new(None),
            sparse_r2l_cache: std::cell::RefCell::new(None),
            sparse_nb_cache: std::cell::RefCell::new(None),
            dense_mode_cache: std::cell::RefCell::new(None),
            dense_selected_zeros_cache: std::cell::RefCell::new(None),
            index_write_slots_cache: std::cell::RefCell::new(Vec::new()),
            cuda_index_batch_cache: std::cell::RefCell::new(None),
        })
    }

    /// Return a cached `Int32[L]` array for `lane_num_blocks`, allocating once
    /// on the first QSA layer and reusing across all remaining QSA layers in
    /// the wave whenever `lane_num_blocks` matches.
    pub(super) fn lane_nb_array(&self, lane_num_blocks: &[i32]) -> Result<MxArray> {
        let mut guard = self.lane_nb_cache.borrow_mut();
        if let Some((cached_vec, cached_arr)) = guard.as_ref()
            && cached_vec.as_slice() == lane_num_blocks
        {
            return Ok(cached_arr.clone());
        }
        let arr = MxArray::from_int32(lane_num_blocks, &[lane_num_blocks.len() as i64])?;
        *guard = Some((lane_num_blocks.to_vec(), arr.clone()));
        Ok(arr)
    }

    /// Return a cached `Int32[S]` array for sparse-row lane indices when a
    /// strict subset of rows are sparse (when all rows are sparse, callers
    /// reuse `&self.row_to_lane` directly).
    pub(super) fn sparse_r2l_array(&self, r2l_vals: &[i32]) -> Result<MxArray> {
        let mut guard = self.sparse_r2l_cache.borrow_mut();
        if let Some((cached_vec, cached_arr)) = guard.as_ref()
            && cached_vec.as_slice() == r2l_vals
        {
            return Ok(cached_arr.clone());
        }
        let arr = MxArray::from_int32(r2l_vals, &[r2l_vals.len() as i64])?;
        *guard = Some((r2l_vals.to_vec(), arr.clone()));
        Ok(arr)
    }

    /// Return a cached `Int32[S]` array for sparse-row indexer block counts.
    pub(super) fn sparse_nb_array(&self, nb_vals: &[i32]) -> Result<MxArray> {
        let mut guard = self.sparse_nb_cache.borrow_mut();
        if let Some((cached_vec, cached_arr)) = guard.as_ref()
            && cached_vec.as_slice() == nb_vals
        {
            return Ok(cached_arr.clone());
        }
        let arr = MxArray::from_int32(nb_vals, &[nb_vals.len() as i64])?;
        *guard = Some((nb_vals.to_vec(), arr.clone()));
        Ok(arr)
    }

    /// Return a cached `Int32[T_tot]` array for per-row dense/sparse routing.
    pub(super) fn dense_mode_array(&self, dense_mode: &[i32]) -> Result<MxArray> {
        let mut guard = self.dense_mode_cache.borrow_mut();
        if let Some((cached_vec, cached_arr)) = guard.as_ref()
            && cached_vec.as_slice() == dense_mode
        {
            return Ok(cached_arr.clone());
        }
        let arr = MxArray::from_int32(dense_mode, &[dense_mode.len() as i64])?;
        *guard = Some((dense_mode.to_vec(), arr.clone()));
        Ok(arr)
    }

    /// Return a cached `Int32[rows, 1]` zero placeholder for all-dense waves.
    pub(super) fn dense_selected_zeros(&self, rows: usize) -> Result<MxArray> {
        let mut guard = self.dense_selected_zeros_cache.borrow_mut();
        if let Some((cached_rows, cached_arr)) = guard.as_ref()
            && *cached_rows == rows
        {
            return Ok(cached_arr.clone());
        }
        let arr = MxArray::zeros(&[rows as i64, 1], Some(DType::Int32))?;
        *guard = Some((rows, arr.clone()));
        Ok(arr)
    }

    /// Return a cached `Int32[num_blocks]` array of flat index-plane row slots
    /// for `seq`'s index blocks `first_block..first_block + num_blocks`, built
    /// once on the first QSA layer and reused across all remaining QSA layers
    /// in the wave.
    pub(super) fn index_write_slots_array(
        &self,
        adapter: &crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
        first_block: u32,
        num_blocks: u32,
        index_rows: u32,
    ) -> Result<Option<MxArray>> {
        let key = (seq, first_block, num_blocks, index_rows);
        {
            let guard = self.index_write_slots_cache.borrow();
            if let Some((_, arr)) = guard.iter().find(|(k, _)| *k == key) {
                return Ok(Some(arr.clone()));
            }
        }
        let Some(table) = adapter.block_table_for(seq) else {
            return Ok(None);
        };
        let page_size = adapter.block_size();
        if index_rows == 0 || !page_size.is_multiple_of(index_rows) {
            return Ok(None);
        }
        let ratio_u32 = page_size / index_rows;
        let mut slot_vals = Vec::with_capacity(num_blocks as usize);
        for b in 0..num_blocks {
            let Some(block) = first_block.checked_add(b) else {
                return Ok(None);
            };
            let Some(token) = block.checked_mul(ratio_u32) else {
                return Ok(None);
            };
            let Some(slot) = table.absolute_slot_index(token) else {
                return Ok(None);
            };
            let page = slot / i64::from(page_size);
            let Some(plane_row) =
                i32::try_from(page * i64::from(index_rows) + i64::from(block % index_rows)).ok()
            else {
                return Ok(None);
            };
            slot_vals.push(plane_row);
        }
        let arr = MxArray::from_int32(&slot_vals, &[num_blocks as i64])?;
        self.index_write_slots_cache
            .borrow_mut()
            .push((key, arr.clone()));
        Ok(Some(arr))
    }

    /// Return cached `(src_indices [E, 4], block_positions [E], plane_slots [E])`
    /// Int32 metadata arrays for batched CUDA index-block gather-compress +
    /// single-store across all QSA layers in a wave (1 pinned upload on the
    /// first QSA layer, 0 uploads on the remaining QSA layers).
    pub(super) fn cuda_index_batch_arrays(
        &self,
        src_indices: &[i32],
        block_positions: &[i32],
        plane_slots: &[i32],
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let mut guard = self.cuda_index_batch_cache.borrow_mut();
        if let Some(entry) = guard.as_ref()
            && entry.src_indices.as_slice() == src_indices
            && entry.block_positions.as_slice() == block_positions
            && entry.plane_slots.as_slice() == plane_slots
        {
            return Ok((
                entry.arrays.0.clone(),
                entry.arrays.1.clone(),
                entry.arrays.2.clone(),
            ));
        }
        let e = block_positions.len() as i64;
        let mut pack = crate::array::PackedU32Builder::with_capacity(
            plane_slots.len() + src_indices.len() + block_positions.len(),
            3,
        );
        // Push `plane_slots` first so it has `offset == 0` for zero-copy
        // `mlx_paged_index_store` (`require_zero_offset = true`).
        let s_slots = pack.push_i32(plane_slots, &[e])?;
        let s_src = pack.push_i32(src_indices, &[e, 4])?;
        let s_pos = pack.push_i32(block_positions, &[e])?;
        let packed = pack.finish()?;
        let a_slots = packed[s_slots.index()].clone();
        let a_src = packed[s_src.index()].clone();
        let a_pos = packed[s_pos.index()].clone();
        *guard = Some(CudaIndexBatchCacheEntry {
            src_indices: src_indices.to_vec(),
            block_positions: block_positions.to_vec(),
            plane_slots: plane_slots.to_vec(),
            arrays: (a_src.clone(), a_pos.clone(), a_slots.clone()),
        });
        Ok((a_src, a_pos, a_slots))
    }

    /// Return a cached `Int32[num_blocks]` array of flat global index-plane row
    /// slots for `seq`'s seq-local index blocks `first_block..first_block + num_blocks`
    /// inside an [`super::super::ssd_kv::SsdKvPool`], resolving each block
    /// through `seq`'s virtual slabs.
    pub(super) fn index_write_slots_array_ssd(
        &self,
        ssd_kv: &super::super::ssd_kv::SsdKvPool,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
        first_block: u32,
        num_blocks: u32,
        index_rows: u32,
    ) -> Result<Option<MxArray>> {
        let key = (seq, first_block, num_blocks, index_rows);
        {
            let guard = self.index_write_slots_cache.borrow();
            if let Some((_, arr)) = guard.iter().find(|(k, _)| *k == key) {
                return Ok(Some(arr.clone()));
            }
        }
        let mut slot_vals = Vec::with_capacity(num_blocks as usize);
        for b in 0..num_blocks {
            let Some(local_block) = first_block.checked_add(b) else {
                return Ok(None);
            };
            let Some(gb) = ssd_kv.seq_global_block(seq, local_block) else {
                return Ok(None);
            };
            let Ok(slot_i32) = i32::try_from(gb) else {
                return Ok(None);
            };
            slot_vals.push(slot_i32);
        }
        let arr = MxArray::from_int32(&slot_vals, &[num_blocks as i64])?;
        self.index_write_slots_cache
            .borrow_mut()
            .push((key, arr.clone()));
        Ok(Some(arr))
    }

    fn build_ssd_kv<'a>(
        ssd_kv: &super::super::ssd_kv::SsdKvPool,
        lanes: impl Iterator<
            Item = (
                crate::transformer::paged_kv_cache_adapter::SeqId,
                &'a DecoderState,
                usize,
            ),
        >,
        num_lanes: usize,
        total_rows: usize,
    ) -> Result<Self> {
        let page_size = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let mut seq_ids: Vec<u32> = Vec::with_capacity(num_lanes);
        let mut all_positions: Vec<[i64; 3]> = Vec::with_capacity(total_rows);
        let mut positions_1d_vals: Vec<i32> = Vec::with_capacity(total_rows);
        let mut all_1d = true;
        let mut any_media = false;
        let mut row_to_lane = Vec::with_capacity(total_rows);
        let mut query_ends = Vec::with_capacity(total_rows);

        for (l_idx, (seq, state, r_l)) in lanes.enumerate() {
            seq_ids.push(seq);
            let base = state.history.len();
            let lane_media = !state.positions.is_empty() || state.rope_delta != 0;
            any_media |= lane_media;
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
                all_positions.push(p3);
                row_to_lane.push(l_idx as i32);
                query_ends.push((pos + 1) as i32);
            }
        }

        let block_tables = ssd_kv.build_lanes_index_block_table(&seq_ids)?;
        let max_pages = block_tables.shape_at(1)? as usize;
        let row_to_lane = MxArray::from_int32(&row_to_lane, &[total_rows as i64])?;
        let query_ends = MxArray::from_int32(&query_ends, &[total_rows as i64])?;
        let slot_mapping = MxArray::from_int64(&vec![0i64; total_rows], &[total_rows as i64])?;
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
            max_pages,
            all_positions,
            any_media,
            block_tables,
            row_to_lane,
            query_ends,
            slot_mapping,
            slot_mapping_i32: None,
            positions_1d,
            lane_nb_cache: std::cell::RefCell::new(None),
            sparse_r2l_cache: std::cell::RefCell::new(None),
            sparse_nb_cache: std::cell::RefCell::new(None),
            dense_mode_cache: std::cell::RefCell::new(None),
            dense_selected_zeros_cache: std::cell::RefCell::new(None),
            index_write_slots_cache: std::cell::RefCell::new(Vec::new()),
            cuda_index_batch_cache: std::cell::RefCell::new(None),
        })
    }

    pub(super) fn from_ssd_kv_verify_lanes(
        ssd_kv: &super::super::ssd_kv::SsdKvPool,
        lanes: &[VerifyLane],
    ) -> Result<Self> {
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        Self::build_ssd_kv(
            ssd_kv,
            lanes.iter().map(|l| (l.seq, &l.state, l.tokens.len())),
            lanes.len(),
            total_rows,
        )
    }

    pub(super) fn from_ssd_kv_step_lanes(
        ssd_kv: &super::super::ssd_kv::SsdKvPool,
        lanes: &[Lane],
    ) -> Result<Self> {
        Self::build_ssd_kv(
            ssd_kv,
            lanes.iter().map(|l| (l.seq, &l.state, 1usize)),
            lanes.len(),
            lanes.len(),
        )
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
        block_cache: Option<&mut paged::GatherBlockTableCache>,
    ) -> Result<Self> {
        Self::build(
            adapter,
            lanes.iter().map(|l| (l.seq, &l.state, 1usize)),
            lanes.len(),
            lanes.len(),
            block_cache,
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
        if keep > 0 && self.hidden_row_count() < keep {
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
        let last_chunk_hidden = if keep > 0 {
            Some(self.hidden_row(keep - 1)?)
        } else {
            None
        };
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
                        settled_conv_origin,
                        qkv,
                        k,
                        v,
                        g,
                        beta,
                        shared_batch,
                    } => {
                        let (resolved_conv, resolved_origin) =
                            if let Some((conv_out_arc, lane_idx)) = settled_conv_origin {
                                let hist_len =
                                    config.linear_conv_kernel_dim.saturating_sub(1) as i64;
                                let width = 2
                                    * config.linear_num_key_heads as i64
                                    * config.linear_key_head_dim as i64
                                    + config.linear_num_value_heads as i64
                                        * config.linear_value_head_dim as i64;
                                let l = *lane_idx as i64;
                                let c_l = if conv_out_arc.shape_at(0)? == 1 && l == 0 {
                                    conv_out_arc.reshape(&[hist_len, width])?
                                } else {
                                    conv_out_arc
                                        .slice_axis(0, l, l + 1)?
                                        .reshape(&[hist_len, width])?
                                };
                                (c_l, Some((std::sync::Arc::clone(conv_out_arc), *lane_idx)))
                            } else {
                                (settled_conv.clone(), None)
                            };
                        let pending = (keep > 0).then(|| MetalPendingGdn {
                            qkv: qkv.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            g: g.clone(),
                            beta: beta.clone(),
                            path_mask: MetalPendingGdn::mask_from_keep(keep),
                            shared_batch: shared_batch.clone(),
                        });
                        gdn.push(PreparedGdnUpdate::Deferred {
                            settled_state: settled_state.clone(),
                            settled_conv: resolved_conv,
                            settled_conv_origin: resolved_origin,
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
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn commit_into(self, state: &mut DecoderState, keep: usize, config: &Config) -> Result<()> {
        let prepared = self.prepare_commit(&state.caches, keep, config)?;
        prepared.apply_to_state(state);
        Ok(())
    }
}

/// Pure config predicate shared by the batched deferred GDN verifier
/// (`gdn_verify_lanes_layer`, `gdn_lanes_step_layer_cuda`) and
/// `Inner::draft_verify_snapshot_bytes`.
///
/// Configs outside this predicate fall back to per-step `VerifyStep`
/// snapshots (`DRAFT_VERIFY_ROWS * row_state_bytes`).
#[inline]
pub fn gdn_verify_batch_config_eligible(c: &Config) -> bool {
    c.linear_key_head_dim == 128
        && c.linear_value_head_dim == 128
        && c.linear_num_key_heads > 0
        && c.linear_num_value_heads > 0
        && c.linear_num_value_heads
            .is_multiple_of(c.linear_num_key_heads)
        && (2..=8).contains(&c.linear_conv_kernel_dim)
        && c.rms_norm_eps.is_finite()
        && c.rms_norm_eps > 0.0
        && c.output_gate_type == "sigmoid"
}

impl Decoder {
    /// Capture a standalone `prefix_state::Cell` from a [`PreparedTicketCommit`]
    /// at a 32-token boundary strictly inside a committed verify wave WITHOUT
    /// mutating `self.caches`. When `flush` is `false`, keeps the cell lazy so
    /// Metal callers submit no GPU command buffer until post-target-commit
    /// admission confirms the cell.
    pub(in super::super) fn cell_from_prepared_commit_with_flush(
        &self,
        prepared: PreparedTicketCommit,
        grid: usize,
        flush: bool,
    ) -> Result<Option<super::super::prefix_state::Cell>> {
        use super::super::prefix_state::{BLOCK_ROWS, Cell, LayerCell, RecurrentCell};
        let boundary = prepared.base_history_len + prepared.accepted_tokens.len();
        if boundary == 0 || !boundary.is_multiple_of(BLOCK_ROWS) {
            return Ok(None);
        }
        let c = &self.config;
        let layers = c.num_hidden_layers;
        let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
        let width = 2 * c.linear_num_key_heads as i64 * c.linear_key_head_dim as i64
            + c.linear_num_value_heads as i64 * c.linear_value_head_dim as i64;
        let tiled = self.gguf();
        let fp32_opt_out = prefix_state_fp32_enabled();
        let is_cuda_backend =
            crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu;
        let mut cells = Vec::with_capacity(layers);
        for (i, ((ple, gdn), qsa)) in prepared
            .ple_conv
            .into_iter()
            .zip(prepared.gdn)
            .zip(prepared.qsa)
            .enumerate()
        {
            let ple_conv = match ple {
                Some(Some(a)) => Some(a.deep_copy()?),
                Some(None) => None,
                None => match &self.caches[i].ple_conv {
                    Some(a) => Some(a.deep_copy()?),
                    None => None,
                },
            };
            let (conv, recurrent_arr) = match gdn {
                PreparedGdnUpdate::None => (None, None),
                PreparedGdnUpdate::Deferred {
                    settled_state,
                    settled_conv,
                    pending,
                    ..
                } => {
                    if let Some(p) = pending.filter(|p| p.path_mask != 0) {
                        let conv_in = settled_conv.reshape(&[1, hist_len, width])?;
                        let (pqkv, pk, pv, pg, pb) = p.lane_slices()?;
                        let p_rows = pqkv.shape_at(0)? as i32;
                        let proff = MxArray::from_int32(&[0, p_rows], &[2])?;
                        let pkeep = if is_cuda_backend {
                            let Some(keep) = p.contiguous_keep() else {
                                return Ok(None);
                            };
                            MxArray::from_int32(&[keep as i32], &[1])?
                        } else {
                            MxArray::from_uint32(&[p.path_mask], &[1])?
                        };
                        let Some((st, cv)) = crate::kernels::qwen4::gdn_replay_settle(
                            &settled_state,
                            &conv_in,
                            &pqkv,
                            &pk,
                            &pv,
                            &pg,
                            &pb,
                            &proff,
                            &pkeep,
                            tiled,
                        )?
                        else {
                            return Ok(None);
                        };
                        (Some(cv.reshape(&[hist_len, width])?.deep_copy()?), Some(st))
                    } else {
                        (Some(settled_conv.deep_copy()?), Some(settled_state))
                    }
                }
                PreparedGdnUpdate::Fallback { conv, recurrent } => (
                    match conv {
                        Some(a) => Some(a.deep_copy()?),
                        None => None,
                    },
                    recurrent,
                ),
            };
            let recurrent = match recurrent_arr {
                Some(r) => {
                    let ndim = r.ndim()?;
                    let last = if ndim > 0 {
                        r.shape_at(ndim - 1)? as usize
                    } else {
                        0
                    };
                    if !fp32_opt_out
                        && r.dtype()? == DType::Float32
                        && last > 0
                        && last.is_multiple_of(crate::array::state_codec::STATE_CODEC_BLOCK)
                    {
                        let (codes, scales) = crate::array::state_codec::quantize_f32_block32(&r)?;
                        Some(RecurrentCell::Int8 { codes, scales })
                    } else {
                        Some(RecurrentCell::F32(r.deep_copy()?))
                    }
                }
                None => None,
            };
            let index_blocks = match qsa {
                PreparedQsaUpdate::Paged { index_blocks, .. } => index_blocks,
                PreparedQsaUpdate::Flat(saved) => saved.index_blocks,
                PreparedQsaUpdate::None => self.caches[i].index_blocks,
            };
            cells.push(LayerCell {
                conv,
                recurrent,
                ple_conv,
                index_blocks,
            });
        }
        let cell = Cell {
            grid,
            layers: cells,
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        if flush {
            let refs: Vec<&MxArray> = cell.arrays().collect();
            if !refs.is_empty() {
                if super::super::cuda_qwen4_fast_enabled() {
                    MxArray::async_eval_arrays_with_context(
                        &refs,
                        "qwen4::prefix::mtp_checkpoint",
                    )?;
                } else {
                    MxArray::flush_graph_barrier_with_context(
                        &refs,
                        "qwen4::prefix::mtp_checkpoint",
                    )?;
                }
            }
        }
        Ok(Some(cell))
    }

    /// Capture a standalone `prefix_state::Cell` from a [`PreparedTicketCommit`]
    /// at a 32-token boundary strictly inside a committed verify wave WITHOUT
    /// mutating `self.caches`. Used by Design B rolling decode checkpoints when
    /// multi-row `commit_mtp` jumps across a 32-token block boundary.
    pub(in super::super) fn cell_from_prepared_commit(
        &self,
        prepared: PreparedTicketCommit,
        grid: usize,
    ) -> Result<Option<super::super::prefix_state::Cell>> {
        self.cell_from_prepared_commit_with_flush(prepared, grid, true)
    }

    /// Capture a standalone `prefix_state::Cell` at a 32-token boundary inside
    /// a committed Metal verify-tree wave without mutating `self.caches`.
    ///
    /// Metal solo and multi-lane tree tickets carry the same per-layer PLE/GDN
    /// speculative tapes as `VerifyLaneTicket`, but their accepted path can be
    /// a non-contiguous list of tree nodes. Rebuild only layers up to the
    /// boundary's accepted prefix and reuse
    /// [`Self::cell_from_prepared_commit_with_flush`] with `flush = false`
    /// (including its Metal `gdn_replay_settle` path) so no GPU command buffer
    /// is submitted before post-target-commit admission confirms the cell.
    pub(in super::super) fn cell_from_metal_tree_prefix(
        &self,
        base_history_len: usize,
        ple_tapes: &[Option<PleVerifyTape>],
        gdn_tapes: &[Option<GdnVerifyTape>],
        accepted_prefix: &[usize],
        grid: usize,
    ) -> Result<Option<super::super::prefix_state::Cell>> {
        use super::super::prefix_state::BLOCK_ROWS;

        let keep = accepted_prefix.len();
        if keep == 0 || accepted_prefix[0] != 0 {
            return Ok(None);
        }
        let Some(boundary) = base_history_len.checked_add(keep) else {
            return Ok(None);
        };
        if !boundary.is_multiple_of(BLOCK_ROWS)
            || accepted_prefix.iter().any(|&node| node >= 32)
            || accepted_prefix.windows(2).any(|w| w[0] >= w[1])
        {
            return Ok(None);
        }
        let layers = self.config.num_hidden_layers;
        if ple_tapes.len() != layers || gdn_tapes.len() != layers {
            return Ok(None);
        }
        let ratio = self.config.indexer_compress_ratio.max(1);
        let contiguous = accepted_prefix
            .iter()
            .enumerate()
            .all(|(idx, &node)| idx == node);
        let mut ple_conv = Vec::with_capacity(layers);
        let mut gdn = Vec::with_capacity(layers);
        let mut qsa = Vec::with_capacity(layers);

        for i in 0..layers {
            let ple = if self.config.ple_layer_ids.contains(&(i + 1)) {
                let Some(tape) = ple_tapes[i].as_ref() else {
                    return Ok(None);
                };
                let conv_in = if contiguous {
                    tape.conv_in.slice_axis(0, 0, keep as i64)?
                } else {
                    let idx: Vec<i32> = accepted_prefix
                        .iter()
                        .map(|&node| i32::try_from(node).unwrap_or(i32::MAX))
                        .collect();
                    let idx = MxArray::from_int32(&idx, &[keep as i64])?;
                    tape.conv_in.take(&idx, 0)?
                };
                Some(math::advance_conv_history(
                    tape.pre_conv.as_ref(),
                    &conv_in,
                    keep,
                    self.config.ple_conv_kernel_size,
                    self.config.ngram_size,
                )?)
            } else {
                None
            };
            ple_conv.push(ple);

            let g = if self.config.linear(i) {
                let Some(tape) = gdn_tapes[i].as_ref() else {
                    return Ok(None);
                };
                match tape {
                    GdnVerifyTape::Deferred {
                        settled_state,
                        settled_conv,
                        settled_conv_origin,
                        qkv,
                        k,
                        v,
                        g,
                        beta,
                        shared_batch,
                    } => {
                        let (resolved_conv, resolved_origin) =
                            if let Some((conv_out_arc, lane_idx)) = settled_conv_origin {
                                let hist_len =
                                    self.config.linear_conv_kernel_dim.saturating_sub(1) as i64;
                                let width = 2
                                    * self.config.linear_num_key_heads as i64
                                    * self.config.linear_key_head_dim as i64
                                    + self.config.linear_num_value_heads as i64
                                        * self.config.linear_value_head_dim as i64;
                                let lane = i64::from(*lane_idx);
                                let c_l = if conv_out_arc.shape_at(0)? == 1 && lane == 0 {
                                    conv_out_arc.reshape(&[hist_len, width])?
                                } else {
                                    conv_out_arc
                                        .slice_axis(0, lane, lane + 1)?
                                        .reshape(&[hist_len, width])?
                                };
                                (c_l, Some((std::sync::Arc::clone(conv_out_arc), *lane_idx)))
                            } else {
                                (settled_conv.clone(), None)
                            };
                        let pending = (keep > 0).then(|| MetalPendingGdn {
                            qkv: qkv.clone(),
                            k: k.clone(),
                            v: v.clone(),
                            g: g.clone(),
                            beta: beta.clone(),
                            path_mask: MetalPendingGdn::mask_from_nodes(accepted_prefix),
                            shared_batch: shared_batch.clone(),
                        });
                        PreparedGdnUpdate::Deferred {
                            settled_state: settled_state.clone(),
                            settled_conv: resolved_conv,
                            settled_conv_origin: resolved_origin,
                            pending,
                        }
                    }
                    GdnVerifyTape::Fallback { after, .. } => {
                        if !contiguous {
                            return Ok(None);
                        }
                        let (conv, recurrent) = after.get(keep - 1).ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 Metal tree checkpoint missing GDN fallback row",
                            )
                        })?;
                        PreparedGdnUpdate::Fallback {
                            conv: conv.clone(),
                            recurrent: recurrent.clone(),
                        }
                    }
                }
            } else {
                PreparedGdnUpdate::None
            };
            gdn.push(g);

            qsa.push(if self.config.linear(i) {
                PreparedQsaUpdate::None
            } else {
                PreparedQsaUpdate::Paged {
                    index_blocks: boundary / ratio,
                    index_tail: Vec::new(),
                }
            });
        }

        let prepared = PreparedTicketCommit {
            base_history_len,
            accepted_tokens: vec![0; keep],
            last_chunk_hidden: None,
            ple_conv,
            gdn,
            qsa,
        };
        self.cell_from_prepared_commit_with_flush(prepared, grid, false)
    }

    /// Lazily fold any pending Metal deferred GDN updates into
    /// `self.caches[i].recurrent` and `self.caches[i].conv` via
    /// `qwen4_gdn_replay_settle` (pure lazy GPU op, ZERO extra CPU<->GPU sync!).
    pub fn settle_metal_pending_gdn(&mut self) -> Result<()> {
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
            let (pqkv, pk, pv, pg, pb) = p.lane_slices()?;
            let p_rows = pqkv.shape_at(0)? as i32;
            let prev_row_offsets = MxArray::from_int32(&[0, p_rows], &[2])?;
            let is_cuda_backend =
                crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu;
            let prev_keep = if is_cuda_backend {
                let keep = p.contiguous_keep().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen4 CUDA deferred GDN settle received non-contiguous path mask",
                    )
                })?;
                MxArray::from_int32(&[keep as i32], &[1])?
            } else {
                MxArray::from_uint32(&[p.path_mask], &[1])?
            };
            let (state_out, conv_out) = crate::kernels::qwen4::gdn_replay_settle(
                &state_in,
                &conv_in,
                &pqkv,
                &pk,
                &pv,
                &pg,
                &pb,
                &prev_row_offsets,
                &prev_keep,
                tiled,
            )?
            .ok_or_else(|| Error::from_reason("Qwen4 deferred GDN settle replay failed"))?;
            let conv_out_arc = std::sync::Arc::new(conv_out.clone());
            let conv_out_2d = conv_out.reshape(&[hist_len, width])?;
            let conv_origin = (
                std::sync::Arc::downgrade(&conv_out_2d.handle),
                conv_out_arc,
                0u32,
            );
            self.caches[i].recurrent = Some(state_out);
            self.caches[i].conv = Some(conv_out_2d);
            self.caches[i].conv_origin = Some(conv_origin);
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
            let mut pkeeps_u32: Vec<u32> = Vec::with_capacity(n);
            let mut pkeeps_i32: Vec<i32> = Vec::with_capacity(n);
            let is_cuda_backend =
                crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu;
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
                let (pqkv, pk, pv, pg, pb) = p.lane_slices()?;
                let rows = pqkv.shape_at(0)? as i32;
                cursor += rows;
                proffs.push(cursor);
                if is_cuda_backend {
                    let keep = p.contiguous_keep().ok_or_else(|| {
                        Error::from_reason(
                            "Qwen4 CUDA batched GDN settle received non-contiguous path mask",
                        )
                    })?;
                    pkeeps_i32.push(keep as i32);
                } else {
                    pkeeps_u32.push(p.path_mask);
                }
                states_in.push(s_in);
                convs_in.push(c_in);
                pqkvs.push(pqkv);
                pks.push(pk);
                pvs.push(pv);
                pgs.push(pg);
                pbs.push(pb);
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
            let pkeep_arr = if is_cuda_backend {
                MxArray::from_int32(&pkeeps_i32, &[pkeeps_i32.len() as i64])?
            } else {
                MxArray::from_uint32(&pkeeps_u32, &[pkeeps_u32.len() as i64])?
            };
            let (state_out, conv_out) = crate::kernels::qwen4::gdn_replay_settle(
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
            .ok_or_else(|| Error::from_reason("Qwen4 batched GDN settle replay failed"))?;
            let conv_out_arc = std::sync::Arc::new(conv_out.clone());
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
                let origin = (
                    std::sync::Arc::downgrade(&c_l.handle),
                    std::sync::Arc::clone(&conv_out_arc),
                    slot_idx as u32,
                );
                updates.push((s_l, c_l, origin));
            }
            for (&lane_idx, (s_l, c_l, origin)) in active_indices.iter().zip(updates) {
                lanes[lane_idx].state.caches[i].recurrent = Some(s_l);
                lanes[lane_idx].state.caches[i].conv = Some(c_l);
                lanes[lane_idx].state.caches[i].conv_origin = Some(origin);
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

    /// Batched multi-lane deferred-fold GDN for `verify_lanes` (`L ∈ 1..=8` on Metal,
    /// `L ∈ 1..=4` on CUDA). Runs AOT `qwen4_gdn_verify_batch_deferred_lanes` per GDN
    /// layer, staging settled pre-wave `(state_out, conv_out)` and the lightweight
    /// per-row tape on `GdnVerifyTape::Deferred` inside `lane.ticket` without mutating
    /// `lane.state` before `verify_lanes_pass` completes — ZERO speculative state DRAM
    /// writes!
    pub(super) fn gdn_verify_lanes_layer(
        &mut self,
        dtype: DType,
        projections: &GdnProjections,
        lanes: &mut [VerifyLane],
        i: usize,
        wave_gdn_layout: Option<&WaveGdnLayout>,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let nh = c.linear_num_value_heads as i64;
        let kh = c.linear_num_key_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        let conv_w = self.gdn_conv1d_weight(i)?;

        let is_metal = crate::engine::persistence::compiled_forward_backend_available();
        let is_cuda = !is_metal && super::super::cuda_qwen4_fast_enabled();
        let conv_w = if is_cuda && conv_w.dtype()? != DType::Float32 {
            conv_w.astype(DType::Float32)?
        } else {
            conv_w
        };
        let heads_ok = if is_metal {
            c.gdn_metal_heads_supported()
                && (2..=8).contains(&c.linear_conv_kernel_dim)
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0
                && c.output_gate_type == "sigmoid"
        } else if is_cuda {
            gdn_verify_batch_config_eligible(&c)
        } else {
            false
        };
        let batch_eligible = heads_ok
            && projections.qkv.dtype()? == DType::BFloat16
            && projections.z.dtype()? == DType::BFloat16
            && conv_w.dtype()? == DType::Float32;

        if batch_eligible {
            let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
            let norm_w = self.gdn_norm_weight(i)?;
            let norm_ok = if is_cuda {
                matches!(norm_w.dtype()?, DType::Float32 | DType::BFloat16)
            } else {
                norm_w.dtype()? == DType::Float32
            };
            if norm_ok {
                let num_lanes = lanes.len();
                let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
                let width = 2 * kh * kd + nh * vd;
                let mut row_offsets = Vec::with_capacity(num_lanes + 1);
                let mut prev_masks: Vec<u32> = Vec::with_capacity(num_lanes);
                let mut prev_keeps_i32: Vec<i32> = Vec::with_capacity(num_lanes);
                let mut all_contiguous = true;
                row_offsets.push(0i32);
                let mut row_cursor = 0i32;
                let mut active_prev_mask = 0u32;
                for (l, lane) in lanes.iter().enumerate() {
                    row_cursor += lane.tokens.len() as i32;
                    row_offsets.push(row_cursor);
                    if let Some(pend) = lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                        && pend.path_mask != 0
                    {
                        if l < 32 {
                            active_prev_mask |= 1u32 << l;
                        }
                        prev_masks.push(pend.path_mask);
                        if let Some(k) = pend.contiguous_keep() {
                            prev_keeps_i32.push(k as i32);
                        } else {
                            all_contiguous = false;
                            prev_keeps_i32.push(0i32);
                        }
                    } else {
                        prev_masks.push(0u32);
                        prev_keeps_i32.push(0i32);
                    }
                }
                let cat = |items: &[MxArray]| -> Result<MxArray> {
                    if items.len() == 1 {
                        Ok(items[0].clone())
                    } else {
                        MxArray::concatenate_many(items.iter().collect(), Some(0))
                    }
                };

                // Zero-concat multi-lane path (`1 <= num_lanes <= 8` on Metal,
                // `1 <= num_lanes <= 4` on CUDA):
                // passes per-lane `state_ins` directly (0 `state_batch` concat,
                // 0 slab retention, zero-alloc aliasing for inactive lanes),
                // coalesces `conv_in` via `LayerCache::conv_origin` (0 concat),
                // and coalesces `prev_*` via `SharedGdnBatchTape` (0 concat,
                // 0 per-lane tape `slice_axis`).
                let deferred_lanes_cap = if is_cuda {
                    super::super::LANES
                } else {
                    super::super::MAX_LANES
                };
                if num_lanes <= deferred_lanes_cap && (!is_cuda || all_contiguous) {
                    let mut shared_conv: Option<std::sync::Arc<MxArray>> = None;
                    let mut conv_lane_idx: Vec<u32> = Vec::with_capacity(num_lanes);
                    let mut conv_coalesced = num_lanes >= 2;
                    if conv_coalesced {
                        for lane in lanes.iter() {
                            let Some(conv) = &lane.state.caches[i].conv else {
                                conv_coalesced = false;
                                break;
                            };
                            let Some((weak_h, shared_buf, orig_idx)) =
                                &lane.state.caches[i].conv_origin
                            else {
                                conv_coalesced = false;
                                break;
                            };
                            let same_handle = weak_h
                                .upgrade()
                                .is_some_and(|h| std::sync::Arc::ptr_eq(&h, &conv.handle));
                            if !same_handle || (is_cuda && *orig_idx >= 16) {
                                conv_coalesced = false;
                                break;
                            }
                            match &shared_conv {
                                None => {
                                    if shared_buf.ndim()? != 3
                                        || shared_buf.dtype()? != DType::BFloat16
                                        || shared_buf.shape_at(1)? != hist_len
                                        || shared_buf.shape_at(2)? != width
                                        || (*orig_idx as i64) >= shared_buf.shape_at(0)?
                                    {
                                        conv_coalesced = false;
                                        break;
                                    }
                                    shared_conv = Some(std::sync::Arc::clone(shared_buf));
                                }
                                Some(first_buf) => {
                                    if !std::sync::Arc::ptr_eq(first_buf, shared_buf)
                                        || (*orig_idx as i64) >= first_buf.shape_at(0)?
                                    {
                                        conv_coalesced = false;
                                        break;
                                    }
                                }
                            }
                            conv_lane_idx.push(*orig_idx);
                        }
                    }
                    let (conv_in_for_lanes, conv_in_idx, conv_is_coalesced) = if conv_coalesced
                        && let Some(buf) = shared_conv
                    {
                        ((*buf).clone(), conv_lane_idx, true)
                    } else {
                        let mut convs_in = Vec::with_capacity(num_lanes);
                        for lane in lanes.iter() {
                            let c_in = match &lane.state.caches[i].conv {
                                Some(h) => h.reshape(&[1, hist_len, width])?,
                                None => {
                                    MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?
                                }
                            };
                            convs_in.push(c_in);
                        }
                        let idxs: Vec<u32> = (0..num_lanes as u32).collect();
                        (cat(&convs_in)?, idxs, false)
                    };

                    let mut shared_prev: Option<std::sync::Arc<SharedGdnBatchTape>> = None;
                    let mut shared_prev_offs = vec![0i32; num_lanes];
                    let mut shared_p_tot = 0i32;
                    let mut prev_coalesced = active_prev_mask != 0;
                    if prev_coalesced {
                        for (l, lane) in lanes.iter().enumerate() {
                            if prev_masks[l] == 0 {
                                continue;
                            }
                            let Some(pend) =
                                lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                            else {
                                prev_coalesced = false;
                                break;
                            };
                            let Some((sb, row_off)) = &pend.shared_batch else {
                                prev_coalesced = false;
                                break;
                            };
                            match &shared_prev {
                                None => {
                                    if sb.qkv.ndim()? != 2 || sb.qkv.shape_at(1)? != width {
                                        prev_coalesced = false;
                                        break;
                                    }
                                    shared_p_tot = sb.qkv.shape_at(0)? as i32;
                                    if shared_p_tot < 1
                                        || sb.k.shape_at(0)? as i32 != shared_p_tot
                                        || sb.v.shape_at(0)? as i32 != shared_p_tot
                                        || sb.g.shape_at(0)? as i32 != shared_p_tot
                                        || sb.beta.shape_at(0)? as i32 != shared_p_tot
                                    {
                                        prev_coalesced = false;
                                        break;
                                    }
                                    shared_prev = Some(std::sync::Arc::clone(sb));
                                }
                                Some(first_sb) => {
                                    if !std::sync::Arc::ptr_eq(first_sb, sb) {
                                        prev_coalesced = false;
                                        break;
                                    }
                                }
                            }
                            let hi_bit = 31 - pend.path_mask.leading_zeros() as i32;
                            if *row_off < 0 || *row_off + hi_bit >= shared_p_tot {
                                prev_coalesced = false;
                                break;
                            }
                            shared_prev_offs[l] = *row_off;
                        }
                    }
                    let (
                        pqkv_b,
                        pk_b,
                        pv_b,
                        pg_b,
                        pb_b,
                        lanes_proffs,
                        cuda_proffs,
                        prev_is_coalesced,
                    ) = if active_prev_mask == 0 {
                        (
                            MxArray::zeros(&[1, width], Some(DType::BFloat16))?,
                            MxArray::zeros(&[1, kh, kd], Some(DType::BFloat16))?,
                            MxArray::zeros(&[1, nh, vd], Some(DType::BFloat16))?,
                            MxArray::zeros(&[1, nh], Some(DType::Float32))?,
                            MxArray::zeros(&[1, nh], Some(DType::Float32))?,
                            vec![0i32; num_lanes],
                            vec![0i32; num_lanes + 1],
                            false,
                        )
                    } else if prev_coalesced && let Some(sb) = shared_prev {
                        let mut cuda_shared = Vec::with_capacity(num_lanes + 1);
                        cuda_shared.extend_from_slice(&shared_prev_offs);
                        cuda_shared.push(shared_p_tot);
                        (
                            sb.qkv.clone(),
                            sb.k.clone(),
                            sb.v.clone(),
                            sb.g.clone(),
                            sb.beta.clone(),
                            shared_prev_offs,
                            cuda_shared,
                            true,
                        )
                    } else {
                        let mut pqkvs = Vec::with_capacity(num_lanes);
                        let mut pks = Vec::with_capacity(num_lanes);
                        let mut pvs = Vec::with_capacity(num_lanes);
                        let mut pgs = Vec::with_capacity(num_lanes);
                        let mut pbs = Vec::with_capacity(num_lanes);
                        let mut packed_offs = vec![0i32; num_lanes];
                        let mut packed_cuda = Vec::with_capacity(num_lanes + 1);
                        packed_cuda.push(0i32);
                        let mut prev_cursor = 0i32;
                        for (l, lane) in lanes.iter().enumerate() {
                            if prev_masks[l] != 0
                                && let Some(pend) =
                                    lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                            {
                                let (pqkv, pk, pv, pg, pb) = pend.lane_slices()?;
                                packed_offs[l] = prev_cursor;
                                prev_cursor += pqkv.shape_at(0)? as i32;
                                pqkvs.push(pqkv);
                                pks.push(pk);
                                pvs.push(pv);
                                pgs.push(pg);
                                pbs.push(pb);
                            }
                            packed_cuda.push(prev_cursor);
                        }
                        (
                            cat(&pqkvs)?,
                            cat(&pks)?,
                            cat(&pvs)?,
                            cat(&pgs)?,
                            cat(&pbs)?,
                            packed_offs,
                            packed_cuda,
                            false,
                        )
                    };

                    if is_cuda {
                        let owned_roff;
                        let roff_arr = match wave_gdn_layout {
                            Some(wg) => &wg.roff_arr,
                            None => {
                                owned_roff =
                                    MxArray::from_int32(&row_offsets, &[row_offsets.len() as i64])?;
                                &owned_roff
                            }
                        };
                        let owned_proff;
                        let proff_arr = if prev_is_coalesced {
                            match wave_gdn_layout {
                                Some(wg)
                                    if wg.shared_prev_offs == cuda_proffs
                                        && wg.shared_proff_arr.is_some() =>
                                {
                                    wg.shared_proff_arr.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 wave GDN missing shared_proff_arr",
                                        )
                                    })?
                                }
                                _ => {
                                    owned_proff = MxArray::from_int32(
                                        &cuda_proffs,
                                        &[cuda_proffs.len() as i64],
                                    )?;
                                    &owned_proff
                                }
                            }
                        } else {
                            match wave_gdn_layout {
                                Some(wg)
                                    if wg.prev_row_offsets == cuda_proffs
                                        && wg.prev_masks == prev_masks
                                        && wg.proff_arr.is_some() =>
                                {
                                    wg.proff_arr.as_ref().ok_or_else(|| {
                                        Error::from_reason("Qwen4 wave GDN missing proff_arr")
                                    })?
                                }
                                _ => {
                                    owned_proff = MxArray::from_int32(
                                        &cuda_proffs,
                                        &[cuda_proffs.len() as i64],
                                    )?;
                                    &owned_proff
                                }
                            }
                        };
                        let owned_pkeep_i32;
                        let pkeep_i32_arr = match wave_gdn_layout {
                            Some(wg)
                                if wg.prev_masks == prev_masks && wg.pkeep_i32_arr.is_some() =>
                            {
                                wg.pkeep_i32_arr.as_ref().ok_or_else(|| {
                                    Error::from_reason("Qwen4 wave GDN missing pkeep_i32_arr")
                                })?
                            }
                            _ => {
                                owned_pkeep_i32 = MxArray::from_int32(
                                    &prev_keeps_i32,
                                    &[prev_keeps_i32.len() as i64],
                                )?;
                                &owned_pkeep_i32
                            }
                        };
                        // Bit-pack `conv_in` slot map (bit 4 + bits 16..31) and
                        // non-monotonic shared tape offsets flag (bit 5) into
                        // `active_prev_mask` alongside lane active bits 0..3.
                        let mut packed_active_mask = active_prev_mask & 0xFu32;
                        if conv_is_coalesced {
                            packed_active_mask |= 1u32 << 4;
                            for (l, &slot) in conv_in_idx.iter().enumerate() {
                                packed_active_mask |= (slot & 0xFu32) << (16 + 4 * l);
                            }
                        }
                        if prev_is_coalesced {
                            packed_active_mask |= 1u32 << 5;
                        }
                        // Perform all fallible prep BEFORE taking active lanes'
                        // `recurrent` so unique `Arc::strong_count == 1` states
                        // can be donated in-place (`S_pre -> S_settled`, folding
                        // already-committed `0..prev_keep[l]` with zero
                        // `cu::malloc_async` and zero sm_121 graph splits) while
                        // inactive or shared lanes stay untouched.
                        let qkv_2d = projections.qkv.reshape(&[row_cursor as i64, width])?;
                        let mut fallback_zeros: Vec<Option<MxArray>> =
                            Vec::with_capacity(num_lanes);
                        for lane in lanes.iter() {
                            if lane.state.caches[i].recurrent.is_some() {
                                fallback_zeros.push(None);
                            } else {
                                fallback_zeros.push(Some(MxArray::zeros(
                                    &[1, nh, vd, kd],
                                    Some(DType::Float32),
                                )?));
                            }
                        }
                        let mut took_active_recurrent = Vec::with_capacity(num_lanes);
                        let mut owned_states_in = Vec::with_capacity(num_lanes);
                        for (l, (lane, zero)) in lanes.iter_mut().zip(fallback_zeros).enumerate() {
                            let is_active = (active_prev_mask & (1u32 << l)) != 0;
                            if is_active {
                                match lane.state.caches[i].recurrent.take() {
                                    Some(s) => {
                                        took_active_recurrent.push(true);
                                        owned_states_in.push(s);
                                    }
                                    None => {
                                        took_active_recurrent.push(false);
                                        let z = zero.ok_or_else(|| {
                                            Error::from_reason(
                                                "Qwen4 deferred GDN missing preallocated zero state",
                                            )
                                        })?;
                                        owned_states_in.push(z);
                                    }
                                }
                            } else {
                                took_active_recurrent.push(false);
                                match &lane.state.caches[i].recurrent {
                                    Some(s) => owned_states_in.push(s.clone()),
                                    None => {
                                        let z = zero.ok_or_else(|| {
                                            Error::from_reason(
                                                "Qwen4 deferred GDN missing preallocated zero state",
                                            )
                                        })?;
                                        owned_states_in.push(z);
                                    }
                                }
                            }
                        }
                        match crate::kernels::qwen4::gdn_verify_batch_deferred_lanes_owned_cuda(
                            &projections.qkv,
                            &projections.z,
                            &projections.a,
                            &projections.b,
                            &conv_w,
                            &scale,
                            &dt,
                            &norm_w,
                            owned_states_in,
                            &conv_in_for_lanes,
                            &pqkv_b,
                            &pk_b,
                            &pv_b,
                            &pg_b,
                            &pb_b,
                            roff_arr,
                            proff_arr,
                            pkeep_i32_arr,
                            packed_active_mask,
                            c.rms_norm_eps,
                            self.gguf(),
                        )? {
                            crate::kernels::qwen4::GdnDeferredLanesOutcome::Ready(r) => {
                                let crate::kernels::qwen4::GdnVerifyBatchLanesOutputs {
                                    out,
                                    state_outs,
                                    conv_out,
                                    k_tape,
                                    v_tape,
                                    g_tape,
                                    beta_tape,
                                } = r;
                                let conv_out_arc = std::sync::Arc::new(conv_out.clone());
                                let shared_tape = std::sync::Arc::new(SharedGdnBatchTape {
                                    qkv: qkv_2d.clone(),
                                    k: k_tape.clone(),
                                    v: v_tape.clone(),
                                    g: g_tape.clone(),
                                    beta: beta_tape.clone(),
                                });
                                // Immediately install settled `recurrent` and clear
                                // `metal_pending_gdn[i]` on active lanes (so an
                                // in-place donated lane can never double-fold
                                // `prev_*` on retry or ticket drop) while leaving
                                // inactive lanes' caches completely untouched.
                                let mut ticket_states: Vec<MxArray> = Vec::with_capacity(num_lanes);
                                for (l, (lane, s_l)) in lanes.iter_mut().zip(state_outs).enumerate()
                                {
                                    if (active_prev_mask & (1u32 << l)) != 0 {
                                        lane.state.caches[i].recurrent = Some(s_l.clone());
                                        if let Some(slot) = lane.state.metal_pending_gdn.get_mut(i)
                                        {
                                            *slot = None;
                                        }
                                        ticket_states.push(s_l);
                                    } else if let Some(orig) = &lane.state.caches[i].recurrent {
                                        ticket_states.push(orig.clone());
                                    } else {
                                        ticket_states.push(s_l);
                                    }
                                }
                                // Keep active lanes' `conv` + `conv_origin` in sync
                                // with their settled `recurrent` (lazy views backed
                                // by `conv_out_arc`; `push_pending_cache_arrays`
                                // evaluates `conv_out_arc` once across all lanes).
                                for (l, lane) in lanes.iter_mut().enumerate() {
                                    if (active_prev_mask & (1u32 << l)) != 0 {
                                        let l_i64 = l as i64;
                                        let c_l = if num_lanes == 1 {
                                            conv_out_arc.reshape(&[hist_len, width])?
                                        } else {
                                            conv_out_arc
                                                .slice_axis(0, l_i64, l_i64 + 1)?
                                                .reshape(&[hist_len, width])?
                                        };
                                        let origin = (
                                            std::sync::Arc::downgrade(&c_l.handle),
                                            std::sync::Arc::clone(&conv_out_arc),
                                            l as u32,
                                        );
                                        lane.state.caches[i].conv = Some(c_l);
                                        lane.state.caches[i].conv_origin = Some(origin);
                                    }
                                }
                                for (l, (lane, s_l)) in
                                    lanes.iter_mut().zip(ticket_states).enumerate()
                                {
                                    if let Some(ticket) = lane.ticket.as_mut() {
                                        ticket.gdn_tapes[i] = Some(GdnVerifyTape::Deferred {
                                            settled_state: s_l,
                                            settled_conv: conv_out.clone(),
                                            settled_conv_origin: Some((
                                                std::sync::Arc::clone(&conv_out_arc),
                                                l as u32,
                                            )),
                                            qkv: qkv_2d.clone(),
                                            k: k_tape.clone(),
                                            v: v_tape.clone(),
                                            g: g_tape.clone(),
                                            beta: beta_tape.clone(),
                                            shared_batch: Some((
                                                std::sync::Arc::clone(&shared_tape),
                                                row_offsets[l],
                                            )),
                                        });
                                    }
                                }
                                return Ok(out);
                            }
                            crate::kernels::qwen4::GdnDeferredLanesOutcome::Unsupported(
                                returned_states,
                            ) => {
                                for ((lane, &took), s) in lanes
                                    .iter_mut()
                                    .zip(&took_active_recurrent)
                                    .zip(returned_states)
                                {
                                    if took {
                                        lane.state.caches[i].recurrent = Some(s);
                                    }
                                }
                            }
                        }
                    } else {
                        // Perform all fallible prep BEFORE taking active lanes'
                        // `recurrent` so unique `Arc::strong_count == 1` states
                        // can be donated in-place (`S_pre -> S_settled`, folding
                        // already-committed `prev_masks[l]` with zero allocation)
                        // while inactive or shared lanes stay untouched.
                        let qkv_2d = projections.qkv.reshape(&[row_cursor as i64, width])?;
                        let mut fallback_zeros: Vec<Option<MxArray>> =
                            Vec::with_capacity(num_lanes);
                        for lane in lanes.iter() {
                            if lane.state.caches[i].recurrent.is_some() {
                                fallback_zeros.push(None);
                            } else {
                                fallback_zeros.push(Some(MxArray::zeros(
                                    &[1, nh, vd, kd],
                                    Some(DType::Float32),
                                )?));
                            }
                        }
                        let mut took_donated = Vec::with_capacity(num_lanes);
                        let mut owned_states_in = Vec::with_capacity(num_lanes);
                        for (l, (lane, zero)) in lanes.iter_mut().zip(fallback_zeros).enumerate() {
                            let can_donate = prev_masks[l] != 0
                                && lane.state.caches[i].recurrent.as_ref().is_some_and(
                                    crate::kernels::qwen4::metal::can_donate_gdn_state,
                                );
                            if can_donate {
                                match lane.state.caches[i].recurrent.take() {
                                    Some(s) => {
                                        took_donated.push(true);
                                        owned_states_in.push(s);
                                    }
                                    None => {
                                        took_donated.push(false);
                                        let z = zero.ok_or_else(|| {
                                            Error::from_reason(
                                                "Qwen4 deferred GDN missing preallocated zero state",
                                            )
                                        })?;
                                        owned_states_in.push(z);
                                    }
                                }
                            } else {
                                took_donated.push(false);
                                match &lane.state.caches[i].recurrent {
                                    Some(s) => owned_states_in.push(s.clone()),
                                    None => {
                                        let z = zero.ok_or_else(|| {
                                            Error::from_reason(
                                                "Qwen4 deferred GDN missing preallocated zero state",
                                            )
                                        })?;
                                        owned_states_in.push(z);
                                    }
                                }
                            }
                        }
                        match crate::kernels::qwen4::metal::gdn_verify_batch_deferred_lanes_owned(
                            &projections.qkv,
                            &projections.z,
                            &projections.a,
                            &projections.b,
                            &conv_w,
                            &scale,
                            &dt,
                            &norm_w,
                            owned_states_in,
                            &conv_in_for_lanes,
                            &pqkv_b,
                            &pk_b,
                            &pv_b,
                            &pg_b,
                            &pb_b,
                            &row_offsets,
                            &lanes_proffs,
                            &prev_masks,
                            &conv_in_idx,
                            c.rms_norm_eps,
                            self.gguf(),
                        )? {
                            crate::kernels::qwen4::GdnDeferredLanesOutcome::Ready(r) => {
                                let crate::kernels::qwen4::GdnVerifyBatchLanesOutputs {
                                    out,
                                    state_outs,
                                    conv_out,
                                    k_tape,
                                    v_tape,
                                    g_tape,
                                    beta_tape,
                                } = r;
                                let conv_out_arc = std::sync::Arc::new(conv_out.clone());
                                let shared_tape = std::sync::Arc::new(SharedGdnBatchTape {
                                    qkv: qkv_2d.clone(),
                                    k: k_tape.clone(),
                                    v: v_tape.clone(),
                                    g: g_tape.clone(),
                                    beta: beta_tape.clone(),
                                });
                                // Immediately install settled `recurrent` and clear
                                // `metal_pending_gdn[i]` ONLY on lanes that actually
                                // donated in-place (`took_donated[l] == true`), so an
                                // in-place donated lane can never double-fold
                                // `prev_*` on retry or ticket drop while inactive,
                                // shared (e.g. prefix-snapshot), and unevaluated lanes
                                // keep their pre-wave caches and replay tapes intact
                                // (staging `s_l` on `ticket.gdn_tapes[i]` for commit).
                                let mut ticket_states: Vec<MxArray> = Vec::with_capacity(num_lanes);
                                for (l, (lane, s_l)) in lanes.iter_mut().zip(state_outs).enumerate()
                                {
                                    if took_donated[l] {
                                        lane.state.caches[i].recurrent = Some(s_l.clone());
                                        if let Some(slot) = lane.state.metal_pending_gdn.get_mut(i)
                                        {
                                            *slot = None;
                                        }
                                        ticket_states.push(s_l);
                                    } else if prev_masks[l] != 0 {
                                        ticket_states.push(s_l);
                                    } else if let Some(orig) = &lane.state.caches[i].recurrent {
                                        ticket_states.push(orig.clone());
                                    } else {
                                        ticket_states.push(s_l);
                                    }
                                }
                                // Keep donated lanes' `conv` + `conv_origin` in sync
                                // with their settled `recurrent` (lazy views backed
                                // by `conv_out_arc`; `push_pending_cache_arrays`
                                // evaluates `conv_out_arc` once across all lanes).
                                for (l, lane) in lanes.iter_mut().enumerate() {
                                    if took_donated[l] {
                                        let l_i64 = l as i64;
                                        let c_l = if num_lanes == 1 {
                                            conv_out_arc.reshape(&[hist_len, width])?
                                        } else {
                                            conv_out_arc
                                                .slice_axis(0, l_i64, l_i64 + 1)?
                                                .reshape(&[hist_len, width])?
                                        };
                                        let origin = (
                                            std::sync::Arc::downgrade(&c_l.handle),
                                            std::sync::Arc::clone(&conv_out_arc),
                                            l as u32,
                                        );
                                        lane.state.caches[i].conv = Some(c_l);
                                        lane.state.caches[i].conv_origin = Some(origin);
                                    }
                                }
                                for (l, (lane, s_l)) in
                                    lanes.iter_mut().zip(ticket_states).enumerate()
                                {
                                    if let Some(ticket) = lane.ticket.as_mut() {
                                        ticket.gdn_tapes[i] = Some(GdnVerifyTape::Deferred {
                                            settled_state: s_l,
                                            settled_conv: conv_out.clone(),
                                            settled_conv_origin: Some((
                                                std::sync::Arc::clone(&conv_out_arc),
                                                l as u32,
                                            )),
                                            qkv: qkv_2d.clone(),
                                            k: k_tape.clone(),
                                            v: v_tape.clone(),
                                            g: g_tape.clone(),
                                            beta: beta_tape.clone(),
                                            shared_batch: Some((
                                                std::sync::Arc::clone(&shared_tape),
                                                row_offsets[l],
                                            )),
                                        });
                                    }
                                }
                                return Ok(out);
                            }
                            crate::kernels::qwen4::GdnDeferredLanesOutcome::Unsupported(
                                returned_states,
                            ) => {
                                for ((lane, &took), s) in
                                    lanes.iter_mut().zip(&took_donated).zip(returned_states)
                                {
                                    if took {
                                        lane.state.caches[i].recurrent = Some(s);
                                    }
                                }
                            }
                        }
                    }
                }

                let mut states_in = Vec::with_capacity(num_lanes);
                let mut convs_in = Vec::with_capacity(num_lanes);
                let mut prev_row_offsets = Vec::with_capacity(num_lanes + 1);
                let mut pqkvs = Vec::new();
                let mut pks = Vec::new();
                let mut pvs = Vec::new();
                let mut pgs = Vec::new();
                let mut pbs = Vec::new();
                prev_row_offsets.push(0i32);
                let mut prev_cursor = 0i32;
                for lane in lanes.iter() {
                    let s_in = match &lane.state.caches[i].recurrent {
                        Some(s) => s.clone(),
                        None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
                    };
                    states_in.push(s_in);
                    let c_in = match &lane.state.caches[i].conv {
                        Some(h) => h.reshape(&[1, hist_len, width])?,
                        None => MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?,
                    };
                    convs_in.push(c_in);
                    if let Some(pend) = lane.state.metal_pending_gdn.get(i).and_then(Option::as_ref)
                        && pend.path_mask != 0
                    {
                        let (pqkv, pk, pv, pg, pb) = pend.lane_slices()?;
                        let p_rows = pqkv.shape_at(0)? as i32;
                        prev_cursor += p_rows;
                        prev_row_offsets.push(prev_cursor);
                        pqkvs.push(pqkv);
                        pks.push(pk);
                        pvs.push(pv);
                        pgs.push(pg);
                        pbs.push(pb);
                    } else {
                        prev_row_offsets.push(prev_cursor);
                    }
                }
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
                let owned_roff;
                let roff_arr = match wave_gdn_layout {
                    Some(wg) => &wg.roff_arr,
                    None => {
                        owned_roff =
                            MxArray::from_int32(&row_offsets, &[row_offsets.len() as i64])?;
                        &owned_roff
                    }
                };
                let owned_proff;
                let proff_arr = match wave_gdn_layout {
                    Some(wg)
                        if wg.prev_row_offsets == prev_row_offsets
                            && wg.prev_masks == prev_masks
                            && wg.proff_arr.is_some() =>
                    {
                        wg.proff_arr
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("Qwen4 wave GDN missing proff_arr"))?
                    }
                    _ => {
                        owned_proff = MxArray::from_int32(
                            &prev_row_offsets,
                            &[prev_row_offsets.len() as i64],
                        )?;
                        &owned_proff
                    }
                };
                if is_cuda && all_contiguous {
                    let owned_pkeep_i32;
                    let pkeep_i32_arr = match wave_gdn_layout {
                        Some(wg) if wg.prev_masks == prev_masks && wg.pkeep_i32_arr.is_some() => {
                            wg.pkeep_i32_arr.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 wave GDN missing pkeep_i32_arr")
                            })?
                        }
                        _ => {
                            owned_pkeep_i32 = MxArray::from_int32(
                                &prev_keeps_i32,
                                &[prev_keeps_i32.len() as i64],
                            )?;
                            &owned_pkeep_i32
                        }
                    };
                    let state_batch = cat(&states_in)?;
                    if let Some(res) = crate::kernels::qwen4::gdn_verify_batch_deferred(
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
                        roff_arr,
                        proff_arr,
                        pkeep_i32_arr,
                        c.rms_norm_eps,
                        self.gguf(),
                    )? {
                        let qkv_2d = projections.qkv.reshape(&[row_cursor as i64, width])?;
                        let conv_out_arc = std::sync::Arc::new(res.conv_out.clone());
                        let shared_tape = std::sync::Arc::new(SharedGdnBatchTape {
                            qkv: qkv_2d.clone(),
                            k: res.k_tape.clone(),
                            v: res.v_tape.clone(),
                            g: res.g_tape.clone(),
                            beta: res.beta_tape.clone(),
                        });
                        let mut updates = Vec::with_capacity(num_lanes);
                        for (l, &row_off) in row_offsets.iter().take(num_lanes).enumerate() {
                            let s_l = if num_lanes == 1 {
                                res.state_out.clone()
                            } else {
                                res.state_out.slice_axis(0, l as i64, l as i64 + 1)?
                            };
                            let conv_origin =
                                Some((std::sync::Arc::clone(&conv_out_arc), l as u32));
                            let shared_batch = Some((std::sync::Arc::clone(&shared_tape), row_off));
                            updates.push(GdnVerifyTape::Deferred {
                                settled_state: s_l,
                                settled_conv: res.conv_out.clone(),
                                settled_conv_origin: conv_origin,
                                qkv: qkv_2d.clone(),
                                k: res.k_tape.clone(),
                                v: res.v_tape.clone(),
                                g: res.g_tape.clone(),
                                beta: res.beta_tape.clone(),
                                shared_batch,
                            });
                        }
                        for (lane, tape) in lanes.iter_mut().zip(updates) {
                            if let Some(ticket) = lane.ticket.as_mut() {
                                ticket.gdn_tapes[i] = Some(tape);
                            }
                        }
                        return Ok(res.out);
                    }
                } else if !is_cuda {
                    let owned_pkeep_u32;
                    let pkeep_arr = match wave_gdn_layout {
                        Some(wg)
                            if wg.prev_row_offsets == prev_row_offsets
                                && wg.prev_masks == prev_masks
                                && wg.pkeep_u32_arr.is_some() =>
                        {
                            wg.pkeep_u32_arr.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 wave GDN missing pkeep_u32_arr")
                            })?
                        }
                        _ => {
                            owned_pkeep_u32 =
                                MxArray::from_uint32(&prev_masks, &[prev_masks.len() as i64])?;
                            &owned_pkeep_u32
                        }
                    };
                    let state_batch = cat(&states_in)?;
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
                        roff_arr,
                        proff_arr,
                        pkeep_arr,
                        c.rms_norm_eps,
                        self.gguf(),
                    )? {
                        let qkv_2d = projections.qkv.reshape(&[row_cursor as i64, width])?;
                        let conv_out_arc = std::sync::Arc::new(res.conv_out.clone());
                        let shared_tape = std::sync::Arc::new(SharedGdnBatchTape {
                            qkv: qkv_2d.clone(),
                            k: res.k_tape.clone(),
                            v: res.v_tape.clone(),
                            g: res.g_tape.clone(),
                            beta: res.beta_tape.clone(),
                        });
                        let mut updates = Vec::with_capacity(num_lanes);
                        for (l, &row_off) in row_offsets.iter().take(num_lanes).enumerate() {
                            let s_l = if num_lanes == 1 {
                                res.state_out.clone()
                            } else {
                                res.state_out.slice_axis(0, l as i64, l as i64 + 1)?
                            };
                            let conv_origin =
                                Some((std::sync::Arc::clone(&conv_out_arc), l as u32));
                            let shared_batch = Some((std::sync::Arc::clone(&shared_tape), row_off));
                            updates.push(GdnVerifyTape::Deferred {
                                settled_state: s_l,
                                settled_conv: res.conv_out.clone(),
                                settled_conv_origin: conv_origin,
                                qkv: qkv_2d.clone(),
                                k: res.k_tape.clone(),
                                v: res.v_tape.clone(),
                                g: res.g_tape.clone(),
                                beta: res.beta_tape.clone(),
                                shared_batch,
                            });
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

    /// Batched multi-lane direct (non-deferred) CUDA GDN step for `lanes_step`
    /// (`L in 2..=4`, `r_l == 1`): runs all lanes in 2 CUDA kernel launches per
    /// GDN layer instead of serializing `L` per-lane `gdn_mix` dispatches.
    pub(super) fn gdn_lanes_step_layer_cuda(
        &mut self,
        projections: &GdnProjections,
        lanes: &mut [Lane],
        i: usize,
        wave_gdn_layout: Option<&WaveGdnLayout>,
    ) -> Result<Option<MxArray>> {
        if !super::super::cuda_qwen4_fast_enabled() || lanes.is_empty() {
            return Ok(None);
        }
        let c = self.config.clone();
        let kh = c.linear_num_key_heads as i64;
        let nh = c.linear_num_value_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        if !gdn_verify_batch_config_eligible(&c)
            || projections.qkv.dtype()? != DType::BFloat16
            || projections.z.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let conv_w = self.gdn_conv1d_weight(i)?;
        let conv_w = if conv_w.dtype()? != DType::Float32 {
            conv_w.astype(DType::Float32)?
        } else {
            conv_w
        };
        let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
        let norm_w = self.gdn_norm_weight(i)?;
        if !matches!(norm_w.dtype()?, DType::Float32 | DType::BFloat16) {
            return Ok(None);
        }
        let num_lanes = lanes.len();
        let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
        let width = (2 * kh + nh) * kd;
        let mut convs_in = Vec::with_capacity(num_lanes);
        let mut row_offsets = Vec::with_capacity(num_lanes + 1);
        for (l, lane) in lanes.iter().enumerate() {
            row_offsets.push(l as i32);
            let c_in = match &lane.state.caches[i].conv {
                Some(h) => h.reshape(&[1, hist_len, width])?,
                None => MxArray::zeros(&[1, hist_len, width], Some(DType::BFloat16))?,
            };
            convs_in.push(c_in);
        }
        row_offsets.push(num_lanes as i32);
        let cat = |items: &[MxArray]| -> Result<MxArray> {
            if items.len() == 1 {
                Ok(items[0].clone())
            } else {
                MxArray::concatenate_many(items.iter().collect(), Some(0))
            }
        };
        let conv_batch = cat(&convs_in)?;
        let owned_roff;
        let roff_arr = match wave_gdn_layout {
            Some(wg) => &wg.roff_arr,
            None => {
                owned_roff = MxArray::from_int32(&row_offsets, &[row_offsets.len() as i64])?;
                &owned_roff
            }
        };
        if num_lanes <= 4 {
            // Pre-allocate zero states for uninitialized lanes BEFORE taking
            // `lane.state.caches[i].recurrent` so any fallible allocation cannot
            // leave lanes half-taken. Consuming owned `states_in` hands unique
            // ownership into `gdn_verify_batch_direct_lanes_cuda`, which mutates
            // uniquely owned, already-available lane states 100% in-place with
            // zero allocation/copy while leaving shared snapshots (e.g. `mtp`
            // Fast Path 1 `bases` or prefix cache clones) untouched.
            let mut fallback_zeros: Vec<Option<MxArray>> = Vec::with_capacity(num_lanes);
            for lane in lanes.iter() {
                if lane.state.caches[i].recurrent.is_some() {
                    fallback_zeros.push(None);
                } else {
                    fallback_zeros.push(Some(MxArray::zeros(
                        &[1, nh, vd, kd],
                        Some(DType::Float32),
                    )?));
                }
            }
            let mut had_recurrent = Vec::with_capacity(num_lanes);
            let mut states_in = Vec::with_capacity(num_lanes);
            for (lane, zero) in lanes.iter_mut().zip(fallback_zeros) {
                match lane.state.caches[i].recurrent.take() {
                    Some(s) => {
                        had_recurrent.push(true);
                        states_in.push(s);
                    }
                    None => {
                        had_recurrent.push(false);
                        let z = zero.ok_or_else(|| {
                            Error::from_reason("Qwen4 GDN lanes missing preallocated zero state")
                        })?;
                        states_in.push(z);
                    }
                }
            }
            let (out, next_states, next_convs) =
                match crate::kernels::qwen4::gdn_verify_batch_direct_lanes_cuda(
                    &projections.qkv,
                    &projections.z,
                    &projections.a,
                    &projections.b,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    states_in,
                    &conv_batch,
                    roff_arr,
                    c.rms_norm_eps,
                    self.gguf(),
                )? {
                    crate::kernels::qwen4::GdnDirectLanesOutcome::Ready {
                        out,
                        next_states,
                        next_convs,
                    } => (out, next_states, next_convs),
                    crate::kernels::qwen4::GdnDirectLanesOutcome::Unsupported(states_in) => {
                        for ((lane, &was_some), s) in
                            lanes.iter_mut().zip(&had_recurrent).zip(states_in)
                        {
                            if was_some {
                                lane.state.caches[i].recurrent = Some(s);
                            }
                        }
                        return Ok(None);
                    }
                };
            let mut next_conv_slices = Vec::with_capacity(num_lanes);
            for l in 0..num_lanes {
                let c_l = next_convs
                    .slice_axis(0, l as i64, l as i64 + 1)?
                    .reshape(&[hist_len, width])?;
                next_conv_slices.push(c_l);
            }
            for ((lane, s_l), c_l) in lanes.iter_mut().zip(next_states).zip(next_conv_slices) {
                lane.state.caches[i].recurrent = Some(s_l);
                lane.state.caches[i].conv = Some(c_l);
                lane.state.caches[i].conv_origin = None;
            }
            return Ok(Some(out));
        }
        let mut states_in = Vec::with_capacity(num_lanes);
        for lane in lanes.iter() {
            let s_in = match &lane.state.caches[i].recurrent {
                Some(s) => s.clone(),
                None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            };
            states_in.push(s_in);
        }
        let state_batch = cat(&states_in)?;
        let Some((out, next_states, next_convs)) =
            crate::kernels::qwen4::gdn_verify_batch_direct_cuda(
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
                roff_arr,
                c.rms_norm_eps,
                self.gguf(),
            )?
        else {
            return Ok(None);
        };
        for (l, lane) in lanes.iter_mut().enumerate() {
            let s_l = if num_lanes == 1 {
                next_states.clone()
            } else {
                next_states.slice_axis(0, l as i64, l as i64 + 1)?
            };
            let c_l = next_convs
                .slice_axis(0, l as i64, l as i64 + 1)?
                .reshape(&[hist_len, width])?;
            lane.state.caches[i].recurrent = Some(s_l);
            lane.state.caches[i].conv = Some(c_l);
            lane.state.caches[i].conv_origin = None;
        }
        Ok(Some(out))
    }

    /// Whether the AOT `qwen4_paged_qsa_attention_batch` (Metal) or native CUDA
    /// `paged_qsa_attention_batch_cuda` kernel can serve paged QSA on this
    /// decoder configuration and activation dtype.
    pub fn can_use_paged_qsa_batch(&self, dtype: DType) -> bool {
        let c = &self.config;
        let metal_ok = crate::engine::persistence::compiled_forward_backend_available()
            && (c.head_dim == 256 || c.head_dim == 128);
        let cuda_ok = super::super::cuda_paged_qsa_sm_supported()
            && super::super::cuda_qwen4_fast_enabled()
            && matches!(
                c.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            )
            && c.head_dim == 256
            && c.indexer_compress_ratio == 4
            && (1..=512).contains(&(c.indexer_budget / c.indexer_compress_ratio))
            && c.num_key_value_heads > 0
            && (c.num_attention_heads / c.num_key_value_heads) <= 16
            && (self.yarn.is_none() || self.cuda_yarn_params.is_some());
        (self.paged.is_some() || (self.ssd_kv.is_some() && metal_ok))
            && self.position_override.is_none()
            && (metal_ok || cuda_ok)
            && dtype == DType::BFloat16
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
        let (r2l, qends, sel, dense) = {
            let mut scalars = self.solo_metal_qsa_scalars.borrow_mut();
            let r2l = scalars.zero_1d()?;
            let qends = scalars.qends((pos + 1) as i32)?;
            let (sel, dense) = match selected_block_ids {
                Some(ids) => {
                    let topk = ids.size()? as i64;
                    (
                        ids.reshape(&[1, topk])?.astype(DType::Int32)?,
                        scalars.zero_1d()?,
                    )
                }
                None => (scalars.zero_1x1()?, scalars.one_1d()?),
            };
            (r2l, qends, sel, dense)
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

    /// Extract 1D `i32` positions if every row has equal 3D axes (`p[0]==p[1]==p[2]`)
    /// and fits in `i32` (enabling analytical 1D RoPE without cos/sin tables when
    /// `self.yarn.is_none()`).
    fn qsa_try_1d_positions_i32(positions: &[[i64; 3]]) -> Option<Vec<i32>> {
        let mut out = Vec::with_capacity(positions.len());
        for &p in positions {
            if p[0] != p[1] || p[1] != p[2] {
                return None;
            }
            out.push(i32::try_from(p[0]).ok()?);
        }
        Some(out)
    }

    /// Single-dispatch Metal block-indexer K mean-pool + RMSNorm + 1D/mRoPE +
    /// direct paged index-plane scatter, accepting `0..=3` prepended tail rows
    /// (`block_indexer_k_pool_store` / `block_indexer_k_pool_store_tail`) so
    /// neither `concatenate_many` nor `mlx_paged_index_store` runs on the hot
    /// path. Falls back to `emit_keys = true` + `store_index_rows` (still zero
    /// `concatenate_many`) when the index plane cannot be written natively, and
    /// returns `Ok(None)` when ineligible so callers use the generic fallback.
    #[allow(clippy::too_many_arguments)]
    fn metal_block_indexer_k_pool_tail_store(
        &mut self,
        i: usize,
        layer: u32,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
        layout: &WaveQsaLayout,
        k_rows: &MxArray,
        pre_tail: &[MxArray],
        first_block: usize,
        num_blocks: usize,
        ratio: usize,
        block_positions: &[[i64; 3]],
        any_media: bool,
    ) -> Result<Option<MxArray>> {
        let tail_len = pre_tail.len();
        if super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || k_rows.dtype()? != DType::BFloat16
            || tail_len > 3
            || num_blocks == 0
            || ratio == 0
            || block_positions.len() != num_blocks
        {
            return Ok(None);
        }
        let c = self.config.clone();
        let k_norm_w = if let Some(key) = self.qsa_keys_for(i).map(|k| Arc::clone(&k.ik_norm)) {
            self.dense_by_key(&key)?
        } else {
            self.dense(
                &format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
                &format!("blk.{i}.indexer.k_norm.weight"),
            )?
        };
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        let rope_dims = c.rope_dims();
        let exact_f32_rope_theta = {
            let theta_f64 = c.rope_theta();
            let f = theta_f64 as f32;
            (f.is_finite() && f > 0.0 && f64::from(f) == theta_f64).then_some(f)
        };
        let mut bpos_owned: Option<MxArray> = None;
        let mut cos_sin_owned: Option<(MxArray, MxArray)> = None;
        let mut base_pos = 0i32;
        let mut rope_theta = 0.0f32;
        if rope_dims > 0 {
            if self.yarn.is_none()
                && let Some(theta_f32) = exact_f32_rope_theta
                && let Some(pos_1d) = Self::qsa_try_1d_positions_i32(block_positions)
            {
                rope_theta = theta_f32;
                let p0 = pos_1d[0];
                let stride = i32::try_from(ratio).ok();
                let contiguous = stride.is_some_and(|st| {
                    pos_1d.iter().enumerate().all(|(b, &p)| {
                        i32::try_from(b)
                            .ok()
                            .and_then(|bi| bi.checked_mul(st))
                            .and_then(|off| p0.checked_add(off))
                            == Some(p)
                    })
                });
                if contiguous {
                    base_pos = p0;
                } else {
                    bpos_owned = Some(MxArray::from_int32(&pos_1d, &[num_blocks as i64])?);
                }
            } else {
                cos_sin_owned =
                    Some(self.rotary_cos_sin_explicit(block_positions.to_vec(), any_media)?);
            }
        }
        let (cos_opt, sin_opt) = match &cos_sin_owned {
            Some((cos, sin)) => (Some(cos), Some(sin)),
            None => (None, None),
        };
        let eps = c.rms_norm_eps as f32;
        let id = c.indexer_head_dim as i64;
        let tail_refs_buf: Option<[&MxArray; 3]> = if tail_len > 0 {
            Some([
                &pre_tail[0],
                pre_tail.get(1).unwrap_or(&pre_tail[0]),
                pre_tail.get(2).unwrap_or(&pre_tail[0]),
            ])
        } else {
            None
        };

        // 1. Primary path: fuse pool + RMSNorm + RoPE + direct scatter into
        //    `index_plane` (`emit_keys = false`) — zero `concatenate_many` AND
        //    zero `mlx_paged_index_store`!
        let direct_meta = (|| -> Result<Option<(MxArray, MxArray)>> {
            if let Some(adapter) = self.paged.as_ref() {
                let Ok(plane) = adapter.index_pool_array(layer) else {
                    return Ok(None);
                };
                if plane.ndim()? != 3
                    || !matches!(plane.dtype()?, DType::BFloat16 | DType::Uint8)
                    || plane.shape_at(2)? != id
                {
                    return Ok(None);
                }
                let Ok(index_rows) = u32::try_from(plane.shape_at(1)?) else {
                    return Ok(None);
                };
                let page_size = adapter.block_size();
                if index_rows == 0
                    || !page_size.is_multiple_of(index_rows)
                    || (page_size / index_rows) as usize != ratio
                {
                    return Ok(None);
                }
                let (Ok(first_block_u32), Ok(num_blocks_u32)) =
                    (u32::try_from(first_block), u32::try_from(num_blocks))
                else {
                    return Ok(None);
                };
                let Some(block_slots) = layout.index_write_slots_array(
                    adapter,
                    seq,
                    first_block_u32,
                    num_blocks_u32,
                    index_rows,
                )?
                else {
                    return Ok(None);
                };
                Ok(Some((plane, block_slots)))
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                let Ok(plane) = ssd_kv.index_pool_array(layer as usize) else {
                    return Ok(None);
                };
                let plane_dtype = plane.dtype()?;
                if plane.ndim()? != 3
                    || !matches!(plane_dtype, DType::BFloat16 | DType::Uint8)
                    || plane.shape_at(2)? != id
                    || plane.shape_at(1)? != super::super::ssd_kv::SSD_KV_INDEX_ROWS_PER_PAGE as i64
                    || ratio != super::super::ssd_kv::SSD_KV_PAGE_TOKENS
                {
                    return Ok(None);
                }
                let (Ok(first_block_u32), Ok(num_blocks_u32)) =
                    (u32::try_from(first_block), u32::try_from(num_blocks))
                else {
                    return Ok(None);
                };
                let Some(block_slots) = layout.index_write_slots_array_ssd(
                    ssd_kv,
                    seq,
                    first_block_u32,
                    num_blocks_u32,
                    super::super::ssd_kv::SSD_KV_INDEX_ROWS_PER_PAGE as u32,
                )?
                else {
                    return Ok(None);
                };
                Ok(Some((plane, block_slots)))
            } else {
                Ok(None)
            }
        })()?;

        if let Some((plane, block_slots)) = direct_meta {
            let direct_res = if let Some(ref refs) = tail_refs_buf {
                crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                    k_rows,
                    &refs[..tail_len],
                    None,
                    &k_norm_w,
                    bpos_owned.as_ref(),
                    cos_opt,
                    sin_opt,
                    Some(&block_slots),
                    Some(&plane),
                    num_blocks,
                    ratio,
                    base_pos,
                    rope_dims,
                    rope_theta,
                    eps,
                    weight_offset,
                    false,
                )?
            } else {
                crate::kernels::qwen4::metal::block_indexer_k_pool_store(
                    k_rows,
                    None,
                    &k_norm_w,
                    bpos_owned.as_ref(),
                    cos_opt,
                    sin_opt,
                    Some(&block_slots),
                    Some(&plane),
                    num_blocks,
                    ratio,
                    base_pos,
                    rope_dims,
                    rope_theta,
                    eps,
                    weight_offset,
                    false,
                )?
            };
            if let Some((_, Some(written_plane))) = direct_res {
                if let Some(adapter) = self.paged.as_mut() {
                    adapter
                        .commit_native_index_write(layer, written_plane.clone())
                        .map_err(Error::from_reason)?;
                } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                    ssd_kv.commit_native_index_write(layer as usize, written_plane.clone())?;
                }
                return Ok(Some(written_plane));
            }
        }

        // 2. Secondary path: when direct plane scatter declined (e.g. non-BF16
        //    index pool), still run `block_indexer_k_pool_store_tail` with
        //    `emit_keys = true` + `store_index_rows` to eliminate `concatenate_many`.
        if let Some(ref refs) = tail_refs_buf
            && let Some((Some(blocks_all), _)) =
                crate::kernels::qwen4::metal::block_indexer_k_pool_store_tail(
                    k_rows,
                    &refs[..tail_len],
                    None,
                    &k_norm_w,
                    bpos_owned.as_ref(),
                    cos_opt,
                    sin_opt,
                    None,
                    None,
                    num_blocks,
                    ratio,
                    base_pos,
                    rope_dims,
                    rope_theta,
                    eps,
                    weight_offset,
                    true,
                )?
        {
            if let Some(adapter) = self.paged.as_mut() {
                adapter.activate_request(seq).map_err(Error::from_reason)?;
                let plane = adapter
                    .store_index_rows(layer, &blocks_all, first_block as u32)
                    .map_err(Error::from_reason)?;
                return Ok(Some(plane));
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                let plane = ssd_kv.store_index_rows_seq(
                    seq,
                    layer as usize,
                    &blocks_all,
                    first_block as u32,
                )?;
                return Ok(Some(plane));
            }
        }

        Ok(None)
    }

    /// Batched single-launch CUDA indexer K-pool gather + compression + single
    /// `mlx_paged_index_store` across all completed 4-token blocks in a 1D wave
    /// (`verify_lanes` or `lanes_step`), reusing cached wave-level metadata in
    /// `WaveQsaLayout` across all 12 QSA layers.
    #[allow(clippy::too_many_arguments)]
    fn cuda_batch_compress_store_index_blocks(
        &mut self,
        i: usize,
        layer: u32,
        id: i64,
        ratio: usize,
        layout: &WaveQsaLayout,
        ik_all: &MxArray,
        tail_refs: &[&MxArray],
        src_indices_flat: &[i32],
        block_positions_vals: &[i32],
        target_seq_blocks: &[(crate::transformer::paged_kv_cache_adapter::SeqId, usize)],
    ) -> Result<Option<MxArray>> {
        let num_blocks = target_seq_blocks.len();
        if num_blocks == 0
            || ratio != 4
            || tail_refs.len() > 12
            || block_positions_vals.len() != num_blocks
            || src_indices_flat.len() != num_blocks * 4
        {
            return Ok(None);
        }
        let plane_meta = {
            let Some(adapter) = self.paged.as_ref() else {
                return Ok(None);
            };
            let Ok(plane) = adapter.index_pool_array(layer) else {
                return Ok(None);
            };
            if plane.ndim()? != 3
                || !matches!(plane.dtype()?, DType::BFloat16 | DType::Uint8)
                || plane.shape_at(2)? != id
            {
                return Ok(None);
            }
            let Ok(index_rows) = u32::try_from(plane.shape_at(1)?) else {
                return Ok(None);
            };
            let page_size = adapter.block_size();
            if index_rows == 0
                || !page_size.is_multiple_of(index_rows)
                || (page_size / index_rows) as usize != ratio
            {
                return Ok(None);
            }
            let ratio_u32 = page_size / index_rows;
            let mut plane_slots = Vec::with_capacity(num_blocks);
            for &(seq, target_block) in target_seq_blocks {
                let Some(table) = adapter.block_table_for(seq) else {
                    return Ok(None);
                };
                let Ok(block_u32) = u32::try_from(target_block) else {
                    return Ok(None);
                };
                let Some(token) = block_u32.checked_mul(ratio_u32) else {
                    return Ok(None);
                };
                let Some(slot) = table.absolute_slot_index(token) else {
                    return Ok(None);
                };
                let page = slot / i64::from(page_size);
                let Ok(plane_row) =
                    i32::try_from(page * i64::from(index_rows) + i64::from(block_u32 % index_rows))
                else {
                    return Ok(None);
                };
                plane_slots.push(plane_row);
            }
            (plane, plane_slots)
        };
        let (plane, plane_slots) = plane_meta;
        let (src_indices_arr, block_positions_arr, plane_slots_arr) =
            layout.cuda_index_batch_arrays(src_indices_flat, block_positions_vals, &plane_slots)?;
        let Some(compressed_all) = self.cuda_compress_index_blocks_gather(
            ik_all,
            tail_refs,
            &src_indices_arr,
            &block_positions_arr,
            i,
        )?
        else {
            return Ok(None);
        };
        let mut out = std::ptr::null_mut();
        // SAFETY: `plane`, `compressed_all`, and `plane_slots_arr` are live
        // owning `MxArray` handles matching the CUDA BF16/FP8 `mlx_paged_index_store`
        // contract; `out` is written only on success and adopted via `MxArray::from_handle`.
        let ok = unsafe {
            mlx_sys::mlx_paged_index_store(
                plane.as_raw_ptr(),
                compressed_all.as_raw_ptr(),
                plane_slots_arr.as_raw_ptr(),
                &mut out,
            )
        };
        if !ok || out.is_null() {
            if !out.is_null() {
                unsafe { mlx_sys::mlx_array_delete(out) };
            }
            return Ok(None);
        }
        let written = MxArray::from_handle(out, "paged_index_store")?;
        let adapter = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 batched QSA lost paged cache"))?;
        adapter
            .commit_native_index_write(layer, written.clone())
            .map_err(Error::from_reason)?;
        Ok(Some(written))
    }

    /// Batched paged QSA for `verify_lanes` (`L ∈ 1..=4`, `T_tot ∈ 1..=32`):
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
        if self.ssd_kv.is_some() {
            return self.qsa_verify_lanes_layer_ssd_kv(mixed, projections, lanes, i, wave_layout);
        }
        if !self.can_use_paged_qsa_batch(dtype) {
            return self.qsa_verify_lanes_fallback(mixed, projections, lanes, i);
        }

        let c = self.config.clone();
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

        // 1.5 Native CUDA BF16 paged QSA fast path:
        //     - 1 fused `paged_qk_norm_rope_kv_write_cuda` across all T_tot rows
        //     - per-lane `cuda_compress_index_blocks` + `store_index_rows`
        //     - 1 unified `paged_qsa_attention_batch_cuda` (dense + sparse + indexer
        //       scoring + TopK in one primitive, zero host sync)
        let layer = self.pool_layer(i);
        let need_indexer = layout.max_pages * 8 > topk;
        let gqa = if c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        {
            c.num_attention_heads / c.num_key_value_heads
        } else {
            0
        };
        let scale = (c.head_dim as f32).powf(-0.5);
        let cuda_indexer_ok = !need_indexer
            || (c.indexer_n_heads == 4
                && c.indexer_head_dim == 128
                && projections.iq.dtype()? == DType::BFloat16
                && projections.iq.shape_at(2)? > 0);
        if !crate::engine::persistence::compiled_forward_backend_available()
            && super::super::cuda_qwen4_fast_enabled()
        {
            if !layout.any_media
                && layout.page_size == 32
                && layout.max_pages >= 1
                && (1..=16).contains(&num_lanes)
                && (1..=VERIFY_LANE_MAX_TOTAL_ROWS).contains(&total_rows)
                && matches!(
                    c.kv_format,
                    crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
                )
                && c.head_dim == 256
                && ratio == 4
                && (1..=16).contains(&gqa)
                && (1..=512).contains(&topk)
                && scale.is_finite()
                && cuda_indexer_ok
                && (self.yarn.is_none() || self.cuda_yarn_params.is_some())
                && let (Some(slot_mapping), Some(positions_1d)) = (
                    layout.slot_mapping_i32.as_ref(),
                    layout.positions_1d.as_ref(),
                )
            {
                // Upfront-validate BOTH KV and index pools BEFORE mutating any
                // pool via `paged_qk_norm_rope_kv_write_cuda` /
                // `commit_native_fused_write` / `store_index_rows`.
                let pool_arrays = {
                    let adapter = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 batched QSA lost paged cache"))?;
                    let (kp, vp, ks, vs, kv_mode) = adapter
                        .native_fused_write_pool_arrays(layer)
                        .map_err(Error::from_reason)?;
                    let bf16_ok = kv_mode == 2
                        && kp.dtype()? == DType::BFloat16
                        && vp.dtype()? == DType::BFloat16
                        && kp.ndim()? == 4
                        && vp.ndim()? == 4
                        && kp.shape_at(0)? >= 1
                        && kp.shape_at(1)? == kh
                        && kp.shape_at(2)? == 32
                        && kp.shape_at(3)? == 256
                        && vp.shape_at(0)? == kp.shape_at(0)?
                        && vp.shape_at(1)? == kh
                        && vp.shape_at(2)? == 32
                        && vp.shape_at(3)? == 256;
                    let nvfp4_ok = kv_mode == 5
                        && kp.dtype()? == DType::Uint8
                        && vp.dtype()? == DType::Uint8
                        && kp.ndim()? == 4
                        && vp.ndim()? == 4
                        && kp.shape_at(0)? >= 1
                        && kp.shape_at(1)? == kh
                        && kp.shape_at(2)? == 32
                        && kp.shape_at(3)? == 128
                        && vp.shape_at(0)? == kp.shape_at(0)?
                        && vp.shape_at(1)? == kh
                        && vp.shape_at(2)? == 32
                        && vp.shape_at(3)? == 128
                        && ks.dtype()? == DType::Uint8
                        && vs.dtype()? == DType::Uint8
                        && ks.ndim()? == 4
                        && vs.ndim()? == 4
                        && ks.shape_at(0)? == kp.shape_at(0)?
                        && ks.shape_at(1)? == kh
                        && ks.shape_at(2)? == 32
                        && ks.shape_at(3)? == 16
                        && vs.shape_at(0)? == kp.shape_at(0)?
                        && vs.shape_at(1)? == kh
                        && vs.shape_at(2)? == 32
                        && vs.shape_at(3)? == 16;
                    let kv_ok = bf16_ok || nvfp4_ok;
                    let index_ok = if !kv_ok {
                        false
                    } else if need_indexer {
                        match adapter.index_pool_array(layer) {
                            Ok(ip) => {
                                matches!(ip.dtype()?, DType::BFloat16 | DType::Uint8)
                                    && ip.ndim()? == 3
                                    && ip.shape_at(0)? == kp.shape_at(0)?
                                    && ip.shape_at(1)? == 8
                                    && ip.shape_at(2)? == 128
                            }
                            Err(_) => false,
                        }
                    } else {
                        true
                    };
                    (kv_ok && index_ok).then_some((kp, vp, ks, vs, kv_mode))
                };
                if let Some((k_pool, v_pool, k_scale, v_scale, kv_mode)) = pool_arrays {
                    let qg_all = projections
                        .qg
                        .reshape(&[1, total_rows as i64, nh, 2 * hd])?;
                    let k_in = projections.k.reshape(&[1, total_rows as i64, kh, hd])?;
                    let v_in = projections.v.reshape(&[1, total_rows as i64, kh, hd])?;
                    let (qw, kw) = self.qsa_cuda_qk_norm_weights_bf16(i)?;
                    let (inv_freq, mscale) = match self.cuda_yarn_params.clone() {
                        Some((inv, ms)) => (Some(inv), ms),
                        None => (None, 1.0f32),
                    };
                    if let Some((q_all, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
                        crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                            &qg_all,
                            &k_in,
                            &v_in,
                            &qw,
                            &kw,
                            &k_pool,
                            &v_pool,
                            (kv_mode == 5).then_some(&k_scale),
                            (kv_mode == 5).then_some(&v_scale),
                            slot_mapping,
                            positions_1d,
                            inv_freq.as_ref(),
                            c.rms_norm_eps as f32,
                            c.rope_dims(),
                            c.rope_theta() as f32,
                            1.0,
                            mscale,
                            2 * c.head_dim,
                            0.0,
                            None,
                            None,
                        )?
                    {
                        if let Some(adapter) = self.paged.as_mut() {
                            adapter
                                .commit_native_fused_write(
                                    layer,
                                    k_pool_out.clone(),
                                    v_pool_out.clone(),
                                    k_scale_out.clone().unwrap_or(k_scale),
                                    v_scale_out.clone().unwrap_or(v_scale),
                                )
                                .map_err(Error::from_reason)?;
                        }
                        let ik_all = projections.ik.reshape(&[total_rows as i64, id])?;
                        let mut lane_num_blocks: Vec<i32> = Vec::with_capacity(num_lanes);
                        let mut pending_planes: Vec<MxArray> = Vec::new();
                        let mut pending_qsa_tapes: Vec<QsaVerifyTape> =
                            Vec::with_capacity(num_lanes);
                        let mut src_indices_flat: Vec<i32> = Vec::new();
                        let mut block_positions_vals: Vec<i32> = Vec::new();
                        let mut tail_slot_sources: Vec<(usize, usize)> = Vec::new();
                        let mut target_seq_blocks: Vec<(
                            crate::transformer::paged_kv_cache_adapter::SeqId,
                            usize,
                        )> = Vec::new();
                        let mut any_completed = false;
                        let mut can_batch_index = true;
                        let mut offset = 0usize;
                        for (l_idx, lane) in lanes.iter().enumerate() {
                            let r_l = lane.tokens.len();
                            let base = lane.state.history.len();
                            let lo = offset as i64;
                            let hi = (offset + r_l) as i64;
                            let ik_rows = if num_lanes == 1 {
                                ik_all.clone()
                            } else {
                                ik_all.slice_axis(0, lo, hi)?
                            };
                            let pre_index_blocks = lane.state.caches[i].index_blocks;
                            let pre_index_tail = lane.state.caches[i].index_tail.clone();
                            let pre_tail_len = pre_index_tail.len();
                            let completed_l = (pre_tail_len + r_l) / ratio;
                            let cur_blocks = pre_index_blocks + completed_l;
                            if completed_l > 0 {
                                any_completed = true;
                                if pre_tail_len >= ratio {
                                    can_batch_index = false;
                                } else if can_batch_index {
                                    for b in 0..completed_l {
                                        let Some(start_pos) =
                                            (base + b * ratio).checked_sub(pre_tail_len)
                                        else {
                                            can_batch_index = false;
                                            break;
                                        };
                                        let Ok(start_pos_i32) = i32::try_from(start_pos) else {
                                            can_batch_index = false;
                                            break;
                                        };
                                        for k in 0..4 {
                                            let v_idx = b * 4 + k;
                                            if v_idx < pre_tail_len {
                                                let slot_idx = tail_slot_sources.len() as i32;
                                                tail_slot_sources.push((l_idx, v_idx));
                                                src_indices_flat.push(-(slot_idx + 1));
                                            } else {
                                                src_indices_flat
                                                    .push((offset + (v_idx - pre_tail_len)) as i32);
                                            }
                                        }
                                        block_positions_vals.push(start_pos_i32);
                                        target_seq_blocks.push((lane.seq, pre_index_blocks + b));
                                    }
                                }
                            }
                            lane_num_blocks.push(cur_blocks as i32);
                            pending_qsa_tapes.push(QsaVerifyTape {
                                pre_index_blocks,
                                pre_index_tail,
                                ik_rows,
                                flat_fallback: None,
                            });
                            offset += r_l;
                        }
                        if any_completed {
                            let mut batched_stored = false;
                            if can_batch_index
                                && !target_seq_blocks.is_empty()
                                && tail_slot_sources.len() <= 12
                            {
                                let tail_refs: Vec<&MxArray> = tail_slot_sources
                                    .iter()
                                    .map(|&(l_idx, t_idx)| {
                                        &pending_qsa_tapes[l_idx].pre_index_tail[t_idx]
                                    })
                                    .collect();
                                if let Some(plane) = self.cuda_batch_compress_store_index_blocks(
                                    i,
                                    layer,
                                    id,
                                    ratio,
                                    layout,
                                    &ik_all,
                                    &tail_refs,
                                    &src_indices_flat,
                                    &block_positions_vals,
                                    &target_seq_blocks,
                                )? {
                                    pending_planes.push(plane.clone());
                                    self.submit_state(&[&plane], "qwen4::decoder::block")?;
                                    batched_stored = true;
                                }
                            }
                            if !batched_stored {
                                for (lane, tape) in lanes.iter_mut().zip(pending_qsa_tapes.iter()) {
                                    let r_l = lane.tokens.len();
                                    let base = lane.state.history.len();
                                    let mut cur_tail = tape.pre_index_tail.clone();
                                    let mut cur_blocks = tape.pre_index_blocks;
                                    for j in 0..r_l {
                                        let pos = base + j;
                                        cur_tail.push(tape.ik_rows.slice_axis(
                                            0,
                                            j as i64,
                                            j as i64 + 1,
                                        )?);
                                        if cur_tail.len() == ratio {
                                            let raw_rows = MxArray::concatenate_many(
                                                cur_tail.iter().collect(),
                                                Some(0),
                                            )?;
                                            let start_pos = pos + 1 - ratio;
                                            let block = if let Some(fused) = self
                                                .cuda_compress_index_blocks(
                                                    &raw_rows, i, start_pos,
                                                )? {
                                                fused
                                            } else {
                                                let raw = raw_rows
                                                    .astype(DType::Float32)?
                                                    .mean(Some(&[0]), Some(true))?
                                                    .astype(dtype)?;
                                                let raw = self.qsa_norm_ik(&raw, i)?;
                                                self.as_seq_state(
                                                    lane.seq,
                                                    &mut lane.state,
                                                    false,
                                                    |d| d.rope(&raw, start_pos),
                                                )?
                                            };
                                            let adapter = self.paged.as_mut().ok_or_else(|| {
                                                Error::from_reason(
                                                    "Qwen4 batched QSA lost paged cache",
                                                )
                                            })?;
                                            adapter
                                                .activate_request(lane.seq)
                                                .map_err(Error::from_reason)?;
                                            let plane = adapter
                                                .store_index_rows(layer, &block, cur_blocks as u32)
                                                .map_err(Error::from_reason)?;
                                            pending_planes.push(plane.clone());
                                            self.submit_state(&[&plane], "qwen4::decoder::block")?;
                                            cur_blocks += 1;
                                            cur_tail.clear();
                                        }
                                    }
                                }
                            }
                        }
                        let iq_rot = if need_indexer {
                            let iq_4d = projections
                                .iq
                                .reshape(&[1, total_rows as i64, ih, id])?
                                .transpose(Some(&[0, 2, 1, 3]))?;
                            let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
                            Some(self.apply_rotary_explicit(
                                &iq_norm,
                                layout.all_positions.clone(),
                                false,
                            )?)
                        } else {
                            None
                        };
                        // Re-fetch post-write index pool array so MLX graph edges
                        // include any `store_index_rows` writes from this wave.
                        let index_pool = if need_indexer {
                            let adapter = self.paged.as_ref().ok_or_else(|| {
                                Error::from_reason("Qwen4 batched QSA lost paged cache")
                            })?;
                            Some(
                                adapter
                                    .index_pool_array(layer)
                                    .map_err(Error::from_reason)?,
                            )
                        } else {
                            None
                        };
                        let lane_nb_arr = layout.lane_nb_array(&lane_num_blocks)?;
                        let attn_all = crate::kernels::qwen4::paged_qsa_attention_batch_cuda(
                            &q_all,
                            iq_rot.as_ref(),
                            None,
                            &k_pool_out,
                            &v_pool_out,
                            k_scale_out.as_ref(),
                            v_scale_out.as_ref(),
                            index_pool.as_ref(),
                            &layout.block_tables,
                            &layout.row_to_lane,
                            &layout.query_ends,
                            &lane_nb_arr,
                            None,
                            0,
                            scale,
                            topk,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "Qwen4 CUDA paged_qsa_attention_batch_cuda returned None after KV pool write",
                            )
                        })?;
                        let out = math::attention_output(&attn_all, &qg_all)?;
                        if let Some(planes) = &mut self.index_planes {
                            planes.extend(pending_planes);
                        }
                        for (lane, tape) in lanes.iter_mut().zip(pending_qsa_tapes) {
                            if let Some(ticket) = lane.ticket.as_mut() {
                                ticket.qsa_tapes[i] = Some(tape);
                            }
                        }
                        return Ok(out);
                    }
                }
            }
            return self.qsa_verify_lanes_fallback(mixed, projections, lanes, i);
        }

        // 2. Single-dispatch fused Q/K RMSNorm + 1D/mRoPE + head-major Q staging +
        //    slot-indexed paged KV store across ALL T_tot rows (with unfused fallback).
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

            let q_normed = self.qsa_norm_q(&q_pre, i)?;
            let k_normed = self.qsa_norm_k(&k_pre, i)?;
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
            let ik_view = if num_lanes == 1 {
                projections.ik.clone()
            } else {
                projections.ik.slice_axis(1, lo, hi)?
            };
            let ik_rows = if ik_view.ndim()? == 3 && ik_view.shape_at(0)? == 1 {
                ik_view.squeeze(Some(&[0]))?
            } else {
                ik_view.reshape(&[r_l as i64, id])?
            };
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
                let plane = if let Some(written) = self.metal_block_indexer_k_pool_tail_store(
                    i,
                    layer,
                    lane.seq,
                    layout,
                    &ik_rows,
                    &pre_index_tail,
                    pre_index_blocks,
                    total_blocks_new,
                    ratio,
                    &block_positions,
                    lane_media,
                )? {
                    written
                } else {
                    let raw = if tail_len == 0 {
                        ik_rows.clone()
                    } else {
                        let mut parts: Vec<&MxArray> = pre_index_tail.iter().collect();
                        parts.push(&ik_rows);
                        MxArray::concatenate_many(parts, Some(0))?
                    };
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
                        let normed = self.qsa_norm_ik(&means, i)?;
                        self.apply_rotary_explicit(
                            &normed.reshape(&[1, 1, total_blocks_new as i64, id])?,
                            block_positions,
                            lane_media,
                        )?
                        .reshape(&[total_blocks_new as i64, id])?
                    };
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
            } else if sparse_rows
                .windows(2)
                .all(|w| w[1].global_row == w[0].global_row + 1)
            {
                let lo = sparse_rows[0].global_row as i64;
                projections.iq.slice_axis(1, lo, lo + s_count as i64)?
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
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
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
                let owned_r2l;
                let r2l_arr = if s_count == total_rows {
                    &layout.row_to_lane
                } else {
                    let r2l_vals: Vec<i32> =
                        sparse_rows.iter().map(|s| s.lane_idx as i32).collect();
                    owned_r2l = layout.sparse_r2l_array(&r2l_vals)?;
                    &owned_r2l
                };
                let nb_vals: Vec<i32> = sparse_rows.iter().map(|s| s.nb as i32).collect();
                let nb_arr = layout.sparse_nb_array(&nb_vals)?;
                if let Some(sel_all) = crate::kernels::qwen4::metal::paged_indexer_select(
                    &iq_rot_bf16,
                    &plane,
                    &layout.block_tables,
                    r2l_arr,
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
        let dense_arr = layout.dense_mode_array(&dense_mode)?;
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
            layout.dense_selected_zeros(total_rows)?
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
            let iq = if projections.iq.shape_at(2)? == 0 {
                MxArray::zeros(&[1, r_l as i64, 0], Some(projections.iq.dtype()?))?
            } else {
                projections.iq.slice_axis(1, lo, hi)?
            };
            let lane_projs = AttentionProjections {
                qg: projections.qg.slice_axis(1, lo, hi)?,
                k: projections.k.slice_axis(1, lo, hi)?,
                v: projections.v.slice_axis(1, lo, hi)?,
                iq,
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
        if self.ssd_kv.is_some() {
            return self.qsa_lanes_step_layer_ssd_kv(mixed, projections, lanes, i, wave_layout);
        }
        if !self.can_use_paged_qsa_batch(dtype) {
            return Ok(None);
        }
        let c = self.config.clone();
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
                owned_layout = WaveQsaLayout::from_step_lanes(
                    adapter,
                    lanes,
                    Some(&mut self.gather_block_cache.borrow_mut()),
                )?;
                &owned_layout
            }
        };

        let layer = self.pool_layer(i);
        let need_indexer = layout.max_pages * 8 > topk;
        let gqa = if c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        {
            c.num_attention_heads / c.num_key_value_heads
        } else {
            0
        };
        let scale = (c.head_dim as f32).powf(-0.5);
        let cuda_indexer_ok = !need_indexer
            || (c.indexer_n_heads == 4
                && c.indexer_head_dim == 128
                && projections.iq.dtype()? == DType::BFloat16
                && projections.iq.shape_at(2)? > 0);
        if !crate::engine::persistence::compiled_forward_backend_available()
            && super::super::cuda_qwen4_fast_enabled()
        {
            if layout.any_media
                || layout.page_size != 32
                || layout.max_pages == 0
                || !(1..=16).contains(&num_lanes)
                || !matches!(
                    c.kv_format,
                    crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
                )
                || c.head_dim != 256
                || ratio != 4
                || !(1..=16).contains(&gqa)
                || !(1..=512).contains(&topk)
                || !scale.is_finite()
                || !cuda_indexer_ok
                || (self.yarn.is_some() && self.cuda_yarn_params.is_none())
            {
                return Ok(None);
            }
            let (Some(slot_mapping), Some(positions_1d)) = (
                layout.slot_mapping_i32.as_ref(),
                layout.positions_1d.as_ref(),
            ) else {
                return Ok(None);
            };
            // Upfront-validate BOTH KV and index pools BEFORE mutating any pool
            // via `paged_qk_norm_rope_kv_write_cuda` / `commit_native_fused_write`
            // / `store_index_rows`.
            let pool_arrays = {
                let adapter = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost paged cache"))?;
                let (kp, vp, ks, vs, kv_mode) = adapter
                    .native_fused_write_pool_arrays(layer)
                    .map_err(Error::from_reason)?;
                let bf16_ok = kv_mode == 2
                    && kp.dtype()? == DType::BFloat16
                    && vp.dtype()? == DType::BFloat16
                    && kp.ndim()? == 4
                    && vp.ndim()? == 4
                    && kp.shape_at(0)? >= 1
                    && kp.shape_at(1)? == kh
                    && kp.shape_at(2)? == 32
                    && kp.shape_at(3)? == 256
                    && vp.shape_at(0)? == kp.shape_at(0)?
                    && vp.shape_at(1)? == kh
                    && vp.shape_at(2)? == 32
                    && vp.shape_at(3)? == 256;
                let nvfp4_ok = kv_mode == 5
                    && kp.dtype()? == DType::Uint8
                    && vp.dtype()? == DType::Uint8
                    && kp.ndim()? == 4
                    && vp.ndim()? == 4
                    && kp.shape_at(0)? >= 1
                    && kp.shape_at(1)? == kh
                    && kp.shape_at(2)? == 32
                    && kp.shape_at(3)? == 128
                    && vp.shape_at(0)? == kp.shape_at(0)?
                    && vp.shape_at(1)? == kh
                    && vp.shape_at(2)? == 32
                    && vp.shape_at(3)? == 128
                    && ks.dtype()? == DType::Uint8
                    && vs.dtype()? == DType::Uint8
                    && ks.ndim()? == 4
                    && vs.ndim()? == 4
                    && ks.shape_at(0)? == kp.shape_at(0)?
                    && ks.shape_at(1)? == kh
                    && ks.shape_at(2)? == 32
                    && ks.shape_at(3)? == 16
                    && vs.shape_at(0)? == kp.shape_at(0)?
                    && vs.shape_at(1)? == kh
                    && vs.shape_at(2)? == 32
                    && vs.shape_at(3)? == 16;
                let kv_ok = bf16_ok || nvfp4_ok;
                let index_ok = if !kv_ok {
                    false
                } else if need_indexer {
                    match adapter.index_pool_array(layer) {
                        Ok(ip) => {
                            matches!(ip.dtype()?, DType::BFloat16 | DType::Uint8)
                                && ip.ndim()? == 3
                                && ip.shape_at(0)? == kp.shape_at(0)?
                                && ip.shape_at(1)? == 8
                                && ip.shape_at(2)? == 128
                        }
                        Err(_) => false,
                    }
                } else {
                    true
                };
                (kv_ok && index_ok).then_some((kp, vp, ks, vs, kv_mode))
            };
            let Some((k_pool, v_pool, k_scale, v_scale, kv_mode)) = pool_arrays else {
                return Ok(None);
            };
            let qg_all = projections.qg.reshape(&[1, num_lanes as i64, nh, 2 * hd])?;
            let k_in = projections.k.reshape(&[1, num_lanes as i64, kh, hd])?;
            let v_in = projections.v.reshape(&[1, num_lanes as i64, kh, hd])?;
            let (qw, kw) = self.qsa_cuda_qk_norm_weights_bf16(i)?;
            let (inv_freq, mscale) = match self.cuda_yarn_params.clone() {
                Some((inv, ms)) => (Some(inv), ms),
                None => (None, 1.0f32),
            };
            let Some((q_all, k_pool_out, v_pool_out, k_scale_out, v_scale_out)) =
                crate::kernels::qwen4::paged_qk_norm_rope_kv_write_cuda(
                    &qg_all,
                    &k_in,
                    &v_in,
                    &qw,
                    &kw,
                    &k_pool,
                    &v_pool,
                    (kv_mode == 5).then_some(&k_scale),
                    (kv_mode == 5).then_some(&v_scale),
                    slot_mapping,
                    positions_1d,
                    inv_freq.as_ref(),
                    c.rms_norm_eps as f32,
                    c.rope_dims(),
                    c.rope_theta() as f32,
                    1.0,
                    mscale,
                    2 * c.head_dim,
                    0.0,
                    None,
                    None,
                )?
            else {
                return Ok(None);
            };
            if let Some(adapter) = self.paged.as_mut() {
                adapter
                    .commit_native_fused_write(
                        layer,
                        k_pool_out.clone(),
                        v_pool_out.clone(),
                        k_scale_out.clone().unwrap_or(k_scale),
                        v_scale_out.clone().unwrap_or(v_scale),
                    )
                    .map_err(Error::from_reason)?;
            }
            let ik_all = projections.ik.reshape(&[num_lanes as i64, id])?;
            let mut lane_num_blocks: Vec<i32> = Vec::with_capacity(num_lanes);
            let mut next_index_states: Vec<(usize, Vec<MxArray>)> = Vec::with_capacity(num_lanes);
            let mut pending_planes: Vec<MxArray> = Vec::new();
            let mut src_indices_flat: Vec<i32> = Vec::new();
            let mut block_positions_vals: Vec<i32> = Vec::new();
            let mut tail_slot_sources: Vec<(usize, usize)> = Vec::new();
            let mut target_seq_blocks: Vec<(
                crate::transformer::paged_kv_cache_adapter::SeqId,
                usize,
            )> = Vec::new();
            let mut completing_lanes: Vec<usize> = Vec::new();
            let mut can_batch_index = true;
            for (l_idx, lane) in lanes.iter().enumerate() {
                let pos = lane.state.history.len();
                let pre_blocks = lane.state.caches[i].index_blocks;
                let pre_tail_len = lane.state.caches[i].index_tail.len();
                if pre_tail_len + 1 == ratio {
                    completing_lanes.push(l_idx);
                    if can_batch_index {
                        if let Some(start_pos) = (pos + 1).checked_sub(ratio)
                            && let Ok(start_pos_i32) = i32::try_from(start_pos)
                        {
                            for t_idx in 0..pre_tail_len {
                                let slot_idx = tail_slot_sources.len() as i32;
                                tail_slot_sources.push((l_idx, t_idx));
                                src_indices_flat.push(-(slot_idx + 1));
                            }
                            src_indices_flat.push(l_idx as i32);
                            block_positions_vals.push(start_pos_i32);
                            target_seq_blocks.push((lane.seq, pre_blocks));
                        } else {
                            can_batch_index = false;
                        }
                    }
                    lane_num_blocks.push((pre_blocks + 1) as i32);
                    next_index_states.push((pre_blocks + 1, Vec::new()));
                } else {
                    let lo = l_idx as i64;
                    let ik = ik_all.slice_axis(0, lo, lo + 1)?;
                    let mut cur_tail = lane.state.caches[i].index_tail.clone();
                    cur_tail.push(ik);
                    lane_num_blocks.push(pre_blocks as i32);
                    next_index_states.push((pre_blocks, cur_tail));
                }
            }
            if !completing_lanes.is_empty() {
                let mut batched_stored = false;
                if can_batch_index && !target_seq_blocks.is_empty() && tail_slot_sources.len() <= 12
                {
                    let tail_refs: Vec<&MxArray> = tail_slot_sources
                        .iter()
                        .map(|&(l_idx, t_idx)| &lanes[l_idx].state.caches[i].index_tail[t_idx])
                        .collect();
                    if let Some(plane) = self.cuda_batch_compress_store_index_blocks(
                        i,
                        layer,
                        id,
                        ratio,
                        layout,
                        &ik_all,
                        &tail_refs,
                        &src_indices_flat,
                        &block_positions_vals,
                        &target_seq_blocks,
                    )? {
                        pending_planes.push(plane.clone());
                        self.submit_state(&[&plane], "qwen4::decoder::block")?;
                        batched_stored = true;
                    }
                }
                if !batched_stored {
                    for l_idx in completing_lanes {
                        let lane = &mut lanes[l_idx];
                        let pos = lane.state.history.len();
                        let lo = l_idx as i64;
                        let ik = ik_all.slice_axis(0, lo, lo + 1)?;
                        let cur_blocks = lane.state.caches[i].index_blocks;
                        let mut cur_tail = lane.state.caches[i].index_tail.clone();
                        cur_tail.push(ik);
                        let raw_rows =
                            MxArray::concatenate_many(cur_tail.iter().collect(), Some(0))?;
                        let start_pos = pos + 1 - ratio;
                        let block = if let Some(fused) =
                            self.cuda_compress_index_blocks(&raw_rows, i, start_pos)?
                        {
                            fused
                        } else {
                            let raw = raw_rows
                                .astype(DType::Float32)?
                                .mean(Some(&[0]), Some(true))?
                                .astype(dtype)?;
                            let raw = self.qsa_norm_ik(&raw, i)?;
                            self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                                d.rope(&raw, start_pos)
                            })?
                        };
                        let adapter = self.paged.as_mut().ok_or_else(|| {
                            Error::from_reason("Qwen4 lanes_step QSA lost paged cache")
                        })?;
                        adapter
                            .activate_request(lane.seq)
                            .map_err(Error::from_reason)?;
                        let plane = adapter
                            .store_index_rows(layer, &block, cur_blocks as u32)
                            .map_err(Error::from_reason)?;
                        pending_planes.push(plane.clone());
                        self.submit_state(&[&plane], "qwen4::decoder::block")?;
                    }
                }
            }
            let iq_rot = if need_indexer {
                let iq_4d = projections
                    .iq
                    .reshape(&[1, num_lanes as i64, ih, id])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
                Some(self.apply_rotary_explicit(&iq_norm, layout.all_positions.clone(), false)?)
            } else {
                None
            };
            // Re-fetch post-write index pool array so MLX graph edges include
            // any `store_index_rows` writes from this step.
            let index_pool = if need_indexer {
                let adapter = self
                    .paged
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost paged cache"))?;
                Some(
                    adapter
                        .index_pool_array(layer)
                        .map_err(Error::from_reason)?,
                )
            } else {
                None
            };
            let lane_nb_arr = layout.lane_nb_array(&lane_num_blocks)?;
            let attn_all = crate::kernels::qwen4::paged_qsa_attention_batch_cuda(
                &q_all,
                iq_rot.as_ref(),
                None,
                &k_pool_out,
                &v_pool_out,
                k_scale_out.as_ref(),
                v_scale_out.as_ref(),
                index_pool.as_ref(),
                &layout.block_tables,
                &layout.row_to_lane,
                &layout.query_ends,
                &lane_nb_arr,
                None,
                0,
                scale,
                topk,
            )?
            .ok_or_else(|| {
                Error::from_reason(
                    "Qwen4 CUDA paged_qsa_attention_batch_cuda(step) returned None after KV pool write",
                )
            })?;
            let out = math::attention_output(&attn_all, &qg_all)?;
            if let Some(planes) = &mut self.index_planes {
                planes.extend(pending_planes);
            }
            for (lane, (next_blocks, next_tail)) in lanes.iter_mut().zip(next_index_states) {
                lane.state.caches[i].index_blocks = next_blocks;
                lane.state.caches[i].index_tail = next_tail;
            }
            return Ok(Some(out));
        }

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

            let q_normed = self.qsa_norm_q(&q_pre, i)?;
            let k_normed = self.qsa_norm_k(&k_pre, i)?;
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
            let ik_view = projections.ik.slice_axis(1, lo, hi)?;
            let ik = if ik_view.ndim()? == 3 && ik_view.shape_at(0)? == 1 {
                ik_view.squeeze(Some(&[0]))?
            } else {
                ik_view.reshape(&[1, id])?
            };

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
            let pre_tail_len = lane.state.caches[i].index_tail.len();
            let cur_tail = if pre_tail_len + 1 == ratio {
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
                let plane = if let Some(written) = self.metal_block_indexer_k_pool_tail_store(
                    i,
                    layer,
                    lane.seq,
                    layout,
                    &ik,
                    &lane.state.caches[i].index_tail,
                    cur_blocks,
                    1,
                    ratio,
                    &[p3],
                    lane_media,
                )? {
                    written
                } else {
                    let tail_cat = {
                        let mut parts: Vec<&MxArray> = Vec::with_capacity(ratio);
                        parts.extend(lane.state.caches[i].index_tail.iter());
                        parts.push(&ik);
                        MxArray::concatenate_many(parts, Some(0))?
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
                        let raw = self.qsa_norm_ik(&raw, i)?;
                        self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                            d.rope(&raw, block_pos)
                        })?
                    };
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
                Vec::new()
            } else {
                let mut next_tail = lane.state.caches[i].index_tail.clone();
                next_tail.push(ik);
                next_tail
            };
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
            } else if sparse_lanes.windows(2).all(|w| w[1].0 == w[0].0 + 1) {
                let lo = sparse_lanes[0].0 as i64;
                projections.iq.slice_axis(1, lo, lo + s_count as i64)?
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
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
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
                let owned_r2l;
                let r2l_arr = if s_count == num_lanes {
                    &layout.row_to_lane
                } else {
                    let r2l_vals: Vec<i32> =
                        sparse_lanes.iter().map(|&(l, _, _)| l as i32).collect();
                    owned_r2l = layout.sparse_r2l_array(&r2l_vals)?;
                    &owned_r2l
                };
                let nb_vals: Vec<i32> = sparse_lanes.iter().map(|&(_, nb, _)| nb as i32).collect();
                let nb_arr = layout.sparse_nb_array(&nb_vals)?;
                if let Some(sel_all) = crate::kernels::qwen4::metal::paged_indexer_select(
                    &iq_rot_bf16,
                    &plane,
                    &layout.block_tables,
                    r2l_arr,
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

        let dense_arr = layout.dense_mode_array(&dense_mode)?;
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
            layout.dense_selected_zeros(num_lanes)?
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

    /// Multi-lane autoregressive decode QSA layer backed by shared-LRU
    /// [`super::super::ssd_kv::SsdKvPool`]:
    /// 1. `prepare_write_batch` pins all lanes' write slots together.
    /// 2. ONE `metal_qsa_qkv_prep_store_indexed` writes directly into `SsdKvPlanes`.
    /// 3. Per-lane index tail compression via `metal_block_indexer_k_pool_tail_store`
    ///    (supporting both BF16 and FP8 `uint8` planes).
    /// 4. Batched 2D `resident_bits` dual selection (`paged_indexer_select_dual_with_bonus`)
    ///    when prefetched (zero mid-pass GPU sync), or batched `paged_indexer_select`
    ///    + ONE `ensure_blocks_resident_batch` fault on cold misses.
    /// 5. ONE `paged_qsa_attention_gated_batch` (`page_size = 4`) across all lanes,
    ///    followed by `record_kv_reader` + `unpin_layer`.
    #[allow(clippy::too_many_arguments)]
    fn qsa_lanes_step_layer_ssd_kv(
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
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let page_size = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let num_lanes = lanes.len();
        let layer = self.pool_layer(i);
        let layer_idx = layer as usize;
        let scale = (c.head_dim as f32).powf(-0.5);

        let owned_layout;
        let layout = match wave_layout {
            Some(l) => l,
            None => {
                let ssd_kv = self
                    .ssd_kv
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA missing SSD KV"))?;
                owned_layout = WaveQsaLayout::from_ssd_kv_step_lanes(ssd_kv, lanes)?;
                &owned_layout
            }
        };

        let seq_ids: Vec<u32> = lanes.iter().map(|l| l.seq).collect();
        let lane_writes: Vec<(u32, usize, usize)> = lanes
            .iter()
            .map(|l| (l.seq, l.state.history.len(), 1))
            .collect();
        let slot_vec: Vec<i32> = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA missing SSD KV"))?;
            let prepared = ssd_kv.prepare_write_batch(layer_idx, &lane_writes)?;
            let mut slots = Vec::with_capacity(num_lanes);
            for pw in prepared {
                slots.extend_from_slice(&pw.slot_mapping);
            }
            slots
        };
        let slot_mapping = MxArray::from_int32(&slot_vec, &[num_lanes as i64])?;
        let q_all = self
            .metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &slot_mapping,
                &layout.all_positions,
                layout.any_media,
                layout.positions_1d.as_ref(),
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason(
                    "Qwen4 SSD KV lanes_step: Metal sparse_qsa_qkv_prep_store_indexed unavailable",
                )
            })?;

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
            let ik_view = projections.ik.slice_axis(1, lo, hi)?;
            let ik = if ik_view.ndim()? == 3 && ik_view.shape_at(0)? == 1 {
                ik_view.squeeze(Some(&[0]))?
            } else {
                ik_view.reshape(&[1, id])?
            };

            let mut cur_blocks = lane.state.caches[i].index_blocks;
            let pre_tail_len = lane.state.caches[i].index_tail.len();
            let cur_tail = if pre_tail_len + 1 == ratio {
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
                let plane = if let Some(written) = self.metal_block_indexer_k_pool_tail_store(
                    i,
                    layer,
                    lane.seq,
                    layout,
                    &ik,
                    &lane.state.caches[i].index_tail,
                    cur_blocks,
                    1,
                    ratio,
                    &[p3],
                    lane_media,
                )? {
                    written
                } else {
                    let tail_cat = {
                        let mut parts: Vec<&MxArray> = Vec::with_capacity(ratio);
                        parts.extend(lane.state.caches[i].index_tail.iter());
                        parts.push(&ik);
                        MxArray::concatenate_many(parts, Some(0))?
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
                        let raw = self.qsa_norm_ik(&raw, i)?;
                        self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                            d.rope(&raw, block_pos)
                        })?
                    };
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?;
                    ssd_kv.store_index_rows_seq(lane.seq, layer_idx, &block, cur_blocks as u32)?
                };
                cur_blocks += 1;
                pending_planes.push(plane.clone());
                if !defer_planes {
                    self.submit_state(&[&plane], "qwen4::decoder::block")?;
                }
                Vec::new()
            } else {
                let mut next_tail = lane.state.caches[i].index_tail.clone();
                next_tail.push(ik);
                next_tail
            };
            next_index_states.push((cur_blocks, cur_tail));
        }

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
        let all_sparse = sparse_lanes.len() == num_lanes;
        let any_cold = self.ssd_kv.as_ref().is_some_and(|pool| {
            seq_ids
                .iter()
                .any(|&s| pool.seq_has_cold_blocks(s, layer_idx))
        });
        let prefetch_enabled = self.ssd_kv_prefetch_enabled();
        let layer_ready = self.ssd_kv_prefetch.layer_ready == Some(layer_idx);
        let dense_arr = layout.dense_mode_array(&dense_mode)?;

        let dispatch_attn = |q_in: &MxArray,
                             qg_in: &MxArray,
                             n_rows: usize,
                             kp: &MxArray,
                             vp: &MxArray,
                             ks: &MxArray,
                             vs: &MxArray,
                             bt: &MxArray,
                             bt_logical_cols: usize,
                             r2l_in: &MxArray,
                             qends_in: &MxArray,
                             sel_in: &MxArray,
                             dense_in: &MxArray|
         -> Result<MxArray> {
            if let Some(gated) =
                crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch_with_logical_pages(
                    q_in,
                    kp,
                    vp,
                    ks,
                    vs,
                    bt,
                    r2l_in,
                    qends_in,
                    sel_in,
                    dense_in,
                    scale,
                    page_size,
                    ratio,
                    qg_in,
                    crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                    bt_logical_cols,
                )?
            {
                return Ok(gated);
            }
            if let Some(attn) =
                crate::kernels::qwen4::metal::paged_qsa_attention_batch_with_logical_pages(
                    q_in,
                    kp,
                    vp,
                    ks,
                    vs,
                    bt,
                    r2l_in,
                    qends_in,
                    sel_in,
                    dense_in,
                    scale,
                    page_size,
                    ratio,
                    bt_logical_cols,
                )?
            {
                let qg_4d = qg_in.reshape(&[1, n_rows as i64, nh, 2 * hd])?;
                return math::attention_output(&attn, &qg_4d);
            }
            Err(Error::from_reason(
                "Qwen4 SSD KV lanes_step: Metal paged_qsa_attention_batch unavailable",
            ))
        };

        // Precompute `iq_rot_bf16` once for all sparse lanes.
        let iq_rot_bf16_opt = if !sparse_lanes.is_empty() {
            let s_count = sparse_lanes.len();
            let iq_cat = if s_count == num_lanes {
                projections.iq.clone()
            } else if sparse_lanes.windows(2).all(|w| w[1].0 == w[0].0 + 1) {
                let lo = sparse_lanes[0].0 as i64;
                projections.iq.slice_axis(1, lo, lo + s_count as i64)?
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
            let iq_rot = if let Some(q_prep) = self.metal_block_indexer_q_prep_explicit(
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
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
                self.apply_rotary_explicit(&iq_norm, sparse_pos, any_sparse_media)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[s_count as i64, ih, id])?
            };
            Some(iq_rot)
        } else {
            None
        };

        // Fast zero-mid-sync dual-selection path when prefetched and all lanes sparse.
        if any_cold
            && all_sparse
            && prefetch_enabled
            && layer_ready
            && dtype == DType::BFloat16
            && c.indexer_n_heads == 4
            && c.indexer_head_dim == 128
            && let Some(iq_rot_bf16) = iq_rot_bf16_opt.as_ref()
        {
            let nb_vals: Vec<i32> = sparse_lanes.iter().map(|&(_, nb, _)| nb as i32).collect();
            let nb_arr = layout.sparse_nb_array(&nb_vals)?;
            let (plane, res_bits, residency_bonus) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?;
                let plane = ssd_kv.index_pool_array(layer_idx)?;
                let res_bits = ssd_kv.build_lanes_resident_bits(layer_idx, &seq_ids)?;
                let bonus = ssd_kv.layer_cache_bonus(layer_idx);
                (plane, res_bits, bonus)
            };
            let dual = match crate::kernels::qwen4::metal::paged_indexer_select_dual_with_bonus(
                iq_rot_bf16,
                &plane,
                &layout.block_tables,
                &layout.row_to_lane,
                &nb_arr,
                &res_bits,
                topk,
                max_nb_all,
                residency_bonus,
            )? {
                Some(pair) => Some(pair),
                None if residency_bonus > 0.0 => {
                    crate::kernels::qwen4::metal::paged_indexer_select_dual(
                        iq_rot_bf16,
                        &plane,
                        &layout.block_tables,
                        &layout.row_to_lane,
                        &nb_arr,
                        &res_bits,
                        topk,
                        max_nb_all,
                    )?
                }
                None => None,
            };
            if let Some((sel_res, sel_next)) = dual {
                for (l_idx, &seq_id) in seq_ids.iter().enumerate() {
                    let row = sel_next.slice_axis(0, l_idx as i64, l_idx as i64 + 1)?;
                    self.set_step_ahead_ids_for(seq_id, layer_idx, row);
                }
                let (kv_bt, bt_logical_cols, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?;
                    let (bt, logical_cols) =
                        ssd_kv.lanes_kv_block_table_shared(layer_idx, &seq_ids)?;
                    let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                    (bt, logical_cols, kp, vp, ks, vs)
                };
                let out = dispatch_attn(
                    &q_all,
                    &projections.qg,
                    num_lanes,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &kv_bt,
                    bt_logical_cols,
                    &layout.row_to_lane,
                    &layout.query_ends,
                    &sel_res,
                    &dense_arr,
                )?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &out);
                    ssd_kv.unpin_layer(layer_idx);
                }
                if let Some(planes) = &mut self.index_planes {
                    planes.extend(pending_planes);
                }
                for (lane, (next_blocks, next_tail)) in lanes.iter_mut().zip(next_index_states) {
                    lane.state.caches[i].index_blocks = next_blocks;
                    lane.state.caches[i].index_tail = next_tail;
                }
                return Ok(Some(out));
            }
        }

        // Standard / on-demand selection path.
        let mut selected_blocks_fast: Option<MxArray> = None;
        if let Some(iq_rot_bf16) = iq_rot_bf16_opt.as_ref() {
            let s_count = sparse_lanes.len();
            let mut used_fused = false;
            if dtype == DType::BFloat16
                && c.indexer_n_heads == 4
                && c.indexer_head_dim == 128
                && let Some(plane) = self
                    .ssd_kv
                    .as_mut()
                    .and_then(|p| p.index_pool_array(layer_idx).ok())
            {
                let owned_r2l;
                let r2l_arr = if s_count == num_lanes {
                    &layout.row_to_lane
                } else {
                    let r2l_vals: Vec<i32> =
                        sparse_lanes.iter().map(|&(l, _, _)| l as i32).collect();
                    owned_r2l = layout.sparse_r2l_array(&r2l_vals)?;
                    &owned_r2l
                };
                let nb_vals: Vec<i32> = sparse_lanes.iter().map(|&(_, nb, _)| nb as i32).collect();
                let nb_arr = layout.sparse_nb_array(&nb_vals)?;
                if let Some(sel_all) = crate::kernels::qwen4::metal::paged_indexer_select(
                    iq_rot_bf16,
                    &plane,
                    &layout.block_tables,
                    r2l_arr,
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
                    let index_keys =
                        self.ssd_kv_index_rows_for_seq(layer_idx, lanes[l_idx].seq, nb)?;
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
            layout.dense_selected_zeros(num_lanes)?
        };

        let out = if !any_cold {
            let (kv_bt, bt_logical_cols, kp, vp, ks, vs) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?;
                let (bt, logical_cols) = ssd_kv.lanes_kv_block_table_shared(layer_idx, &seq_ids)?;
                let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                (bt, logical_cols, kp, vp, ks, vs)
            };
            let gated = dispatch_attn(
                &q_all,
                &projections.qg,
                num_lanes,
                &kp,
                &vp,
                &ks,
                &vs,
                &kv_bt,
                bt_logical_cols,
                &layout.row_to_lane,
                &layout.query_ends,
                &selected_blocks,
                &dense_arr,
            )?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            gated
        } else {
            let sel_vals = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?;
                if any_sparse {
                    ssd_kv.eval_with_layer_sync(layer_idx, &[&selected_blocks])?;
                    Some(selected_blocks.to_int32()?)
                } else {
                    ssd_kv.sync_layer_before_cpu_touch(layer_idx)?;
                    None
                }
            };
            let mut lane_needed: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
            let mut total_needed = 0usize;
            for (l_idx, lane) in lanes.iter().enumerate() {
                let pos = lane.state.history.len();
                let total_b = (pos + 1).div_ceil(page_size);
                let mut blocks: Vec<u32> = Vec::new();
                if dense_mode[l_idx] != 0 {
                    blocks.extend(0..total_b as u32);
                } else if let Some(ref vals) = sel_vals {
                    let slice = &vals[l_idx * topk..(l_idx + 1) * topk];
                    for &b in slice {
                        if b >= 0 && (b as usize) < total_b {
                            blocks.push(b as u32);
                        }
                    }
                    blocks.push((pos / page_size) as u32);
                    blocks.sort_unstable();
                    blocks.dedup();
                }
                total_needed = total_needed.saturating_add(blocks.len());
                lane_needed.push(blocks);
            }
            let hot_slots = self
                .ssd_kv
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?
                .hot_slots() as usize;

            if total_needed <= hot_slots {
                let reqs: Vec<(u32, &[u32])> = seq_ids
                    .iter()
                    .zip(lane_needed.iter())
                    .map(|(&s, v)| (s, v.as_slice()))
                    .collect();
                let (kv_bt, bt_logical_cols, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 lanes_step QSA lost SSD KV"))?;
                    let _ = ssd_kv.ensure_blocks_resident_batch(layer_idx, &reqs)?;
                    let (bt, logical_cols) =
                        ssd_kv.lanes_kv_block_table_shared(layer_idx, &seq_ids)?;
                    let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                    (bt, logical_cols, kp, vp, ks, vs)
                };
                let gated = dispatch_attn(
                    &q_all,
                    &projections.qg,
                    num_lanes,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &kv_bt,
                    bt_logical_cols,
                    &layout.row_to_lane,
                    &layout.query_ends,
                    &selected_blocks,
                    &dense_arr,
                )?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &gated);
                    ssd_kv.unpin_layer(layer_idx);
                }
                gated
            } else {
                // Defensive per-lane fallback when combined blocks exceed `hot_slots`
                // (e.g., tight synthetic `hot_slots` test).
                let r2l_1 = MxArray::from_int32(&[0], &[1])?;
                let mut lane_outs = Vec::with_capacity(num_lanes);
                for (l_idx, (&seq_id, blocks)) in seq_ids.iter().zip(lane_needed.iter()).enumerate()
                {
                    let (kv_bt, kp, vp, ks, vs) = {
                        let ssd_kv = self.ssd_kv.as_mut().ok_or_else(|| {
                            Error::from_reason("Qwen4 lanes_step QSA lost SSD KV")
                        })?;
                        let _ = ssd_kv.ensure_blocks_resident_batch(
                            layer_idx,
                            &[(seq_id, blocks.as_slice())],
                        )?;
                        let bt = ssd_kv.build_lanes_kv_block_table(layer_idx, &[seq_id])?;
                        let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                        (bt, kp, vp, ks, vs)
                    };
                    let li = l_idx as i64;
                    let q_l = q_all.slice_axis(2, li, li + 1)?;
                    let qg_l = projections.qg.slice_axis(1, li, li + 1)?;
                    let qends_l = layout.query_ends.slice_axis(0, li, li + 1)?;
                    let sel_l = selected_blocks.slice_axis(0, li, li + 1)?;
                    let dense_l = dense_arr.slice_axis(0, li, li + 1)?;
                    let out_l = dispatch_attn(
                        &q_l, &qg_l, 1, &kp, &vp, &ks, &vs, &kv_bt, 0, &r2l_1, &qends_l, &sel_l,
                        &dense_l,
                    )?;
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.record_kv_reader(layer_idx, &out_l);
                    }
                    lane_outs.push(out_l);
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                MxArray::concatenate_many(lane_outs.iter().collect(), Some(1))?
            }
        };

        // Step-0 bootstrap for multi-lane step-ahead prefetch.
        if prefetch_enabled && any_cold && all_sparse {
            for (l_idx, &seq_id) in seq_ids.iter().enumerate() {
                let row = selected_blocks.slice_axis(0, l_idx as i64, l_idx as i64 + 1)?;
                self.set_step_ahead_ids_for(seq_id, layer_idx, row);
            }
        }

        if let Some(planes) = &mut self.index_planes {
            planes.extend(pending_planes);
        }
        for (lane, (next_blocks, next_tail)) in lanes.iter_mut().zip(next_index_states) {
            lane.state.caches[i].index_blocks = next_blocks;
            lane.state.caches[i].index_tail = next_tail;
        }
        Ok(Some(out))
    }

    /// Multi-lane linear speculative verification QSA layer backed by shared-LRU
    /// [`super::super::ssd_kv::SsdKvPool`]: preserves zero-clone `VerifyLaneTicket`
    /// semantics while running ONE batched KV write, ONE batched 2D `resident_bits`
    /// dual selection (or batched `ensure_blocks_resident_batch`), and ONE
    /// `paged_qsa_attention_gated_batch` (`page_size = 4`) across all lanes.
    #[allow(clippy::too_many_arguments)]
    fn qsa_verify_lanes_layer_ssd_kv(
        &mut self,
        mixed: &MxArray,
        projections: &AttentionProjections,
        lanes: &mut [VerifyLane],
        i: usize,
        wave_layout: Option<&WaveQsaLayout>,
    ) -> Result<MxArray> {
        let dtype = mixed.dtype()?;
        let c = self.config.clone();
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let ratio = c.indexer_compress_ratio;
        let topk = c.indexer_budget / ratio;
        let page_size = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        let num_lanes = lanes.len();
        let layer = self.pool_layer(i);
        let layer_idx = layer as usize;
        let scale = (c.head_dim as f32).powf(-0.5);

        let owned_layout;
        let layout = match wave_layout {
            Some(l) => l,
            None => {
                let ssd_kv = self
                    .ssd_kv
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA missing SSD KV"))?;
                owned_layout = WaveQsaLayout::from_ssd_kv_verify_lanes(ssd_kv, lanes)?;
                &owned_layout
            }
        };

        let seq_ids: Vec<u32> = lanes.iter().map(|l| l.seq).collect();
        let lane_writes: Vec<(u32, usize, usize)> = lanes
            .iter()
            .map(|l| (l.seq, l.state.history.len(), l.tokens.len()))
            .collect();
        let slot_vec: Vec<i32> = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA missing SSD KV"))?;
            let prepared = ssd_kv.prepare_write_batch(layer_idx, &lane_writes)?;
            let mut slots = Vec::with_capacity(total_rows);
            for pw in prepared {
                slots.extend_from_slice(&pw.slot_mapping);
            }
            slots
        };
        let slot_mapping = MxArray::from_int32(&slot_vec, &[total_rows as i64])?;
        let q_all = self
            .metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &slot_mapping,
                &layout.all_positions,
                layout.any_media,
                layout.positions_1d.as_ref(),
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason(
                    "Qwen4 SSD KV verify_lanes: Metal sparse_qsa_qkv_prep_store_indexed unavailable",
                )
            })?;

        let ik_all = projections.ik.reshape(&[total_rows as i64, id])?;
        let mut dense_mode = vec![1i32; total_rows];
        let mut per_row_selected: Vec<Option<MxArray>> = (0..total_rows).map(|_| None).collect();
        let mut any_sparse = false;
        let mut pending_planes: Vec<MxArray> = Vec::new();
        let mut pending_qsa_tapes: Vec<QsaVerifyTape> = Vec::with_capacity(num_lanes);
        let defer_planes = self.index_planes.is_some();
        let mut lane_nb_after_row: Vec<(usize, usize, Vec<usize>, bool)> =
            Vec::with_capacity(num_lanes);
        let mut offset = 0usize;

        for lane in lanes.iter() {
            let r_l = lane.tokens.len();
            let base = lane.state.history.len();
            let lo = offset as i64;
            let hi = (offset + r_l) as i64;
            let ik_rows = if num_lanes == 1 {
                ik_all.clone()
            } else {
                ik_all.slice_axis(0, lo, hi)?
            };
            let pre_index_blocks = lane.state.caches[i].index_blocks;
            let pre_index_tail = lane.state.caches[i].index_tail.clone();
            let tail_len = pre_index_tail.len();
            let total_blocks_new = (tail_len + r_l) / ratio;
            let lane_media = !lane.state.positions.is_empty() || lane.state.rope_delta != 0;
            let nb_after_row: Vec<usize> = (0..r_l)
                .map(|j| pre_index_blocks + (tail_len + j + 1) / ratio)
                .collect();
            if total_blocks_new > 0 {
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
                let plane = if let Some(written) = self.metal_block_indexer_k_pool_tail_store(
                    i,
                    layer,
                    lane.seq,
                    layout,
                    &ik_rows,
                    &pre_index_tail,
                    pre_index_blocks,
                    total_blocks_new,
                    ratio,
                    &block_positions,
                    lane_media,
                )? {
                    written
                } else {
                    let raw = if tail_len == 0 {
                        ik_rows.clone()
                    } else {
                        let mut parts: Vec<&MxArray> = pre_index_tail.iter().collect();
                        parts.push(&ik_rows);
                        MxArray::concatenate_many(parts, Some(0))?
                    };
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
                        let normed = self.qsa_norm_ik(&means, i)?;
                        self.apply_rotary_explicit(
                            &normed.reshape(&[1, 1, total_blocks_new as i64, id])?,
                            block_positions,
                            lane_media,
                        )?
                        .reshape(&[total_blocks_new as i64, id])?
                    };
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?;
                    ssd_kv.store_index_rows_seq(
                        lane.seq,
                        layer_idx,
                        &blocks_all,
                        pre_index_blocks as u32,
                    )?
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

        struct SsdSparseRowInfo {
            lane_idx: usize,
            global_row: usize,
            nb: usize,
            pos: [i64; 3],
        }
        let mut sparse_rows: Vec<SsdSparseRowInfo> = Vec::new();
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
                    sparse_rows.push(SsdSparseRowInfo {
                        lane_idx: l_idx,
                        global_row: r,
                        nb,
                        pos,
                    });
                }
            }
        }
        let all_sparse = sparse_rows.len() == total_rows;
        let any_cold = self.ssd_kv.as_ref().is_some_and(|pool| {
            seq_ids
                .iter()
                .any(|&s| pool.seq_has_cold_blocks(s, layer_idx))
        });
        let prefetch_enabled = self.ssd_kv_prefetch_enabled();
        let layer_ready = self.ssd_kv_prefetch.layer_ready == Some(layer_idx);
        let dense_arr = layout.dense_mode_array(&dense_mode)?;

        let dispatch_attn = |q_in: &MxArray,
                             qg_in: &MxArray,
                             n_rows: usize,
                             kp: &MxArray,
                             vp: &MxArray,
                             ks: &MxArray,
                             vs: &MxArray,
                             bt: &MxArray,
                             bt_logical_cols: usize,
                             r2l_in: &MxArray,
                             qends_in: &MxArray,
                             sel_in: &MxArray,
                             dense_in: &MxArray|
         -> Result<MxArray> {
            if let Some(gated) =
                crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch_with_logical_pages(
                    q_in,
                    kp,
                    vp,
                    ks,
                    vs,
                    bt,
                    r2l_in,
                    qends_in,
                    sel_in,
                    dense_in,
                    scale,
                    page_size,
                    ratio,
                    qg_in,
                    crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                    bt_logical_cols,
                )?
            {
                return Ok(gated);
            }
            if let Some(attn) =
                crate::kernels::qwen4::metal::paged_qsa_attention_batch_with_logical_pages(
                    q_in,
                    kp,
                    vp,
                    ks,
                    vs,
                    bt,
                    r2l_in,
                    qends_in,
                    sel_in,
                    dense_in,
                    scale,
                    page_size,
                    ratio,
                    bt_logical_cols,
                )?
            {
                let qg_4d = qg_in.reshape(&[1, n_rows as i64, nh, 2 * hd])?;
                return math::attention_output(&attn, &qg_4d);
            }
            Err(Error::from_reason(
                "Qwen4 SSD KV verify_lanes: Metal paged_qsa_attention_batch unavailable",
            ))
        };

        let iq_rot_bf16_opt = if !sparse_rows.is_empty() {
            let s_count = sparse_rows.len();
            let iq_cat = if s_count == total_rows {
                projections.iq.clone()
            } else if sparse_rows
                .windows(2)
                .all(|w| w[1].global_row == w[0].global_row + 1)
            {
                let lo = sparse_rows[0].global_row as i64;
                projections.iq.slice_axis(1, lo, lo + s_count as i64)?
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
            let iq_rot = if let Some(q_prep) = self.metal_block_indexer_q_prep_explicit(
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
                let iq_norm = self.qsa_norm_iq(&iq_4d, i)?;
                self.apply_rotary_explicit(&iq_norm, sparse_pos, any_sparse_media)?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&[s_count as i64, ih, id])?
            };
            Some(iq_rot)
        } else {
            None
        };

        // Fast zero-mid-sync dual-selection path when prefetched and all rows sparse.
        if any_cold
            && all_sparse
            && prefetch_enabled
            && layer_ready
            && dtype == DType::BFloat16
            && c.indexer_n_heads == 4
            && c.indexer_head_dim == 128
            && let Some(iq_rot_bf16) = iq_rot_bf16_opt.as_ref()
        {
            let nb_vals: Vec<i32> = sparse_rows.iter().map(|s| s.nb as i32).collect();
            let nb_arr = layout.sparse_nb_array(&nb_vals)?;
            let (plane, res_bits, residency_bonus) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?;
                let plane = ssd_kv.index_pool_array(layer_idx)?;
                let mut rb = ssd_kv.build_lanes_resident_bits(layer_idx, &seq_ids)?;
                if num_lanes == 1 {
                    rb = rb.reshape(&[-1])?;
                }
                let bonus = ssd_kv.layer_cache_bonus(layer_idx);
                (plane, rb, bonus)
            };
            let dual = match crate::kernels::qwen4::metal::paged_indexer_select_dual_with_bonus(
                iq_rot_bf16,
                &plane,
                &layout.block_tables,
                &layout.row_to_lane,
                &nb_arr,
                &res_bits,
                topk,
                max_nb_all,
                residency_bonus,
            )? {
                Some(pair) => Some(pair),
                None if residency_bonus > 0.0 => {
                    crate::kernels::qwen4::metal::paged_indexer_select_dual(
                        iq_rot_bf16,
                        &plane,
                        &layout.block_tables,
                        &layout.row_to_lane,
                        &nb_arr,
                        &res_bits,
                        topk,
                        max_nb_all,
                    )?
                }
                None => None,
            };
            if let Some((sel_res, sel_next)) = dual {
                let mut row_off = 0i64;
                for lane in lanes.iter() {
                    let r_l = lane.tokens.len() as i64;
                    let slice = if num_lanes == 1 {
                        sel_next.clone()
                    } else {
                        sel_next.slice_axis(0, row_off, row_off + r_l)?
                    };
                    self.set_step_ahead_ids_for(lane.seq, layer_idx, slice);
                    row_off += r_l;
                }
                let (kv_bt, bt_logical_cols, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?;
                    let (bt, logical_cols) =
                        ssd_kv.lanes_kv_block_table_shared(layer_idx, &seq_ids)?;
                    let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                    (bt, logical_cols, kp, vp, ks, vs)
                };
                let out = dispatch_attn(
                    &q_all,
                    &projections.qg,
                    total_rows,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &kv_bt,
                    bt_logical_cols,
                    &layout.row_to_lane,
                    &layout.query_ends,
                    &sel_res,
                    &dense_arr,
                )?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &out);
                    ssd_kv.unpin_layer(layer_idx);
                }
                if let Some(planes) = &mut self.index_planes {
                    planes.extend(pending_planes);
                }
                for (lane, tape) in lanes.iter_mut().zip(pending_qsa_tapes) {
                    if let Some(ticket) = lane.ticket.as_mut() {
                        ticket.qsa_tapes[i] = Some(tape);
                    }
                }
                return Ok(out);
            }
        }

        // Standard / on-demand selection path.
        let mut selected_blocks_fast: Option<MxArray> = None;
        if let Some(iq_rot_bf16) = iq_rot_bf16_opt.as_ref() {
            let s_count = sparse_rows.len();
            let mut used_fused = false;
            if dtype == DType::BFloat16
                && c.indexer_n_heads == 4
                && c.indexer_head_dim == 128
                && let Some(plane) = self
                    .ssd_kv
                    .as_mut()
                    .and_then(|p| p.index_pool_array(layer_idx).ok())
            {
                let owned_r2l;
                let r2l_arr = if s_count == total_rows {
                    &layout.row_to_lane
                } else {
                    let r2l_vals: Vec<i32> =
                        sparse_rows.iter().map(|s| s.lane_idx as i32).collect();
                    owned_r2l = layout.sparse_r2l_array(&r2l_vals)?;
                    &owned_r2l
                };
                let nb_vals: Vec<i32> = sparse_rows.iter().map(|s| s.nb as i32).collect();
                let nb_arr = layout.sparse_nb_array(&nb_vals)?;
                if let Some(sel_all) = crate::kernels::qwen4::metal::paged_indexer_select(
                    iq_rot_bf16,
                    &plane,
                    &layout.block_tables,
                    r2l_arr,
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
                let iq_rot_f32 = iq_rot_bf16.astype(DType::Float32)?;
                for (l_idx, lane) in lanes.iter().enumerate() {
                    let lane_sparse: Vec<(usize, &SsdSparseRowInfo)> = sparse_rows
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.lane_idx == l_idx)
                        .collect();
                    if lane_sparse.is_empty() {
                        continue;
                    }
                    let max_nb = lane_sparse.iter().map(|(_, s)| s.nb).max().unwrap_or(0);
                    let index_keys = self.ssd_kv_index_rows_for_seq(layer_idx, lane.seq, max_nb)?;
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
            layout.dense_selected_zeros(total_rows)?
        };

        let out = if !any_cold {
            let (kv_bt, bt_logical_cols, kp, vp, ks, vs) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?;
                let (bt, logical_cols) = ssd_kv.lanes_kv_block_table_shared(layer_idx, &seq_ids)?;
                let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                (bt, logical_cols, kp, vp, ks, vs)
            };
            let gated = dispatch_attn(
                &q_all,
                &projections.qg,
                total_rows,
                &kp,
                &vp,
                &ks,
                &vs,
                &kv_bt,
                bt_logical_cols,
                &layout.row_to_lane,
                &layout.query_ends,
                &selected_blocks,
                &dense_arr,
            )?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            gated
        } else {
            let sel_vals = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?;
                if any_sparse {
                    ssd_kv.eval_with_layer_sync(layer_idx, &[&selected_blocks])?;
                    Some(selected_blocks.to_int32()?)
                } else {
                    ssd_kv.sync_layer_before_cpu_touch(layer_idx)?;
                    None
                }
            };
            let mut lane_needed: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
            let mut total_needed = 0usize;
            let mut row_base = 0usize;
            for lane in lanes.iter() {
                let r_l = lane.tokens.len();
                let base = lane.state.history.len();
                let total_b = (base + r_l).div_ceil(page_size);
                let mut blocks: Vec<u32> = Vec::new();
                let mut any_dense_in_lane = false;
                for j in 0..r_l {
                    if dense_mode[row_base + j] != 0 {
                        any_dense_in_lane = true;
                        let end_b = (base + j + 1).div_ceil(page_size).min(total_b);
                        blocks.extend(0..end_b as u32);
                    } else if let Some(ref vals) = sel_vals {
                        let r_idx = row_base + j;
                        let slice = &vals[r_idx * topk..(r_idx + 1) * topk];
                        for &b in slice {
                            if b >= 0 && (b as usize) < total_b {
                                blocks.push(b as u32);
                            }
                        }
                    }
                }
                if !any_dense_in_lane {
                    for b in (base / page_size)..total_b {
                        blocks.push(b as u32);
                    }
                }
                blocks.sort_unstable();
                blocks.dedup();
                total_needed = total_needed.saturating_add(blocks.len());
                lane_needed.push(blocks);
                row_base += r_l;
            }
            let hot_slots = self
                .ssd_kv
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?
                .hot_slots() as usize;

            if total_needed <= hot_slots {
                let reqs: Vec<(u32, &[u32])> = seq_ids
                    .iter()
                    .zip(lane_needed.iter())
                    .map(|(&s, v)| (s, v.as_slice()))
                    .collect();
                let (kv_bt, bt_logical_cols, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV"))?;
                    let _ = ssd_kv.ensure_blocks_resident_batch(layer_idx, &reqs)?;
                    let (bt, logical_cols) =
                        ssd_kv.lanes_kv_block_table_shared(layer_idx, &seq_ids)?;
                    let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                    (bt, logical_cols, kp, vp, ks, vs)
                };
                let gated = dispatch_attn(
                    &q_all,
                    &projections.qg,
                    total_rows,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &kv_bt,
                    bt_logical_cols,
                    &layout.row_to_lane,
                    &layout.query_ends,
                    &selected_blocks,
                    &dense_arr,
                )?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &gated);
                    ssd_kv.unpin_layer(layer_idx);
                }
                gated
            } else {
                // Sub-batch fallback when combined verify union exceeds `hot_slots`:
                // dispatch 1 lane (if it fits) or 1 row at a time.
                let r2l_1 = MxArray::from_int32(&[0], &[1])?;
                let mut out_parts: Vec<MxArray> = Vec::with_capacity(total_rows);
                let mut r_off = 0usize;
                for (l_idx, lane) in lanes.iter().enumerate() {
                    let r_l = lane.tokens.len();
                    let base = lane.state.history.len();
                    if lane_needed[l_idx].len() <= hot_slots {
                        let (kv_bt, kp, vp, ks, vs) = {
                            let ssd_kv = self.ssd_kv.as_mut().ok_or_else(|| {
                                Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV")
                            })?;
                            let _ = ssd_kv.ensure_blocks_resident_batch(
                                layer_idx,
                                &[(lane.seq, lane_needed[l_idx].as_slice())],
                            )?;
                            let bt = ssd_kv.build_lanes_kv_block_table(layer_idx, &[lane.seq])?;
                            let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                            (bt, kp, vp, ks, vs)
                        };
                        let lo = r_off as i64;
                        let hi = (r_off + r_l) as i64;
                        let q_l = q_all.slice_axis(2, lo, hi)?;
                        let qg_l = projections.qg.slice_axis(1, lo, hi)?;
                        let r2l_l = MxArray::zeros(&[r_l as i64], Some(DType::Int32))?;
                        let qends_l = layout.query_ends.slice_axis(0, lo, hi)?;
                        let sel_l = selected_blocks.slice_axis(0, lo, hi)?;
                        let dense_l = dense_arr.slice_axis(0, lo, hi)?;
                        let out_l = dispatch_attn(
                            &q_l, &qg_l, r_l, &kp, &vp, &ks, &vs, &kv_bt, 0, &r2l_l, &qends_l,
                            &sel_l, &dense_l,
                        )?;
                        if let Some(ssd_kv) = &mut self.ssd_kv {
                            ssd_kv.record_kv_reader(layer_idx, &out_l);
                        }
                        out_parts.push(out_l);
                    } else {
                        for j in 0..r_l {
                            let pos = base + j;
                            let row_total_b = (pos + 1).div_ceil(page_size);
                            let mut row_needed: Vec<u32> = Vec::new();
                            let r_idx = r_off + j;
                            if dense_mode[r_idx] != 0 {
                                row_needed.extend(0..row_total_b as u32);
                            } else if let Some(ref vals) = sel_vals {
                                let slice = &vals[r_idx * topk..(r_idx + 1) * topk];
                                for &b in slice {
                                    if b >= 0 && (b as usize) < row_total_b {
                                        row_needed.push(b as u32);
                                    }
                                }
                                row_needed.push((pos / page_size) as u32);
                                row_needed.sort_unstable();
                                row_needed.dedup();
                            }
                            let (kv_bt, kp, vp, ks, vs) = {
                                let ssd_kv = self.ssd_kv.as_mut().ok_or_else(|| {
                                    Error::from_reason("Qwen4 verify_lanes QSA lost SSD KV")
                                })?;
                                let _ = ssd_kv.ensure_blocks_resident_batch(
                                    layer_idx,
                                    &[(lane.seq, row_needed.as_slice())],
                                )?;
                                let bt =
                                    ssd_kv.build_lanes_kv_block_table(layer_idx, &[lane.seq])?;
                                let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                                (bt, kp, vp, ks, vs)
                            };
                            let ri = r_idx as i64;
                            let q_r = q_all.slice_axis(2, ri, ri + 1)?;
                            let qg_r = projections.qg.slice_axis(1, ri, ri + 1)?;
                            let qends_r = layout.query_ends.slice_axis(0, ri, ri + 1)?;
                            let sel_r = selected_blocks.slice_axis(0, ri, ri + 1)?;
                            let dense_r = dense_arr.slice_axis(0, ri, ri + 1)?;
                            let out_r = dispatch_attn(
                                &q_r, &qg_r, 1, &kp, &vp, &ks, &vs, &kv_bt, 0, &r2l_1, &qends_r,
                                &sel_r, &dense_r,
                            )?;
                            if let Some(ssd_kv) = &mut self.ssd_kv {
                                ssd_kv.record_kv_reader(layer_idx, &out_r);
                            }
                            out_parts.push(out_r);
                        }
                    }
                    r_off += r_l;
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                if out_parts.len() == 1 {
                    out_parts.pop().ok_or_else(|| {
                        Error::from_reason("Qwen4 SSD KV verify_lanes lost output")
                    })?
                } else {
                    MxArray::concatenate_many(out_parts.iter().collect(), Some(1))?
                }
            }
        };

        // Step-0 bootstrap for multi-lane step-ahead verify prefetch.
        if prefetch_enabled && any_cold && all_sparse {
            let mut row_off = 0i64;
            for lane in lanes.iter() {
                let r_l = lane.tokens.len() as i64;
                let slice = if num_lanes == 1 {
                    selected_blocks.clone()
                } else {
                    selected_blocks.slice_axis(0, row_off, row_off + r_l)?
                };
                self.set_step_ahead_ids_for(lane.seq, layer_idx, slice);
                row_off += r_l;
            }
        }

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
}
