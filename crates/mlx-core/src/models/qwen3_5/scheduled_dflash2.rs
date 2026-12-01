//! Scheduled DFlash2 lanes on a dense Qwen3.8 draft load: each owner's
//! cycle is the whole turn's (`Qwen35DFlash2Stepper`) over its own lane, under
//! the shared scheduled-verify transaction. Lanes that reach verify in one
//! step run one verify wave for 2..=4 lanes (each lane's bits are its own
//! `[1, 8]` verify's); a lone lane runs its `[1, 8]` verify.
use napi::bindgen_prelude::{Error, Result};

use super::decoder_layer::{AttentionType, DecoderLayer};
use super::dflash2::{
    DFLASH2_DRAFT_PROPOSALS, DFLASH2_VERIFY_ROWS, DFlash2AppendRollback, DFlash2BatchProposalLane,
    DFlash2ContextCache, DFlash2Model, DenseTargetView, SelectorPath,
};
use super::dflash2_decode::{DraftedProposals, draft_greedy_block, full_verify_ids, propose_block};
use super::dflash2_state::paged::{DraftLane, OpenVerify, PendingBoundary};
use super::gated_delta_net::GdnLayerTape;
use super::gdn_blob::GdnStateBlobs;
use super::model::{LentRecurrent, Qwen35Inner};
use super::paged_forward::{
    VerifyInput, VerifyWaveLaneInput, paged_verify_wave_input,
    run_recorded_dflash2_verify_step_input,
};
use crate::array::{DType, MxArray};
use crate::engine::backend::{DsparkProposal, SpecFrontier};
use crate::engine::dspark_timeline::{self as timeline, Mark};
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
};
use crate::engine::params::ChatParams;
use crate::engine::scheduled_verify::{
    ScheduledDraftVerify, ScheduledVerifyBatch, partition_verify_wave_groups,
};
use crate::engine::spec_paged::SpecPagedCache;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, PagedRaggedRow};

fn missing_lane(seq: u32) -> Error {
    Error::from_reason(format!("scheduled DFlash2 sequence {seq} has no lane"))
}

fn missing_draft() -> Error {
    Error::from_reason("scheduled DFlash2 has no draft model")
}

fn unpacked_cells() -> Error {
    Error::from_reason("Qwen3.8 DFlash2 needs packed GDN state (bf16 conv, f32 recurrent)")
}

/// Most lanes in one verify wave: the lane tier takes 2..=4 lanes of 8 rows.
const WAVE_LANES: usize = 4;

/// Whether this load's scheduled DFlash2 lanes verify in waves: every
/// layer's MLP projection runs on its attached planes or takes the lane
/// tier on this device, every GDN in-projection takes the lane tier, and
/// every GDN layer meets the complete kernel's contract. Logs one line
/// either way.
pub(crate) fn wave_ready_at_load(inner: &Qwen35Inner) -> bool {
    let (ready, line) = wave_load_line(inner);
    tracing::info!("{line}");
    ready
}

/// [`wave_ready_at_load`]'s answer and the load line it logs.
pub(crate) fn wave_load_line(inner: &Qwen35Inner) -> (bool, String) {
    let reason = match wave_unready(&inner.layers, i64::from(inner.config.hidden_size)) {
        Ok(None) => {
            return (
                true,
                format!(
                    "Qwen3.8 DFlash2 lanes: verify waves on, up to {WAVE_LANES} lanes per wave"
                ),
            );
        }
        Ok(Some(reason)) => reason,
        Err(error) => error.reason,
    };
    (
        false,
        format!("Qwen3.8 DFlash2 lanes: verify waves off, each lane verifies alone ({reason})"),
    )
}

/// Why `layers` on `hidden`-wide lanes cannot verify in waves on this
/// device, naming the first layer that fails; `None` when they can.
pub(crate) fn wave_unready(layers: &[DecoderLayer], hidden: i64) -> Result<Option<String>> {
    // A lane alone then splits K by its mixed projections' joint width; the
    // wave splits each projection by its own, so the lane's FP32 sums differ.
    // SAFETY: a nullary FFI query.
    if unsafe { mlx_sys::mlx_mixed_projection_global_split() } {
        return Ok(Some("MLX_MIXED_PROJECTION_GLOBAL_SPLIT=1".to_string()));
    }
    for (index, layer) in layers.iter().enumerate() {
        if let AttentionType::Linear(gdn) = &layer.attn
            && let Some(reason) = gdn.wave_unready(hidden)?
        {
            return Ok(Some(format!("layer {index}: {reason}")));
        }
        if !layer.mlp.wave_ready(hidden)? {
            return Ok(Some(format!("layer {index}: the MLP's lane tier")));
        }
    }
    Ok(None)
}

/// The rows of `rows` that verify in waves: groups of 2..=4 lanes in row
/// order. None on a load that is not wave-ready; an autoregressive peer's
/// row, and a lane whose cells cannot be lent, run alone beside the waves.
fn wave_groups(inner: &Qwen35Inner, rows: &[(PagedRaggedRow, Vec<u32>)]) -> Vec<Vec<usize>> {
    if !inner.dflash2_wave_ready {
        return Vec::new();
    }
    let lanes = &inner.dflash2_states.seq_lanes;
    partition_verify_wave_groups(rows, WAVE_LANES, |(row, ids)| {
        ids.len() == DFLASH2_VERIFY_ROWS
            && lanes
                .get(&row.seq_id)
                .is_some_and(|lane| lane.open.is_none())
            && inner.can_lend_scheduled_recurrent(row.seq_id)
    })
}

/// One verify wave over `group` (indexes of `rows`): every lane's cells lent
/// out at once, a lane without packed cells packed, one
/// [`paged_verify_wave_input`], and every lent set given back on every exit.
/// Each lane's verify is then open; returns each lane's logits `[1, 8, vocab]`.
/// On an error every lane's slots view its current cell again, and the
/// caller's transaction retracts every row of the step.
fn run_wave(
    inner: &mut Qwen35Inner,
    rows: &[(PagedRaggedRow, Vec<u32>)],
    lane_device_ids: &[Option<MxArray>],
    group: &[usize],
    tap_layers: &[usize],
    tiled: bool,
) -> Result<Vec<MxArray>> {
    let mut lent = Vec::with_capacity(group.len());
    for &index in group {
        let seq = rows[index].0.seq_id;
        match inner.lend_scheduled_recurrent(seq) {
            Some(cells) => lent.push(cells),
            None => {
                inner.return_lent_recurrent(lent)?;
                return Err(Error::from_reason(format!(
                    "scheduled DFlash2 wave: sequence {seq} has no recurrent cells"
                )));
            }
        }
    }
    let planes_before = crate::models::quantized_linear::planes_calls();
    let waved = wave_forward(
        inner,
        rows,
        lane_device_ids,
        group,
        &mut lent,
        tap_layers,
        tiled,
    );
    let planes_calls = crate::models::quantized_linear::planes_calls() - planes_before;
    let logits = match waved {
        Ok(waved) => open_wave(inner, rows, group, waved, planes_calls),
        Err(error) => {
            // Layers before the failing one adopted every lane's slots.
            for cells in &mut lent {
                if let Some(gdn) = inner
                    .dflash2_states
                    .seq_lanes
                    .get(&cells.seq)
                    .and_then(|lane| lane.gdn.as_ref())
                {
                    let _ = gdn.apply_views(&mut cells.caches);
                }
            }
            Err(error)
        }
    };
    let returned = inner.return_lent_recurrent(lent);
    let logits = logits?;
    returned?;
    Ok(logits)
}

/// One wave lane's result: its logits, its taps and its GDN tape.
type WaveLaneOut = (MxArray, Vec<MxArray>, Vec<Option<GdnLayerTape>>);

/// Each wave lane's verify open with its tape, taps and ids, and the planes
/// calls of the whole wave; returns the lanes' logits.
fn open_wave(
    inner: &mut Qwen35Inner,
    rows: &[(PagedRaggedRow, Vec<u32>)],
    group: &[usize],
    waved: Vec<WaveLaneOut>,
    planes_calls: u64,
) -> Result<Vec<MxArray>> {
    let mut logits = Vec::with_capacity(waved.len());
    for (&index, (lane_logits, tapped, tape)) in group.iter().zip(waved) {
        let (row, ids) = &rows[index];
        let lane = inner
            .dflash2_states
            .seq_lanes
            .get_mut(&row.seq_id)
            .ok_or_else(|| missing_lane(row.seq_id))?;
        lane.open = Some(OpenVerify {
            tape,
            tapped,
            ids: ids.clone(),
            lanes: group.len(),
            planes_calls,
            pending_boundary: None,
        });
        logits.push(lane_logits);
    }
    Ok(logits)
}

/// [`run_wave`]'s forward over the lent cells (in `group` order).
fn wave_forward(
    inner: &mut Qwen35Inner,
    rows: &[(PagedRaggedRow, Vec<u32>)],
    lane_device_ids: &[Option<MxArray>],
    group: &[usize],
    lent: &mut [LentRecurrent],
    tap_layers: &[usize],
    tiled: bool,
) -> Result<Vec<WaveLaneOut>> {
    for cells in lent.iter_mut() {
        let lane = inner
            .dflash2_states
            .seq_lanes
            .get_mut(&cells.seq)
            .ok_or_else(|| missing_lane(cells.seq))?;
        // The prefill left the sequence's GDN state in its slots: pack it
        // once into the lane's current cell.
        if lane.gdn.is_none() {
            let gdn = GdnStateBlobs::pack(&cells.caches, tiled)?.ok_or_else(unpacked_cells)?;
            gdn.apply_views(&mut cells.caches)?;
            lane.gdn = Some(gdn);
        }
    }
    let rope_deltas = 0;
    let mut tapes: Vec<Vec<Option<GdnLayerTape>>> = lent.iter().map(|_| Vec::new()).collect();
    let lanes = &inner.dflash2_states.seq_lanes;
    let mut wave = Vec::with_capacity(lent.len());
    for ((cells, tape), &index) in lent.iter_mut().zip(tapes.iter_mut()).zip(group) {
        let gdn = lanes
            .get(&cells.seq)
            .and_then(|lane| lane.gdn.as_ref())
            .ok_or_else(super::dflash2_decode::missing_cells)?;
        let ids = match lane_device_ids[index].as_ref() {
            Some(dev) => VerifyInput::Device {
                ids: dev,
                rows: rows[index].1.len(),
            },
            None => VerifyInput::Host(&rows[index].1),
        };
        wave.push(VerifyWaveLaneInput {
            seq: cells.seq,
            ids,
            caches: &mut cells.caches,
            gdn,
            tape,
            rope_deltas,
        });
    }
    let adapter = inner
        .paged_adapter
        .as_mut()
        .ok_or_else(|| Error::from_reason("DFlash2 verify has no paged adapter"))?;
    let outputs = paged_verify_wave_input(
        &mut wave,
        &inner.embedding,
        &inner.layers,
        &inner.final_norm,
        &inner.lm_head,
        &inner.layer_kinds,
        adapter,
        tap_layers,
    )?;
    drop(wave);
    Ok(outputs
        .into_iter()
        .zip(tapes)
        .map(|((logits, tapped), tape)| (logits, tapped, tape))
        .collect())
}

/// What a scheduled DFlash2 lane holds beside its sequence's GDN cell of
/// `recurrent_state_bytes`: the second cell, the draft ring and context
/// window (`draft_lane_bytes`) and the pending GDN tape between its cycles
/// (Splash `CompositeStateLayout::laneBytes` and `DecodeTensor::GdnTape`).
pub(crate) fn lane_state_bytes(
    config: &super::config::Qwen3_5Config,
    recurrent_state_bytes: u64,
    draft_lane_bytes: u64,
) -> u64 {
    crate::engine::memory_plan::dflash2_lane_state_bytes(recurrent_state_bytes, draft_lane_bytes)
        .saturating_add(super::dflash2_decode::gdn_pending_tape_bytes(config))
}

/// [`lane_state_bytes`] of `inner`'s load: the draft state a scheduled
/// speculative turn on a draft load books, whole, from its admission.
/// `None` without a draft.
pub(crate) fn sequence_lane_bytes(inner: &Qwen35Inner) -> Option<u64> {
    let draft = inner.dflash2.as_ref()?;
    Some(lane_state_bytes(
        &inner.config,
        inner.config.recurrent_state_bytes(),
        draft.config.lane_bytes(),
    ))
}

/// A lane's verify books exactly its 8 rows (Splash `Engine::workEndOf`
/// for a decode command: committed + 8), inside the window and its 7
/// scratch rows; `Ok(false)` when they do not fit. The engine's query
/// count would leave the verify's page table short.
pub(crate) fn reserve_lane(inner: &mut Qwen35Inner, seq: u32) -> Result<bool> {
    timeline::claim_lane(seq);
    let window = inner.pool_context_limit();
    let adapter = inner
        .paged_adapter
        .as_mut()
        .ok_or_else(|| Error::from_reason("DFlash2 reservation has no paged adapter"))?;
    let committed = adapter
        .current_token_count_for(seq)
        .ok_or_else(|| Error::from_reason("DFlash2 reservation has no target frontier"))?;
    let end = u64::from(committed) + DFLASH2_VERIFY_ROWS as u64;
    if end > u64::from(window) + DFLASH2_VERIFY_ROWS as u64 - 1 {
        return Ok(false);
    }
    match adapter.reserve_rows_for(seq, DFLASH2_VERIFY_ROWS as u32) {
        Ok(_) => Ok(true),
        Err(error) if error.starts_with("context_length_exceeded:") => Ok(false),
        Err(error) => Err(Error::from_reason(error)),
    }
}

/// The cycle's whole draft from the lane's ring with the turn's `rng`; the
/// block stays on the lane, the driver gets `cap` proposals.
pub(crate) fn propose(
    inner: &mut Qwen35Inner,
    seq: u32,
    anchor: u32,
    cap: usize,
    params: &ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<DsparkProposal> {
    let draft = inner.dflash2.as_ref().ok_or_else(missing_draft)?;
    let states = &mut inner.dflash2_states;
    let lane = states
        .seq_lanes
        .get_mut(&seq)
        .ok_or_else(|| missing_lane(seq))?;
    if lane.open.is_some() {
        return Err(Error::from_reason(
            "scheduled DFlash2 propose: prior verify was not committed",
        ));
    }
    let _focus = timeline::focus_lane(seq);
    let (mut proposal, drafted) = propose_block(
        draft,
        &inner.embedding,
        inner.lm_head.as_ref(),
        &mut lane.ring,
        anchor,
        params,
        rng,
    )?;
    lane.drafted = Some(drafted);
    proposal.truncate(cap);
    Ok(proposal)
}

/// Batched multi-lane draft proposal across up to `WAVE_LANES` (4) eligible
/// DFlash2 lanes in ONE shared draft forward (`DFlash2Model::propose_with_batched`),
/// cutting 4-lane draft `lm_head` weight streaming by 4×.
pub(crate) fn propose_batch(
    inner: &mut Qwen35Inner,
    requests: &mut [ScheduledProposalRequest<'_>],
) -> Vec<Result<DsparkProposal>> {
    if requests.len() <= 1 {
        return requests
            .iter_mut()
            .map(|req| {
                propose(
                    inner,
                    req.seq_id,
                    req.anchor,
                    req.max_drafts,
                    req.params,
                    req.rng,
                )
            })
            .collect();
    }
    if inner.dflash2.is_none() {
        return (0..requests.len()).map(|_| Err(missing_draft())).collect();
    }

    struct ExtractedPropose {
        orig_idx: usize,
        seq: u32,
        anchor: u32,
        max_drafts: usize,
        temperature: f64,
        device_path: bool,
        lane: DraftLane,
    }

    let mut results: Vec<Option<Result<DsparkProposal>>> =
        (0..requests.len()).map(|_| None).collect();
    let mut extracted: Vec<ExtractedPropose> = Vec::with_capacity(requests.len());
    for (i, req) in requests.iter().enumerate() {
        match inner.dflash2_states.seq_lanes.remove(&req.seq_id) {
            None => results[i] = Some(Err(missing_lane(req.seq_id))),
            Some(lane) if lane.open.is_some() => {
                inner.dflash2_states.seq_lanes.insert(req.seq_id, lane);
                results[i] = Some(Err(Error::from_reason(
                    "scheduled DFlash2 propose: prior verify was not committed",
                )));
            }
            Some(lane) => {
                let temperature = req
                    .params
                    .sampling_config
                    .unwrap_or_default()
                    .temperature
                    .unwrap_or(1.0);
                let device_path = req.params.repetition_penalty == 1.0
                    && req.params.presence_penalty == 0.0
                    && req.params.frequency_penalty == 0.0;
                extracted.push(ExtractedPropose {
                    orig_idx: i,
                    seq: req.seq_id,
                    anchor: req.anchor,
                    max_drafts: req.max_drafts,
                    temperature,
                    device_path,
                    lane,
                });
            }
        }
    }

    if !extracted.is_empty() {
        let mut all_rngs: Vec<&mut dyn rand::Rng> = Vec::with_capacity(extracted.len());
        let mut next_ext = 0usize;
        for (i, req) in requests.iter_mut().enumerate() {
            if next_ext < extracted.len() && extracted[next_ext].orig_idx == i {
                all_rngs.push(req.rng);
                next_ext += 1;
            }
        }
        let mut rng_iter = all_rngs.into_iter();
        let mut ext_iter = extracted.into_iter();
        let Some(draft) = inner.dflash2.as_ref() else {
            return (0..requests.len()).map(|_| Err(missing_draft())).collect();
        };
        let embedding = &inner.embedding;
        let lm_head = inner.lm_head.as_ref();

        while ext_iter.len() > 0 {
            let remaining = ext_iter.len();
            // Avoid a trailing singleton chunk (e.g. 5 lanes -> 3 + 2 instead of 4 + 1)
            // so every lane in a multi-lane batch runs through `propose_with_batched`,
            // keeping its pre-propose ring handles intact for `restore_draft_handles`.
            let chunk_len = if remaining == WAVE_LANES + 1 {
                WAVE_LANES - 1
            } else {
                remaining.min(WAVE_LANES)
            };
            let mut chunk: Vec<ExtractedPropose> = ext_iter.by_ref().take(chunk_len).collect();
            let mut rng_chunk: Vec<&mut dyn rand::Rng> =
                rng_iter.by_ref().take(chunk_len).collect();

            if chunk.len() == 1 {
                let Some(mut item) = chunk.pop() else {
                    continue;
                };
                let Some(rng) = rng_chunk.pop() else {
                    inner.dflash2_states.seq_lanes.insert(item.seq, item.lane);
                    results[item.orig_idx] = Some(Err(Error::from_reason(
                        "scheduled DFlash2 propose_batch missing rng slot",
                    )));
                    continue;
                };
                let res = {
                    let _focus = timeline::focus_lane(item.seq);
                    draft
                        .propose(
                            embedding,
                            lm_head,
                            &mut item.lane.ring,
                            item.anchor,
                            DFLASH2_DRAFT_PROPOSALS,
                            item.temperature,
                            item.device_path,
                            None,
                            rng,
                        )
                        .and_then(|(path, draft_sparse_dists)| {
                            timeline::mark(Mark::DraftGraph);
                            let (draft_ids, device_draft_ids, device_draft_sparse) = match path {
                                SelectorPath::Device(ids) => (Vec::new(), Some(ids), None),
                                SelectorPath::Sampled { ids, rows } => {
                                    (Vec::new(), Some(ids), Some(rows))
                                }
                                SelectorPath::Host(ids) => (ids, None, None),
                            };
                            if crate::accelerator::supports_async_overlap() {
                                let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(3);
                                if let Some(ids) = &device_draft_ids {
                                    submit_refs.push(ids);
                                }
                                if let Some(rows) = &device_draft_sparse {
                                    submit_refs.push(&rows.ids);
                                    submit_refs.push(&rows.probs);
                                }
                                if !submit_refs.is_empty() {
                                    MxArray::flush_graph_barrier_with_context(
                                        &submit_refs,
                                        "scheduled_dflash2_propose_batch",
                                    )?;
                                }
                            }
                            let mut proposal = DsparkProposal {
                                draft_ids,
                                device_draft_ids,
                                device_draft_sparse,
                                draft_dists: Vec::new(),
                                draft_sparse_dists,
                                keep_probabilities: None,
                            };
                            let drafted = match &proposal.device_draft_ids {
                                Some(ids) => DraftedProposals::Device(ids.clone()),
                                None => DraftedProposals::Host(
                                    proposal.draft_ids.iter().map(|&id| id as u32).collect(),
                                ),
                            };
                            item.lane.drafted = Some(drafted);
                            proposal.truncate(item.max_drafts);
                            Ok(proposal)
                        })
                };
                if res.is_err() {
                    item.lane.ring.restore_pre_propose_handles();
                    item.lane.drafted = None;
                }
                inner.dflash2_states.seq_lanes.insert(item.seq, item.lane);
                results[item.orig_idx] = Some(res);
                continue;
            }

            let mut target = DenseTargetView { embedding, lm_head };
            let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = chunk
                .iter_mut()
                .map(|item| DFlash2BatchProposalLane {
                    context: &mut item.lane.ring,
                    anchor: item.anchor,
                    temperature: item.temperature,
                    device_path: item.device_path,
                    want_confidence: false,
                })
                .collect();
            let batch_out = draft.propose_with_batched(
                &mut target,
                &mut batch_lanes,
                &mut rng_chunk,
                DFLASH2_DRAFT_PROPOSALS,
            );
            drop(batch_lanes);

            let mut wave_submit_arrays: Vec<MxArray> = Vec::with_capacity(chunk.len() * 3);
            let mut wave_submitted_lanes: Vec<(usize, u32)> = Vec::with_capacity(chunk.len());
            for (mut item, outcome) in chunk.into_iter().zip(batch_out) {
                match outcome {
                    Ok((path, draft_sparse_dists, _conf)) => {
                        timeline::lane_mark(item.seq, Mark::DraftGraph);
                        let (draft_ids, device_draft_ids, device_draft_sparse) = match path {
                            SelectorPath::Device(ids) => (Vec::new(), Some(ids), None),
                            SelectorPath::Sampled { ids, rows } => {
                                (Vec::new(), Some(ids), Some(rows))
                            }
                            SelectorPath::Host(ids) => (ids, None, None),
                        };
                        let before = wave_submit_arrays.len();
                        if let Some(ids) = &device_draft_ids {
                            wave_submit_arrays.push(ids.clone());
                        }
                        if let Some(rows) = &device_draft_sparse {
                            wave_submit_arrays.push(rows.ids.clone());
                            wave_submit_arrays.push(rows.probs.clone());
                        }
                        if wave_submit_arrays.len() > before {
                            wave_submitted_lanes.push((item.orig_idx, item.seq));
                        }
                        let mut proposal = DsparkProposal {
                            draft_ids,
                            device_draft_ids,
                            device_draft_sparse,
                            draft_dists: Vec::new(),
                            draft_sparse_dists,
                            keep_probabilities: None,
                        };
                        let drafted = match &proposal.device_draft_ids {
                            Some(ids) => DraftedProposals::Device(ids.clone()),
                            None => DraftedProposals::Host(
                                proposal.draft_ids.iter().map(|&id| id as u32).collect(),
                            ),
                        };
                        item.lane.drafted = Some(drafted);
                        proposal.truncate(item.max_drafts);
                        inner.dflash2_states.seq_lanes.insert(item.seq, item.lane);
                        results[item.orig_idx] = Some(Ok(proposal));
                    }
                    Err(err) => {
                        item.lane.ring.restore_pre_propose_handles();
                        item.lane.drafted = None;
                        inner.dflash2_states.seq_lanes.insert(item.seq, item.lane);
                        results[item.orig_idx] = Some(Err(err));
                    }
                }
            }
            if !wave_submit_arrays.is_empty() && crate::accelerator::supports_async_overlap() {
                let submit_refs: Vec<&MxArray> = wave_submit_arrays.iter().collect();
                if let Err(err) = MxArray::flush_graph_barrier_with_context(
                    &submit_refs,
                    "scheduled_dflash2_propose_batch",
                ) {
                    for (orig_idx, seq) in wave_submitted_lanes {
                        if let Some(lane) = inner.dflash2_states.seq_lanes.get_mut(&seq) {
                            lane.ring.restore_pre_propose_handles();
                            lane.drafted = None;
                        }
                        results[orig_idx] = Some(Err(Error::from_reason(err.reason.clone())));
                    }
                }
            }
        }
    }

    results
        .into_iter()
        .map(|opt| {
            opt.unwrap_or_else(|| {
                Err(Error::from_reason(
                    "scheduled DFlash2 propose_batch missing slot",
                ))
            })
        })
        .collect()
}

/// Restore pre-proposal committed `DraftKvWindow` ring handles for `seq`
/// before retrying solo `propose_scheduled` after a failed batched draft
/// evaluation, ensuring solo propose never re-evaluates arrays from a failed
/// Metal command buffer.
pub(crate) fn restore_draft_handles(inner: &mut Qwen35Inner, seq: u32) {
    if let Some(lane) = inner.dflash2_states.seq_lanes.get_mut(&seq) {
        lane.ring.restore_pre_propose_handles();
        lane.drafted = None;
    }
}

/// The step's verify: 2..=4 plain lanes per wave, every other row its own
/// `[1, 8]` verify. Each row's ids (anchor, then the driver's
/// proposals as the engine left them, a thinking cut's included) completed
/// with the rest of the lane's draft; an autoregressive peer's row is its
/// one token. Returns each row's `tokens.len()` logits rows, packed on
/// axis 0.
pub(crate) fn verify(inner: &mut Qwen35Inner, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
    let window = inner.pool_context_limit();
    let mut full_rows = Vec::with_capacity(rows.len());
    for row in rows {
        if row.tokens.is_empty() {
            return Err(Error::from_reason("an empty scheduled DFlash2 row"));
        }
        if !row.speculative {
            full_rows.push(ScheduledVerifyRow {
                seq_id: row.seq_id,
                first_position: row.first_position,
                tokens: row.tokens.clone(),
                speculative: false,
            });
            continue;
        }
        let drafted = inner
            .dflash2_states
            .seq_lanes
            .get_mut(&row.seq_id)
            .ok_or_else(|| missing_lane(row.seq_id))?
            .drafted
            .take();
        let ids = if row.tokens.len() == DFLASH2_VERIFY_ROWS {
            timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
            row.tokens.clone()
        } else {
            let drafted = match drafted {
                Some(drafted) => drafted.host()?,
                None => {
                    let draft = inner.dflash2.as_ref().ok_or_else(missing_draft)?;
                    let ring = &mut inner
                        .dflash2_states
                        .seq_lanes
                        .get_mut(&row.seq_id)
                        .ok_or_else(|| missing_lane(row.seq_id))?
                        .ring;
                    draft_greedy_block(
                        draft,
                        &inner.embedding,
                        inner.lm_head.as_ref(),
                        ring,
                        row.tokens[0],
                    )?
                }
            };
            timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
            full_verify_ids(&row.tokens, &drafted)?
        };
        timeline::lane_mark(row.seq_id, Mark::VerifyInput);
        // Splash `PagedAttention::addVerify`: the booking covers the 8 rows
        // before anything is recorded.
        let adapter = inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("DFlash2 verify has no paged adapter"))?;
        adapter
            .activate_request(row.seq_id)
            .map_err(Error::from_reason)?;
        super::paged_forward::require_verify_chunk(ids.len(), adapter, window)?;
        timeline::lane_mark(row.seq_id, Mark::VerifyReserve);
        full_rows.push(ScheduledVerifyRow {
            seq_id: row.seq_id,
            first_position: row.first_position,
            tokens: ids,
            speculative: true,
        });
    }
    let logits = LaneVerify(inner).verify_scheduled_rows(&full_rows)?;
    let mut parts = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let start = full_rows[..index]
            .iter()
            .map(|row| row.tokens.len())
            .sum::<usize>() as i64;
        parts.push(logits.slice_axis(0, start, start + row.tokens.len() as i64)?);
    }
    let packed = MxArray::concatenate_many(parts.iter().collect(), Some(0))?;
    for row in rows {
        timeline::lane_mark(row.seq_id, Mark::VerifyGraph);
    }
    Ok(packed)
}

/// Device-ID scheduled verify eliminating SYNC #1: speculative rows whose draft
/// IDs live on GPU stay device-resident through `[N, 8]` `embed` and the target
/// forward, recording `u32::MAX` placeholders into the paged cache that
/// [`patch_verify_tokens`] overwrites after the single verify+accept sync.
pub(crate) fn verify_device(
    inner: &mut Qwen35Inner,
    rows: &[ScheduledVerifyRow],
    device_draft_ids: &[Option<&MxArray>],
    greedy_argmax: bool,
) -> Result<MxArray> {
    if device_draft_ids.len() != rows.len() {
        return Err(Error::from_reason(format!(
            "scheduled DFlash2 verify_device width mismatch: device_draft_ids={} != rows={}",
            device_draft_ids.len(),
            rows.len()
        )));
    }
    if greedy_argmax {
        return Err(Error::from_reason(
            "scheduled Qwen3.8 DFlash2 does not support greedy_argmax verify",
        ));
    }
    if device_draft_ids.iter().all(Option::is_none) {
        return verify(inner, rows);
    }
    let window = inner.pool_context_limit();
    let mut full_rows = Vec::with_capacity(rows.len());
    let mut full_device_drafts: Vec<Option<MxArray>> = Vec::with_capacity(rows.len());

    for (row, &dev_opt) in rows.iter().zip(device_draft_ids) {
        if row.tokens.is_empty() {
            return Err(Error::from_reason("an empty scheduled DFlash2 row"));
        }
        if !row.speculative {
            if dev_opt.is_some() {
                return Err(Error::from_reason(
                    "scheduled DFlash2 verify_device received device drafts for AR peer",
                ));
            }
            full_rows.push(ScheduledVerifyRow {
                seq_id: row.seq_id,
                first_position: row.first_position,
                tokens: row.tokens.clone(),
                speculative: false,
            });
            full_device_drafts.push(None);
            continue;
        }
        if row.tokens.len() > DFLASH2_VERIFY_ROWS {
            return Err(Error::from_reason(format!(
                "scheduled DFlash2 verify_device row width {} exceeds {DFLASH2_VERIFY_ROWS}",
                row.tokens.len()
            )));
        }

        let (full_tokens, full_dev) = if let Some(dev_ids) = dev_opt {
            if dev_ids.ndim()? != 1 || dev_ids.shape_at(0)? + 1 != row.tokens.len() as i64 {
                return Err(Error::from_reason(format!(
                    "scheduled DFlash2 verify_device draft shape {:?} does not match row width {}",
                    dev_ids.shape()?.as_ref(),
                    row.tokens.len()
                )));
            }
            let draft_len = row.tokens.len() - 1;
            if row.tokens.len() == DFLASH2_VERIFY_ROWS {
                let lane = inner
                    .dflash2_states
                    .seq_lanes
                    .get_mut(&row.seq_id)
                    .ok_or_else(|| missing_lane(row.seq_id))?;
                lane.drafted = None;
                let mut placeholder_row = vec![0u32; DFLASH2_VERIFY_ROWS];
                placeholder_row[0] = row.tokens[0];
                timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
                (placeholder_row, Some(dev_ids.clone()))
            } else {
                // Keep `lane.drafted` until `patch_verify_tokens` completes the
                // short host row to 8 tokens after the single verify+accept sync.
                let tail_opt = match inner
                    .dflash2_states
                    .seq_lanes
                    .get(&row.seq_id)
                    .ok_or_else(|| missing_lane(row.seq_id))?
                    .drafted
                    .as_ref()
                {
                    Some(DraftedProposals::Device(full_drafted)) => {
                        if full_drafted.ndim()? != 1
                            || full_drafted.shape_at(0)? < DFLASH2_DRAFT_PROPOSALS as i64
                        {
                            return Err(Error::from_reason(
                                "scheduled DFlash2 short device draft tail shape invalid",
                            ));
                        }
                        let tail = full_drafted.slice_axis(
                            0,
                            draft_len as i64,
                            DFLASH2_DRAFT_PROPOSALS as i64,
                        )?;
                        let full = if draft_len == 0 {
                            tail.astype(DType::Int32)?
                        } else {
                            MxArray::concatenate(
                                &dev_ids.astype(DType::Int32)?,
                                &tail.astype(DType::Int32)?,
                                0,
                            )?
                        };
                        Some(full)
                    }
                    Some(DraftedProposals::Host(full_drafted)) => {
                        if full_drafted.len() < DFLASH2_DRAFT_PROPOSALS {
                            return Err(Error::from_reason(
                                "scheduled DFlash2 short host draft tail too short",
                            ));
                        }
                        let tail_i32: Vec<i32> = full_drafted[draft_len..DFLASH2_DRAFT_PROPOSALS]
                            .iter()
                            .map(|&id| id as i32)
                            .collect();
                        let tail = MxArray::from_int32(&tail_i32, &[tail_i32.len() as i64])?;
                        let full = if draft_len == 0 {
                            tail
                        } else {
                            MxArray::concatenate(&dev_ids.astype(DType::Int32)?, &tail, 0)?
                        };
                        Some(full)
                    }
                    None => None,
                };
                if let Some(full_dev) = tail_opt {
                    let mut placeholder_row = vec![0u32; DFLASH2_VERIFY_ROWS];
                    placeholder_row[0] = row.tokens[0];
                    timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
                    (placeholder_row, Some(full_dev))
                } else {
                    // No saved full draft: materialize host draft IDs and fall back
                    // to the host path for this row.
                    let draft = inner.dflash2.as_ref().ok_or_else(missing_draft)?;
                    let ring = &mut inner
                        .dflash2_states
                        .seq_lanes
                        .get_mut(&row.seq_id)
                        .ok_or_else(|| missing_lane(row.seq_id))?
                        .ring;
                    let drafted = draft_greedy_block(
                        draft,
                        &inner.embedding,
                        inner.lm_head.as_ref(),
                        ring,
                        row.tokens[0],
                    )?;
                    let mut host_prefix = Vec::with_capacity(row.tokens.len());
                    host_prefix.push(row.tokens[0]);
                    if draft_len > 0 {
                        let vals = dev_ids.astype(DType::Int32)?.to_int32()?;
                        host_prefix.extend(vals.iter().map(|&id| id as u32));
                    }
                    timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
                    (full_verify_ids(&host_prefix, &drafted)?, None)
                }
            }
        } else {
            let drafted = inner
                .dflash2_states
                .seq_lanes
                .get_mut(&row.seq_id)
                .ok_or_else(|| missing_lane(row.seq_id))?
                .drafted
                .take();
            let ids = if row.tokens.len() == DFLASH2_VERIFY_ROWS {
                timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
                row.tokens.clone()
            } else {
                let drafted = match drafted {
                    Some(drafted) => drafted.host()?,
                    None => {
                        let draft = inner.dflash2.as_ref().ok_or_else(missing_draft)?;
                        let ring = &mut inner
                            .dflash2_states
                            .seq_lanes
                            .get_mut(&row.seq_id)
                            .ok_or_else(|| missing_lane(row.seq_id))?
                            .ring;
                        draft_greedy_block(
                            draft,
                            &inner.embedding,
                            inner.lm_head.as_ref(),
                            ring,
                            row.tokens[0],
                        )?
                    }
                };
                timeline::lane_mark(row.seq_id, Mark::ProposalReadback);
                full_verify_ids(&row.tokens, &drafted)?
            };
            (ids, None)
        };

        timeline::lane_mark(row.seq_id, Mark::VerifyInput);
        let adapter = inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("DFlash2 verify has no paged adapter"))?;
        adapter
            .activate_request(row.seq_id)
            .map_err(Error::from_reason)?;
        super::paged_forward::require_verify_chunk(full_tokens.len(), adapter, window)?;
        timeline::lane_mark(row.seq_id, Mark::VerifyReserve);
        full_rows.push(ScheduledVerifyRow {
            seq_id: row.seq_id,
            first_position: row.first_position,
            tokens: full_tokens,
            speculative: true,
        });
        full_device_drafts.push(full_dev);
    }

    let dev_refs: Vec<Option<&MxArray>> = full_device_drafts.iter().map(Option::as_ref).collect();
    let logits = LaneVerify(inner).verify_scheduled_rows_device(&full_rows, &dev_refs, false)?;
    let mut parts = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let start = full_rows[..index]
            .iter()
            .map(|row| row.tokens.len())
            .sum::<usize>() as i64;
        parts.push(logits.slice_axis(0, start, start + row.tokens.len() as i64)?);
    }
    let packed = MxArray::concatenate_many(parts.iter().collect(), Some(0))?;
    for row in rows {
        timeline::lane_mark(row.seq_id, Mark::VerifyGraph);
    }
    Ok(packed)
}

/// Patch placeholder (`u32::MAX`) verify token records for `seq_id` with real
/// host token IDs (`[anchor, draft_0, ...]`) after the single verify+accept
/// sync and before [`commit`]. Short rows (`len < 8`) are completed from the
/// lane's saved full draft block so all 8 open-ticket placeholder slots match.
pub(crate) fn patch_verify_tokens(
    inner: &mut Qwen35Inner,
    seq_id: u32,
    tokens: &[u32],
) -> Result<()> {
    if tokens.len() == DFLASH2_VERIFY_ROWS {
        if let Some(lane) = inner.dflash2_states.seq_lanes.get_mut(&seq_id) {
            lane.drafted = None;
        }
        return LaneVerify(inner).patch_scheduled_verify_tokens(seq_id, tokens);
    }
    let drafted = inner
        .dflash2_states
        .seq_lanes
        .get_mut(&seq_id)
        .ok_or_else(|| missing_lane(seq_id))?
        .drafted
        .take()
        .ok_or_else(|| {
            Error::from_reason(format!(
                "scheduled DFlash2 patch_verify_tokens for seq {seq_id}: missing tail draft for row width {}",
                tokens.len()
            ))
        })?
        .host()?;
    let full = full_verify_ids(tokens, &drafted)?;
    LaneVerify(inner).patch_scheduled_verify_tokens(seq_id, &full)
}

/// Compute `(boundary, delta)` if committing `keep > 0` rows for `seq` crosses
/// a KV block boundary with a complete contiguous `seq_windows[seq]` at `prev`.
fn crossed_decode_boundary(inner: &Qwen35Inner, seq: u32, keep: usize) -> Option<(usize, usize)> {
    if keep == 0 || !inner.dflash2_replay_state_exact() {
        return None;
    }
    let block_size = inner
        .paged_adapter
        .as_ref()
        .map_or(0, PagedKVCacheAdapter::block_size) as usize;
    if block_size == 0 {
        return None;
    }
    if !inner
        .dflash2_states
        .turns
        .get(&seq)
        .is_some_and(|turn| turn.reuse)
    {
        return None;
    }
    let prev = inner
        .dflash2_states
        .seq_lanes
        .get(&seq)
        .and_then(|lane| usize::try_from(lane.next_position).ok())?;
    let next = prev + keep;
    let boundary = (next / block_size) * block_size;
    let delta = boundary.saturating_sub(prev);
    let win_ok = boundary > prev
        && delta <= DFLASH2_VERIFY_ROWS
        && inner
            .dflash2_states
            .seq_windows
            .get(&seq)
            .is_some_and(|win| {
                u32::try_from(prev).ok() == Some(win.end())
                    && u32::try_from(boundary)
                        .ok()
                        .is_some_and(|b| win.begin() <= b.saturating_sub(win.slots()))
            });
    win_ok.then_some((boundary, delta))
}

/// Flush optional `seq_windows` arrays for committed lanes in a barrier
/// separate from the mandatory GDN + draft-ring commit barrier. If the batched
/// flush fails, isolate the fault per lane so healthy peers keep their windows
/// and decode waves never fail because of optional checkpoint window state.
pub(crate) fn flush_optional_decode_windows(inner: &mut Qwen35Inner, seqs: &[u32]) {
    if seqs.is_empty() {
        return;
    }
    if seqs.len() > 1 {
        let mut owned: Vec<MxArray> = Vec::new();
        for &seq in seqs {
            if let Some(window) = inner.dflash2_states.seq_windows.get(&seq) {
                let mut arrays: Vec<&MxArray> = Vec::new();
                window.collect_arrays(&mut arrays);
                for arr in arrays {
                    if !arr.is_available() {
                        owned.push(arr.clone());
                    }
                }
            }
        }
        if owned.is_empty() {
            return;
        }
        let refs: Vec<&MxArray> = owned.iter().collect();
        if MxArray::flush_graph_barrier_with_context(&refs, "scheduled_dflash2_commit_windows")
            .is_ok()
        {
            return;
        }
    }
    // Single-lane path or batched-window fault isolation: evaluate each lane's
    // window independently and replace ONLY the lane(s) whose window buffer
    // failed with a fresh materialized buffer (`end = 0`) so the next cycle
    // recovers cleanly without retaining a broken lazy graph node or failing
    // healthy peers.
    let mut failed = 0u64;
    for &seq in seqs {
        let eval_err = inner
            .dflash2_states
            .seq_windows
            .get(&seq)
            .and_then(|window| window.eval().err());
        if let Some(err) = eval_err {
            tracing::warn!(
                target: "mlx_core::inference",
                "scheduled DFlash2 seq {seq} optional draft window flush failed (replacing window): {err}"
            );
            inner.dflash2_states.seq_windows.remove(&seq);
            if let Some(draft) = inner.dflash2.as_ref()
                && let Ok(fresh) = draft.config.context_window()
            {
                inner.dflash2_states.seq_windows.insert(seq, fresh);
            }
            failed += 1;
        }
    }
    inner
        .dflash2_states
        .counters
        .checkpoint_publication_failures += failed;
}

/// Closes each lane's verify keeping `keep` rows (cursor, GDN parity, ring
/// append of the kept taps), then flushes all kept lanes' newly mutated cache
/// and ring arrays in ONE checked batched graph barrier (safe on CUDA and
/// propagates Metal errors).
pub(crate) fn commit(
    inner: &mut Qwen35Inner,
    rows: &[ScheduledVerifyCommit],
) -> Result<Vec<Result<()>>> {
    // In a multi-lane wave, pre-lease any already-stored boundary checkpoint
    // that a lane is about to deduplicate BEFORE any earlier lane in the wave
    // runs governor reservation/retry retirement.
    if rows.len() > 1 {
        for row in rows {
            if let Some((boundary, _)) = crossed_decode_boundary(inner, row.seq_id, row.keep) {
                super::dflash2_turn::pre_lease_scheduled_decode_dedup(inner, row.seq_id, boundary);
            }
        }
    }
    let results = match LaneVerify(inner).commit_scheduled_rows(rows) {
        Ok(results) => results,
        Err(err) => {
            for row in rows {
                super::dflash2_turn::release_pending_dedup_checkpoint(inner, row.seq_id);
            }
            return Err(err);
        }
    };
    let mut owned: Vec<MxArray> = Vec::new();
    let mut kept_seqs: Vec<u32> = Vec::new();
    for (row, result) in rows.iter().zip(&results) {
        // Every lane's same-wave dedup lease must be consumed by
        // `dedup_scheduled_decode_checkpoint` during tap commit; release any
        // leftover lease on error, zero-keep, or skipped window update.
        super::dflash2_turn::release_pending_dedup_checkpoint(inner, row.seq_id);
        if result.is_err() || row.keep == 0 {
            continue;
        }
        kept_seqs.push(row.seq_id);
        HybridSchedulerBackend::activate_paged_seq(inner, row.seq_id)?;
        let mut arrays: Vec<&MxArray> = Vec::new();
        crate::models::forward::CollectCacheArrays::collect_arrays(&inner.caches, &mut arrays);
        if let Some(lane) = inner.dflash2_states.seq_lanes.get(&row.seq_id) {
            lane.ring.collect_arrays(&mut arrays);
        }
        for arr in arrays {
            if !arr.is_available() {
                owned.push(arr.clone());
            }
        }
    }
    if !owned.is_empty() {
        let refs: Vec<&MxArray> = owned.iter().collect();
        MxArray::flush_graph_barrier_with_context(&refs, "scheduled_dflash2_commit")?;
    }
    flush_optional_decode_windows(inner, &kept_seqs);
    Ok(results)
}

/// `seq`'s lane ends: an open wave closes (every row keeps 0), the lane's
/// pending rows fold into the sequence's cells while they live, and its ring
/// goes idle. Whatever reads those cells next (the turn end's history
/// checkpoint and parked owner state, or a scheduled AR continuation) reads
/// the frontier.
pub(crate) fn end_lane(inner: &mut Qwen35Inner, seq: u32) {
    timeline::end_lane(seq);
    super::dflash2_turn::release_pending_dedup_checkpoint(inner, seq);
    if !inner.dflash2_states.seq_lanes.contains_key(&seq) {
        return;
    }
    // A sequence the pool already released has no rows left to roll back.
    let _ = retract_open_wave(inner);
    inner.settle_scheduled_lane(seq);
    if let Some(lane) = inner.dflash2_states.seq_lanes.get(&seq) {
        let fields = format!(
            "{} planes_calls={} wave_planes_calls={}",
            lane.verifies.fields(),
            lane.planes_calls,
            lane.wave_planes_calls
        );
        tracing::info!("Qwen3.8 DFlash2 lane end: seq={seq} {fields}");
        crate::inference_trace::write(format_args!(
            "[MLX_TRACE] qwen3.5-dense dflash2_lane_end seq={seq} {fields}"
        ));
    }
    inner.dflash2_states.release_lane(seq);
}

/// Retracts the lanes' open verify wave: every row keeps 0.
pub(crate) fn retract_open_wave(inner: &mut Qwen35Inner) -> Result<()> {
    match inner.dflash2_states.lane_batch.take() {
        Some(batch) => LaneVerify(inner).retract_verify_batch(batch),
        None => Ok(()),
    }
}

/// Points `seq`'s cache slots back at its lane's current cell: a verify
/// left them on the cell it folded into, which a zero keep does not adopt.
fn restore_views(inner: &mut Qwen35Inner, seq: u32) -> Result<()> {
    HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
    let caches = inner
        .caches
        .as_mut()
        .ok_or_else(|| Error::from_reason("scheduled DFlash2 target caches are absent"))?;
    inner
        .dflash2_states
        .seq_lanes
        .get(&seq)
        .and_then(|lane| lane.gdn.as_ref())
        .ok_or_else(super::dflash2_decode::missing_cells)?
        .apply_views(caches)
}

/// Paged cache facade for scheduled DFlash2 verification, supporting
/// `patch_recorded_tokens` for device-resident verify cycles.
struct DFlash2Cache<'a>(Option<&'a mut PagedKVCacheAdapter>);

impl DFlash2Cache<'_> {
    fn adapter(&mut self) -> std::result::Result<&mut PagedKVCacheAdapter, String> {
        self.0
            .as_deref_mut()
            .ok_or_else(|| "scheduled DFlash2 has no paged adapter".into())
    }
}

impl SpecPagedCache for DFlash2Cache<'_> {
    fn reserve_lookahead(&mut self, seq: u32, rows: usize) -> std::result::Result<bool, String> {
        match self.adapter()?.reserve_rows_for(
            seq,
            u32::try_from(rows).map_err(|_| "DFlash2 reservation overflow")?,
        ) {
            Ok(_) => Ok(true),
            Err(error) if error.starts_with("context_length_exceeded:") => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn record_rows(&mut self, seq: u32, tokens: &[u32]) -> std::result::Result<(), String> {
        self.adapter()?.record_tokens_for(seq, tokens)
    }

    fn patch_recorded_tokens(
        &mut self,
        seq: u32,
        tokens: &[u32],
    ) -> std::result::Result<(), String> {
        let adapter = self.adapter()?;
        adapter.activate_request(seq)?;
        adapter.patch_last_recorded_tokens(tokens)
    }

    fn rollback_rows(&mut self, seq: u32, rows: usize) -> std::result::Result<(), String> {
        let adapter = self.adapter()?;
        if adapter.eval_pending_pool_writes().is_err() {
            adapter.discard_pending_pool_writes();
        }
        adapter.rollback_last_tokens_for(
            seq,
            u32::try_from(rows).map_err(|_| "DFlash2 rollback overflow")?,
        )
    }

    fn frontier(&self, seq: u32) -> Option<SpecFrontier> {
        self.0
            .as_deref()?
            .current_token_count_for(seq)
            .map(|n| SpecFrontier {
                attn_tokens: u64::from(n),
                recurrent_tokens: None,
            })
    }

    fn settle_committed(&mut self, seq: u32, tokens: u64) -> std::result::Result<(), String> {
        if self
            .frontier(seq)
            .is_none_or(|frontier| frontier.attn_tokens != tokens)
        {
            return Err("scheduled DFlash2 settlement frontier mismatch".into());
        }
        Ok(())
    }

    fn settle_captures_durable_state(&self) -> bool {
        false
    }
}

/// Whether `seq` is actively tracking its 4-bit draft context window during
/// decode for rolling block-boundary checkpoint capture.
fn wants_decode_window_update(inner: &Qwen35Inner, seq: u32) -> bool {
    inner
        .dflash2_states
        .turns
        .get(&seq)
        .is_some_and(|turn| turn.reuse)
        && inner.dflash2_states.seq_windows.contains_key(&seq)
}

/// Update `seq_windows[seq]` with `fused_keep` (`[1, keep, hidden]`) at `prev`,
/// and execute any claimed [`PendingBoundary`] action (deduplicating an
/// existing entry or detaching an exact window snapshot at `boundary` and
/// publishing a rolling decode `StateClass::Checkpoint` under its governor
/// reservation).
fn record_decode_window_and_checkpoint(
    inner: &mut Qwen35Inner,
    seq: u32,
    prev: i32,
    keep: usize,
    fused_keep: &MxArray,
    pending_boundary: Option<PendingBoundary>,
) {
    if keep == 0
        || !inner
            .dflash2_states
            .turns
            .get(&seq)
            .is_some_and(|turn| turn.reuse)
    {
        super::dflash2_turn::release_pending_dedup_checkpoint(inner, seq);
        return;
    }
    let Ok(prev_u32) = u32::try_from(prev) else {
        super::dflash2_turn::release_pending_dedup_checkpoint(inner, seq);
        return;
    };
    enum PostWindowAction {
        None,
        ReleaseDedup,
        Dedup(super::dflash2_state::store::EntryId),
        Publish {
            boundary: usize,
            linear: Vec<super::layer_cache::Qwen3_5LayerCache>,
            window_snap: super::draft_context::DraftContextWindow,
            reservation: Option<crate::engine::governor::governor::Reservation<'static>>,
        },
    }
    let mut capture_failed = false;
    let action = {
        let Some(win) = inner.dflash2_states.seq_windows.get_mut(&seq) else {
            super::dflash2_turn::release_pending_dedup_checkpoint(inner, seq);
            return;
        };
        if win.end() != prev_u32 {
            // A transient error on an earlier cycle left `win` behind the
            // ring's committed position: restart at `prev_u32` and store this
            // cycle's taps so rolling decode checkpoint capture recovers
            // automatically once a full window has accumulated.
            if matches!(pending_boundary, Some(PendingBoundary::Capture { .. })) {
                capture_failed = true;
            }
            drop(pending_boundary);
            win.restart(prev_u32);
            if let Err(err) = win.store_rows(fused_keep, prev_u32) {
                tracing::warn!(
                    target: "mlx_core::inference",
                    "scheduled DFlash2 seq {seq} draft window recovery at {prev_u32} failed: {err}"
                );
            }
            PostWindowAction::ReleaseDedup
        } else {
            match pending_boundary {
                Some(PendingBoundary::Dedup(id)) => {
                    if let Err(err) = win.store_rows(fused_keep, prev_u32) {
                        tracing::warn!(
                            target: "mlx_core::inference",
                            "scheduled DFlash2 seq {seq} draft window update at {prev_u32} failed: {err}"
                        );
                    }
                    PostWindowAction::Dedup(id)
                }
                Some(PendingBoundary::Capture {
                    boundary,
                    delta,
                    linear,
                    reservation,
                }) if delta > 0 && delta <= keep => {
                    let head_res = if delta == keep {
                        win.store_rows(fused_keep, prev_u32)
                    } else {
                        fused_keep
                            .slice_axis(1, 0, delta as i64)
                            .and_then(|head| win.store_rows(&head, prev_u32))
                    };
                    match head_res {
                        Ok(()) => {
                            let snap_res = win.detach_snapshot();
                            let tail_res = if delta < keep {
                                fused_keep
                                    .slice_axis(1, delta as i64, keep as i64)
                                    .and_then(|tail| win.store_rows(&tail, boundary as u32))
                            } else {
                                Ok(())
                            };
                            if let Err(err) = &tail_res {
                                tracing::warn!(
                                    target: "mlx_core::inference",
                                    "scheduled DFlash2 seq {seq} draft window tail update at {boundary} failed: {err}"
                                );
                            }
                            match snap_res {
                                Ok(window_snap) => PostWindowAction::Publish {
                                    boundary,
                                    linear,
                                    window_snap,
                                    reservation,
                                },
                                Err(err) => {
                                    drop(reservation);
                                    capture_failed = true;
                                    tracing::warn!(
                                        target: "mlx_core::inference",
                                        "scheduled DFlash2 seq {seq} draft window snapshot at {boundary} failed: {err}"
                                    );
                                    PostWindowAction::None
                                }
                            }
                        }
                        Err(err) => {
                            drop(reservation);
                            capture_failed = true;
                            tracing::warn!(
                                target: "mlx_core::inference",
                                "scheduled DFlash2 seq {seq} draft window head update at {prev_u32} failed: {err}"
                            );
                            PostWindowAction::None
                        }
                    }
                }
                _ => {
                    if let Err(err) = win.store_rows(fused_keep, prev_u32) {
                        tracing::warn!(
                            target: "mlx_core::inference",
                            "scheduled DFlash2 seq {seq} draft window update at {prev_u32} failed: {err}"
                        );
                    }
                    PostWindowAction::None
                }
            }
        }
    };
    if capture_failed {
        inner
            .dflash2_states
            .counters
            .checkpoint_publication_failures += 1;
    }
    match action {
        PostWindowAction::None => {}
        PostWindowAction::ReleaseDedup => {
            super::dflash2_turn::release_pending_dedup_checkpoint(inner, seq);
        }
        PostWindowAction::Dedup(id) => {
            super::dflash2_turn::dedup_scheduled_decode_checkpoint(inner, seq, id);
        }
        PostWindowAction::Publish {
            boundary,
            linear,
            window_snap,
            reservation,
        } => {
            if let Err(err) = super::dflash2_turn::publish_scheduled_decode_checkpoint(
                inner,
                seq,
                boundary,
                linear,
                window_snap,
                reservation,
            ) {
                tracing::warn!(
                    target: "mlx_core::inference",
                    "scheduled DFlash2 seq {seq} decode checkpoint publication at {boundary} failed: {err}"
                );
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only one-shot fault injection for the optional window tap slice in
    /// `append_single_lane_taps` after the ring append has already committed.
    pub(crate) static FAIL_OPTIONAL_TAP_SLICE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Append one dense Qwen3.8 lane's kept taps, using full-width 8-row NAX
/// projection for `keep in 2..=8` (matching `Qwen35DFlash2Stepper::append_tapped`).
/// When `return_fused` is true, returns the already-computed `[1, keep, hidden]`
/// fused context without calling `fuse_context` a second time.
fn append_single_lane_taps(
    draft: &DFlash2Model,
    lane: &mut DraftLane,
    tapped: &[MxArray],
    kept: &[u32],
    return_fused: bool,
) -> Result<Option<MxArray>> {
    let keep = kept.len();
    let full_width = (2..=DFLASH2_VERIFY_ROWS).contains(&keep)
        && draft.config.block_size == DFLASH2_DRAFT_PROPOSALS
        && lane.next_position == lane.ring.logical_len()
        && draft.validate_context_for_append(&lane.ring, keep).is_ok()
        && tapped
            .first()
            .is_some_and(|hidden| hidden.shape_at(1).is_ok_and(|rows| rows == 8));
    if full_width {
        let fused = draft.fuse_context(tapped)?;
        lane.ring
            .append_full_width_prefix(draft, &fused, lane.next_position, kept)?;
        lane.next_position = lane.next_position.saturating_add(keep as i32);
        let kept_fused = if return_fused {
            let slice_res = {
                #[cfg(test)]
                if FAIL_OPTIONAL_TAP_SLICE.with(|f| f.replace(false)) {
                    Err(Error::from_reason("injected optional tap slice failure"))
                } else {
                    fused.slice_axis(1, 0, keep as i64)
                }
                #[cfg(not(test))]
                {
                    fused.slice_axis(1, 0, keep as i64)
                }
            };
            match slice_res {
                Ok(sliced) => Some(sliced),
                Err(err) => {
                    // The ring append and `next_position` already committed;
                    // treat an error slicing solely for the optional draft
                    // context window as a per-lane window skip so the next
                    // cycle restarts and recovers the window without failing
                    // decode.
                    tracing::warn!(
                        target: "mlx_core::inference",
                        "scheduled DFlash2 optional fused tap slice (keep={keep}) failed: {err}"
                    );
                    None
                }
            }
        } else {
            None
        };
        return Ok(kept_fused);
    }
    if return_fused {
        let keep_i64 = keep as i64;
        let sliced = tapped
            .iter()
            .map(|hidden| hidden.slice_axis(1, 0, keep_i64))
            .collect::<Result<Vec<_>>>()?;
        let fused = draft.fuse_context(&sliced)?;
        lane.ring.append(draft, &fused, lane.next_position, kept)?;
        lane.next_position = lane.next_position.saturating_add(keep as i32);
        return Ok(Some(fused));
    }
    lane.append_kept(draft, tapped, kept)?;
    Ok(None)
}

struct LaneVerify<'a>(&'a mut Qwen35Inner);

impl LaneVerify<'_> {
    fn run_packed_target_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let inner = &mut *self.0;
        let tap_layers = inner
            .dflash2
            .as_ref()
            .ok_or_else(missing_draft)?
            .config
            .target_layers
            .clone();
        let drafting = rows
            .iter()
            .any(|(row, _)| inner.dflash2_states.seq_lanes.contains_key(&row.seq_id));
        // Only the last lane's release drops the limit.
        if drafting && inner.dflash2_states.lane_decode_limit.is_none() {
            let window = inner.pool_context_limit();
            inner.dflash2_states.lane_decode_limit =
                Some(crate::cache_limit::coordinator().push_decode_limit(
                    crate::cache_limit::decode_cache_limit(
                        super::dflash2_decode::pool_verify_cycle_bytes(
                            &inner.config,
                            u64::from(window),
                        ),
                    ),
                ));
        }

        // Build per-lane `[8]` Uint32 device arrays `[anchor, device_draft_ids..]`
        // for any lane supplied with device-resident draft IDs.
        let mut lane_device_ids: Vec<Option<MxArray>> = Vec::with_capacity(rows.len());
        for ((_, host_ids), &dev_opt) in rows.iter().zip(device_draft_ids) {
            if let Some(dev_drafts) = dev_opt {
                let anchor = MxArray::from_uint32(&[host_ids[0]], &[1])?;
                let drafts_u32 = dev_drafts.astype(DType::Uint32)?;
                let full_dev = MxArray::concatenate(&anchor, &drafts_u32, 0)?;
                lane_device_ids.push(Some(full_dev));
            } else {
                lane_device_ids.push(None);
            }
        }

        let tiled = inner.config.qwen35_gguf_gdn_layout.as_deref() == Some("tiled");
        let mut outputs: Vec<Option<MxArray>> = rows.iter().map(|_| None).collect();
        for group in wave_groups(inner, rows) {
            let logits = run_wave(inner, rows, &lane_device_ids, &group, &tap_layers, tiled)?;
            for (index, logits) in group.into_iter().zip(logits) {
                outputs[index] = Some(logits.transpose(Some(&[1, 0, 2]))?);
            }
        }
        for (index, ((row, ids), output)) in rows.iter().zip(outputs.iter_mut()).enumerate() {
            if output.is_some() {
                continue;
            }
            let seq = row.seq_id;
            if !inner.dflash2_states.seq_lanes.contains_key(&seq) {
                let (logits, before) =
                    inner.run_recorded_decode_row(seq, ids[0], row.first_logical_position)?;
                inner.dflash2_states.peer_cells.insert(seq, before);
                *output = Some(logits.transpose(Some(&[1, 0, 2]))?);
                continue;
            }
            HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
            let rope_deltas = 0;
            let caches = inner
                .caches
                .as_mut()
                .ok_or_else(|| Error::from_reason("scheduled DFlash2 target caches are absent"))?;
            let lane = inner
                .dflash2_states
                .seq_lanes
                .get_mut(&seq)
                .ok_or_else(|| missing_lane(seq))?;
            // The prefill left the sequence's GDN state in its slots: pack
            // it once into the lane's current cell.
            if lane.gdn.is_none() {
                let gdn = GdnStateBlobs::pack(caches, tiled)?.ok_or_else(unpacked_cells)?;
                gdn.apply_views(caches)?;
                lane.gdn = Some(gdn);
            }
            let gdn = inner
                .dflash2_states
                .seq_lanes
                .get(&seq)
                .and_then(|lane| lane.gdn.as_ref())
                .ok_or_else(super::dflash2_decode::missing_cells)?;
            let adapter = inner
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("DFlash2 verify has no paged adapter"))?;
            let mut tape = Vec::new();
            let planes_before = crate::models::quantized_linear::planes_calls();
            let verify_input = match lane_device_ids[index].as_ref() {
                Some(dev) => VerifyInput::Device {
                    ids: dev,
                    rows: ids.len(),
                },
                None => VerifyInput::Host(ids),
            };
            let (logits, tapped) = run_recorded_dflash2_verify_step_input(
                verify_input,
                &inner.embedding,
                &mut inner.layers,
                caches,
                &inner.final_norm,
                &inner.lm_head,
                &inner.layer_kinds,
                adapter,
                &mut tape,
                rope_deltas,
                &tap_layers,
                gdn,
            )?;
            let lane = inner
                .dflash2_states
                .seq_lanes
                .get_mut(&seq)
                .ok_or_else(|| missing_lane(seq))?;
            lane.open = Some(OpenVerify {
                tape,
                tapped,
                ids: ids.clone(),
                lanes: 1,
                planes_calls: crate::models::quantized_linear::planes_calls() - planes_before,
                pending_boundary: None,
            });
            *output = Some(logits.transpose(Some(&[1, 0, 2]))?);
        }
        let outputs = outputs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::from_reason("scheduled DFlash2 verify left a row unrun"))?;
        Ok((
            MxArray::concatenate_many(outputs.iter().collect(), Some(0))?,
            Vec::new(),
        ))
    }
}

impl ScheduledDraftVerify for LaneVerify<'_> {
    type Cache<'a>
        = DFlash2Cache<'a>
    where
        Self: 'a;

    fn verify_cache(&mut self) -> Self::Cache<'_> {
        DFlash2Cache(self.0.paged_adapter.as_mut())
    }

    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
        self.0.dflash2_states.lane_batch.take()
    }

    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
        self.0.dflash2_states.lane_batch = Some(batch);
    }

    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()> {
        if !row.speculative {
            if row.tokens.len() != 1 || self.0.dflash2_states.seq_lanes.contains_key(&row.seq_id) {
                return Err(Error::from_reason(
                    "scheduled DFlash2 peer/verify row mismatch",
                ));
            }
            return Ok(());
        }
        let lane = self
            .0
            .dflash2_states
            .seq_lanes
            .get(&row.seq_id)
            .ok_or_else(|| missing_lane(row.seq_id))?;
        if !row.speculative
            || row.tokens.len() != DFLASH2_VERIFY_ROWS
            || lane.open.is_some()
            || i64::from(lane.next_position) != i64::from(row.first_position)
        {
            return Err(Error::from_reason(
                "scheduled DFlash2 lane/verify row mismatch",
            ));
        }
        Ok(())
    }

    fn run_packed_target(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let all_none = vec![None; rows.len()];
        self.run_packed_target_inner(rows, &all_none)
    }

    fn run_packed_target_device(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        if greedy_argmax {
            return Err(Error::from_reason(
                "scheduled Qwen3.8 DFlash2 does not support greedy_argmax verify",
            ));
        }
        if device_draft_ids.iter().all(Option::is_none) {
            return self.run_packed_target(rows);
        }
        self.run_packed_target_inner(rows, device_draft_ids)
    }

    fn on_patch_verify_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        if let Some(lane) = self.0.dflash2_states.seq_lanes.get_mut(&seq_id)
            && let Some(open) = lane.open.as_mut()
        {
            open.ids = tokens.to_vec();
        }
        Ok(())
    }

    fn commit_target_state(&mut self, seq: u32, keep: usize) -> Result<()> {
        timeline::lane_mark(seq, Mark::CommitKv);
        if let Some(before) = self.0.dflash2_states.peer_cells.remove(&seq) {
            if keep == 0 {
                return self.0.reinstate_scheduled_recurrent(seq, before);
            }
            return Ok(());
        }
        if keep == 0 {
            if let Some(lane) = self.0.dflash2_states.seq_lanes.get_mut(&seq) {
                lane.open = None;
            }
            super::dflash2_turn::release_pending_dedup_checkpoint(self.0, seq);
            return restore_views(self.0, seq);
        }
        let crossed_boundary = crossed_decode_boundary(self.0, seq, keep);
        let boundary_claim = crossed_boundary.map(|(boundary, delta)| {
            (
                boundary,
                delta,
                super::dflash2_turn::claim_scheduled_decode_checkpoint(self.0, seq, boundary),
            )
        });
        let needs_caches = self
            .0
            .dflash2_states
            .seq_lanes
            .get(&seq)
            .and_then(|lane| lane.gdn.as_ref())
            .is_some_and(GdnStateBlobs::uses_cuda_cells);
        if needs_caches {
            HybridSchedulerBackend::activate_paged_seq(self.0, seq)?;
        }
        let seq_caches = if self.0.active_scheduled_seq == Some(seq) {
            self.0.caches.as_deref()
        } else {
            self.0.scheduled_recurrent.live(seq).map(Vec::as_slice)
        };
        let lane = self
            .0
            .dflash2_states
            .seq_lanes
            .get_mut(&seq)
            .ok_or_else(|| missing_lane(seq))?;
        let tape = lane
            .open
            .as_mut()
            .map(|open| std::mem::take(&mut open.tape))
            .ok_or_else(|| Error::from_reason("scheduled DFlash2 commit has no GDN tape"))?;
        let gdn = lane
            .gdn
            .as_mut()
            .ok_or_else(super::dflash2_decode::missing_cells)?;
        let mut snapshot_failed = false;
        let pending_boundary = match boundary_claim {
            Some((_, _, super::dflash2_turn::DecodeBoundaryClaim::AlreadyStored(id))) => {
                Some(PendingBoundary::Dedup(id))
            }
            Some((
                boundary,
                delta,
                super::dflash2_turn::DecodeBoundaryClaim::Admitted(reservation),
            )) => {
                if let Some(caches) = seq_caches {
                    match gdn.snapshot_after_prefix(caches, &tape, delta) {
                        Ok(linear) => Some(PendingBoundary::Capture {
                            boundary,
                            delta,
                            linear,
                            reservation,
                        }),
                        Err(err) => {
                            drop(reservation);
                            snapshot_failed = true;
                            tracing::warn!(
                                target: "mlx_core::inference",
                                "scheduled DFlash2 seq {seq} boundary GDN snapshot at {boundary} failed: {err}"
                            );
                            None
                        }
                    }
                } else {
                    drop(reservation);
                    None
                }
            }
            Some((_, _, super::dflash2_turn::DecodeBoundaryClaim::Refused)) | None => None,
        };
        if needs_caches {
            let caches = seq_caches
                .ok_or_else(|| Error::from_reason("scheduled DFlash2 target caches are absent"))?;
            gdn.retain_from_caches(&tape, keep, caches)?;
        } else {
            gdn.retain(&tape, keep)?;
        }
        if let Some(open) = lane.open.as_mut() {
            open.pending_boundary = pending_boundary;
        }
        if snapshot_failed {
            self.0
                .dflash2_states
                .counters
                .checkpoint_publication_failures += 1;
        }
        timeline::lane_mark(seq, Mark::CommitGdn);
        Ok(())
    }

    fn abort_target_state(&mut self, seq: u32) {
        super::dflash2_turn::release_pending_dedup_checkpoint(self.0, seq);
        if let Some(before) = self.0.dflash2_states.peer_cells.remove(&seq) {
            // A peer whose cells cannot go back fails its turn with the
            // failure that aborts it.
            let _ = self.0.reinstate_scheduled_recurrent(seq, before);
            return;
        }
        let verified = self
            .0
            .dflash2_states
            .seq_lanes
            .get_mut(&seq)
            .and_then(|lane| lane.open.take())
            .is_some();
        // The failure that aborts this lane fails its turn; the slots only
        // matter to a lane that lives on. Mid-forward failures in single-lane
        // and wave verify already drain and restore committed views in place
        // without changing `active_scheduled_seq`.
        if verified {
            crate::array::synchronize();
            let _ = restore_views(self.0, seq);
        }
    }

    fn append_committed_taps(&mut self, seq: u32, _taps: &[MxArray], keep: usize) -> Result<()> {
        let mut open = self
            .0
            .dflash2_states
            .seq_lanes
            .get_mut(&seq)
            .ok_or_else(|| missing_lane(seq))?
            .open
            .take()
            .ok_or_else(|| Error::from_reason("scheduled DFlash2 commit has no target taps"))?;
        let kept = open.ids.get(..keep).ok_or_else(|| {
            Error::from_reason("scheduled DFlash2 keeps more rows than it verified")
        })?;
        let return_fused = wants_decode_window_update(self.0, seq);
        let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
        let lane = self
            .0
            .dflash2_states
            .seq_lanes
            .get_mut(&seq)
            .ok_or_else(|| missing_lane(seq))?;
        let prev = lane.next_position;
        let fused_keep = append_single_lane_taps(draft, lane, &open.tapped, kept, return_fused)?;
        lane.verifies.record(open.lanes);
        lane.planes_calls += open.planes_calls;
        if open.lanes > 1 {
            lane.wave_planes_calls += open.planes_calls;
        }
        timeline::lane_mark(seq, Mark::CommitRing);
        if let Some(fused_keep) = fused_keep {
            record_decode_window_and_checkpoint(
                self.0,
                seq,
                prev,
                keep,
                &fused_keep,
                open.pending_boundary.take(),
            );
        } else {
            if matches!(open.pending_boundary, Some(PendingBoundary::Capture { .. })) {
                self.0
                    .dflash2_states
                    .counters
                    .checkpoint_publication_failures += 1;
            }
            super::dflash2_turn::release_pending_dedup_checkpoint(self.0, seq);
        }
        Ok(())
    }

    fn supports_batched_append_taps(&self) -> bool {
        true
    }

    fn append_committed_taps_batch(
        &mut self,
        items: &[(u32, &[MxArray], usize)],
    ) -> Vec<Result<()>> {
        if items.len() <= 1 {
            return items
                .iter()
                .map(|&(seq, taps, keep)| self.append_committed_taps(seq, taps, keep))
                .collect();
        }
        let Some(draft_taps_len) = self
            .0
            .dflash2
            .as_ref()
            .map(|draft| draft.config.target_layers.len())
        else {
            return (0..items.len()).map(|_| Err(missing_draft())).collect();
        };

        struct ExtractedTap {
            orig_idx: usize,
            seq: u32,
            lane: DraftLane,
            open: OpenVerify,
            keep: usize,
            batch_eligible: bool,
        }

        let mut results: Vec<Option<Result<()>>> = (0..items.len()).map(|_| None).collect();
        let mut extracted: Vec<ExtractedTap> = Vec::with_capacity(items.len());
        for (i, &(seq, _, keep)) in items.iter().enumerate() {
            match self.0.dflash2_states.seq_lanes.remove(&seq) {
                None => results[i] = Some(Err(missing_lane(seq))),
                Some(mut lane) => {
                    let Some(open) = lane.open.take() else {
                        self.0.dflash2_states.seq_lanes.insert(seq, lane);
                        results[i] = Some(Err(Error::from_reason(
                            "scheduled DFlash2 commit has no target taps",
                        )));
                        continue;
                    };
                    if keep == 0 {
                        self.0.dflash2_states.seq_lanes.insert(seq, lane);
                        results[i] = Some(Ok(()));
                        continue;
                    }
                    let validate = (|| -> Result<bool> {
                        let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
                        if open.ids.len() < keep {
                            return Err(Error::from_reason(
                                "scheduled DFlash2 keeps more rows than it verified",
                            ));
                        }
                        if open.tapped.len() != draft_taps_len || draft_taps_len == 0 {
                            return Err(Error::from_reason(format!(
                                "scheduled DFlash2 commit expected {draft_taps_len} taps, got {}",
                                open.tapped.len()
                            )));
                        }
                        for tap in &open.tapped {
                            let rows = tap.shape_at(1)? as usize;
                            if rows < keep {
                                return Err(Error::from_reason(format!(
                                    "scheduled DFlash2 commit keep={keep} exceeds tap rows {rows}"
                                )));
                            }
                        }
                        let keep_i32 = i32::try_from(keep).map_err(|_| {
                            Error::from_reason("scheduled DFlash2 commit keep overflow")
                        })?;
                        lane.next_position.checked_add(keep_i32).ok_or_else(|| {
                            Error::from_reason("scheduled DFlash2 context position overflow")
                        })?;
                        let batch_eligible = lane.ring.logical_len() == lane.next_position
                            && draft.validate_context_for_append(&lane.ring, keep).is_ok();
                        Ok(batch_eligible)
                    })();
                    match validate {
                        Ok(batch_eligible) => extracted.push(ExtractedTap {
                            orig_idx: i,
                            seq,
                            lane,
                            open,
                            keep,
                            batch_eligible,
                        }),
                        Err(err) => {
                            // Target already committed `keep > 0`: discard stale draft
                            // owner without disturbing healthy peers.
                            results[i] = Some(Err(err));
                        }
                    }
                }
            }
        }

        let mut batched: Vec<ExtractedTap> = Vec::with_capacity(extracted.len());
        let mut solo: Vec<ExtractedTap> = Vec::new();
        for item in extracted {
            if item.batch_eligible {
                batched.push(item);
            } else {
                solo.push(item);
            }
        }

        struct PendingWindowUpdate {
            seq: u32,
            prev: i32,
            keep: usize,
            fused_keep: MxArray,
            pending_boundary: Option<PendingBoundary>,
        }
        let mut pending_window_updates: Vec<PendingWindowUpdate> = Vec::with_capacity(items.len());

        let finish_ok = |inner: &mut Qwen35Inner, mut item: ExtractedTap| {
            if matches!(
                item.open.pending_boundary,
                Some(PendingBoundary::Capture { .. })
            ) {
                inner
                    .dflash2_states
                    .counters
                    .checkpoint_publication_failures += 1;
            }
            item.lane.verifies.record(item.open.lanes);
            item.lane.planes_calls += item.open.planes_calls;
            if item.open.lanes > 1 {
                item.lane.wave_planes_calls += item.open.planes_calls;
            }
            let seq = item.seq;
            inner.dflash2_states.seq_lanes.insert(seq, item.lane);
            timeline::lane_mark(seq, Mark::CommitRing);
        };

        for mut item in solo {
            let prev = item.lane.next_position;
            let return_fused = wants_decode_window_update(self.0, item.seq);
            let res = (|| -> Result<Option<MxArray>> {
                let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
                append_single_lane_taps(
                    draft,
                    &mut item.lane,
                    &item.open.tapped,
                    &item.open.ids[..item.keep],
                    return_fused,
                )
            })();
            match res {
                Ok(fused_keep) => {
                    if let Some(fused_keep) = fused_keep {
                        pending_window_updates.push(PendingWindowUpdate {
                            seq: item.seq,
                            prev,
                            keep: item.keep,
                            fused_keep,
                            pending_boundary: item.open.pending_boundary.take(),
                        });
                    }
                    let orig_idx = item.orig_idx;
                    finish_ok(self.0, item);
                    results[orig_idx] = Some(Ok(()));
                }
                Err(err) => results[item.orig_idx] = Some(Err(err)),
            }
        }

        let mut iter = batched.into_iter();
        while iter.len() > 0 {
            let chunk_len = iter.len().min(WAVE_LANES);
            let mut chunk: Vec<ExtractedTap> = iter.by_ref().take(chunk_len).collect();
            if chunk.len() == 1 {
                let Some(mut item) = chunk.pop() else {
                    continue;
                };
                let prev = item.lane.next_position;
                let return_fused = wants_decode_window_update(self.0, item.seq);
                let res = (|| -> Result<Option<MxArray>> {
                    let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
                    append_single_lane_taps(
                        draft,
                        &mut item.lane,
                        &item.open.tapped,
                        &item.open.ids[..item.keep],
                        return_fused,
                    )
                })();
                match res {
                    Ok(fused_keep) => {
                        if let Some(fused_keep) = fused_keep {
                            pending_window_updates.push(PendingWindowUpdate {
                                seq: item.seq,
                                prev,
                                keep: item.keep,
                                fused_keep,
                                pending_boundary: item.open.pending_boundary.take(),
                            });
                        }
                        let orig_idx = item.orig_idx;
                        finish_ok(self.0, item);
                        results[orig_idx] = Some(Ok(()));
                    }
                    Err(err) => results[item.orig_idx] = Some(Err(err)),
                }
                continue;
            }

            let mut batch_chunk: Vec<ExtractedTap> = Vec::with_capacity(chunk.len());
            let mut rollbacks: Vec<DFlash2AppendRollback> = Vec::with_capacity(chunk.len());
            let mut snapshot_solo: Vec<ExtractedTap> = Vec::new();
            for item in chunk {
                match item.lane.ring.snapshot_for_append_lazy(item.keep) {
                    Ok(rollback) => {
                        batch_chunk.push(item);
                        rollbacks.push(rollback);
                    }
                    Err(_) => {
                        // Snapshot graph build failed (e.g. corrupted ring buffer):
                        // isolate this lane to solo append without disturbing healthy peers.
                        snapshot_solo.push(item);
                    }
                }
            }
            if batch_chunk.len() == 1 {
                rollbacks.clear();
                snapshot_solo.append(&mut batch_chunk);
            } else if batch_chunk.len() >= 2 {
                // Materialize all wrapped-lane rollback copies in ONE shared
                // GPU sync before `append_batched` mutates ring buffers in
                // place. If that shared eval fails, nothing has mutated yet:
                // drop the rollbacks and isolate every lane in the chunk to
                // solo append so healthy peers survive.
                let rollback_refs: Vec<&DFlash2AppendRollback> = rollbacks.iter().collect();
                if DFlash2ContextCache::materialize_append_rollbacks(
                    &rollback_refs,
                    "dflash2::snapshot_for_append_batch",
                )
                .is_err()
                {
                    rollbacks.clear();
                    snapshot_solo.append(&mut batch_chunk);
                }
            }
            for mut item in snapshot_solo {
                let prev = item.lane.next_position;
                let return_fused = wants_decode_window_update(self.0, item.seq);
                let res = (|| -> Result<Option<MxArray>> {
                    let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
                    let fused_keep = append_single_lane_taps(
                        draft,
                        &mut item.lane,
                        &item.open.tapped,
                        &item.open.ids[..item.keep],
                        return_fused,
                    )?;
                    let mut solo_arrays = Vec::new();
                    item.lane.ring.collect_arrays(&mut solo_arrays);
                    if !solo_arrays.is_empty() {
                        MxArray::flush_graph_barrier_with_context(
                            &solo_arrays,
                            "scheduled_dflash2_append_solo",
                        )?;
                    }
                    Ok(fused_keep)
                })();
                match res {
                    Ok(fused_keep) => {
                        if let Some(fused_keep) = fused_keep {
                            pending_window_updates.push(PendingWindowUpdate {
                                seq: item.seq,
                                prev,
                                keep: item.keep,
                                fused_keep,
                                pending_boundary: item.open.pending_boundary.take(),
                            });
                        }
                        let orig_idx = item.orig_idx;
                        finish_ok(self.0, item);
                        results[orig_idx] = Some(Ok(()));
                    }
                    Err(err) => results[item.orig_idx] = Some(Err(err)),
                }
            }
            if batch_chunk.is_empty() {
                continue;
            }

            let mut chunk = batch_chunk;
            let batch_res: Result<MxArray> = (|| {
                let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
                let mut stacked_taps = Vec::with_capacity(draft_taps_len);
                for tap_idx in 0..draft_taps_len {
                    let mut slices = Vec::with_capacity(chunk.len());
                    for item in &chunk {
                        slices.push(item.open.tapped[tap_idx].slice_axis(
                            1,
                            0,
                            item.keep as i64,
                        )?);
                    }
                    let refs: Vec<&MxArray> = slices.iter().collect();
                    stacked_taps.push(MxArray::concatenate_many(refs, Some(1))?);
                }
                let fused_all = draft.fuse_context(&stacked_taps)?;
                let mut lane_args: Vec<(&mut DFlash2ContextCache, &[u32])> = chunk
                    .iter_mut()
                    .map(|item| (&mut item.lane.ring, &item.open.ids[..item.keep]))
                    .collect();
                DFlash2ContextCache::append_batched(draft, &fused_all, &mut lane_args)?;
                drop(lane_args);
                // Submit batched ring writes while `rollbacks` are still live so
                // a submission/flush error restores overwritten wrapped slots and
                // recovers healthy peers via isolated solo appends.
                let mut flush_arrays = Vec::new();
                for item in &chunk {
                    item.lane.ring.collect_arrays(&mut flush_arrays);
                }
                if !flush_arrays.is_empty() {
                    MxArray::flush_graph_barrier_with_context(
                        &flush_arrays,
                        "scheduled_dflash2_append_batch",
                    )?;
                }
                Ok(fused_all)
            })();

            match batch_res {
                Ok(fused_all) => {
                    drop(rollbacks);
                    let mut offset = 0i64;
                    for mut item in chunk {
                        let prev = item.lane.next_position;
                        let keep_i64 = item.keep as i64;
                        if wants_decode_window_update(self.0, item.seq) {
                            match fused_all.slice_axis(1, offset, offset + keep_i64) {
                                Ok(fused_keep) => {
                                    pending_window_updates.push(PendingWindowUpdate {
                                        seq: item.seq,
                                        prev,
                                        keep: item.keep,
                                        fused_keep,
                                        pending_boundary: item.open.pending_boundary.take(),
                                    });
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        target: "mlx_core::inference",
                                        "scheduled DFlash2 seq {} fused slice at offset {offset} failed: {err}",
                                        item.seq
                                    );
                                }
                            }
                        }
                        offset += keep_i64;
                        item.lane.next_position =
                            item.lane.next_position.saturating_add(item.keep as i32);
                        let orig_idx = item.orig_idx;
                        finish_ok(self.0, item);
                        results[orig_idx] = Some(Ok(()));
                    }
                }
                Err(_) => {
                    for (mut item, rollback) in chunk.into_iter().zip(rollbacks) {
                        // Restore exact pre-append ring handles (and any overwritten
                        // wrapped slots) before solo retry so neither a partial
                        // `append_batched` nor a failed `scheduled_dflash2_append_batch`
                        // flush can leave broken graph handles or overwritten slots in
                        // healthy peers.
                        if let Err(err) = item.lane.ring.restore_append_rollback(rollback) {
                            tracing::warn!(
                                "Qwen3.8 DFlash2: rollback restore failed for seq {}: {err}; discarding draft owner",
                                item.seq
                            );
                            results[item.orig_idx] = Some(Err(err));
                            continue;
                        }
                        let prev = item.lane.next_position;
                        let return_fused = wants_decode_window_update(self.0, item.seq);
                        let retry = (|| -> Result<Option<MxArray>> {
                            let draft = self.0.dflash2.as_ref().ok_or_else(missing_draft)?;
                            let fused_keep = append_single_lane_taps(
                                draft,
                                &mut item.lane,
                                &item.open.tapped,
                                &item.open.ids[..item.keep],
                                return_fused,
                            )?;
                            let mut solo_arrays = Vec::new();
                            item.lane.ring.collect_arrays(&mut solo_arrays);
                            if !solo_arrays.is_empty() {
                                MxArray::flush_graph_barrier_with_context(
                                    &solo_arrays,
                                    "scheduled_dflash2_append_solo",
                                )?;
                            }
                            Ok(fused_keep)
                        })();
                        match retry {
                            Ok(fused_keep) => {
                                if let Some(fused_keep) = fused_keep {
                                    pending_window_updates.push(PendingWindowUpdate {
                                        seq: item.seq,
                                        prev,
                                        keep: item.keep,
                                        fused_keep,
                                        pending_boundary: item.open.pending_boundary.take(),
                                    });
                                }
                                let orig_idx = item.orig_idx;
                                finish_ok(self.0, item);
                                results[orig_idx] = Some(Ok(()));
                            }
                            Err(err) => results[item.orig_idx] = Some(Err(err)),
                        }
                    }
                }
            }
        }

        // Update draft context windows and publish rolling decode checkpoints
        // ONLY after every lane has been restored into `seq_lanes`, so memory
        // accounting and governor claims see the complete lane table.
        for update in pending_window_updates {
            record_decode_window_and_checkpoint(
                self.0,
                update.seq,
                update.prev,
                update.keep,
                &update.fused_keep,
                update.pending_boundary,
            );
        }

        results
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "scheduled DFlash2 append_committed_taps_batch missing slot",
                    ))
                })
            })
            .collect()
    }

    fn discard_draft_owner(&mut self, seq: u32) {
        super::dflash2_turn::release_pending_dedup_checkpoint(self.0, seq);
        if let Some(lane) = self.0.dflash2_states.seq_lanes.get_mut(&seq) {
            lane.open = None;
            lane.drafted = None;
        }
    }
}
