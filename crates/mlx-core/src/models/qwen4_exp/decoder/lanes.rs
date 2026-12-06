//! One decode or speculative-verify pass over 2-4 sequences on the row-exact
//! kernels: projections, mixers, router, experts and head read their weights
//! once for all rows (up to 16 total rows), and row `j` carries the bits of
//! its sequence's one-row step / one-lane `verify_chunk`. The per-row part
//! (PLE mix, GDN state, attention with its page write) runs with that lane's
//! own state and page table. On Metal direct mode, KV pool writes and states
//! flush asynchronously so Verify/Decode + KV writes + Acceptance join in one
//! blocking sync in the scheduler.
use super::*;
use crate::transformer::paged_kv_cache_adapter::SeqId;

/// The most sequences one lane step takes.
pub(in super::super) const LANE_ROWS: usize = 4;

/// Maximum total rows stacked into one multi-lane `verify_lanes` pass.
pub(in super::super) const VERIFY_LANE_MAX_TOTAL_ROWS: usize = 16;

#[cfg(test)]
thread_local! {
    static TEST_FAIL_LANE_START_AFTER_RECORD: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in super::super) struct LaneStartFailGuard(usize);

#[cfg(test)]
impl Drop for LaneStartFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_LANE_START_AFTER_RECORD.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: fails the `on_call`-th `lane_verify_start` / `lane_start`
/// call (1-based) immediately AFTER `adapter.record_tokens(...)` succeeds,
/// exercising post-record embedding/prefetch rollback cleanup.
#[cfg(test)]
pub(in super::super) fn fail_lane_start_after_record(on_call: usize) -> LaneStartFailGuard {
    let prev = TEST_FAIL_LANE_START_AFTER_RECORD.with(|cell| {
        let prev = cell.get();
        cell.set(on_call);
        prev
    });
    LaneStartFailGuard(prev)
}

#[cfg(test)]
fn check_fail_lane_start_after_record() -> Result<()> {
    let should_fail = TEST_FAIL_LANE_START_AFTER_RECORD.with(|cell| {
        let rem = cell.get();
        if rem > 0 {
            let next = rem - 1;
            cell.set(next);
            next == 0
        } else {
            false
        }
    });
    if should_fail {
        return Err(Error::from_reason(
            "injected post-record lane_start failure",
        ));
    }
    Ok(())
}

/// One sequence's row of a lane step: its next token and its state, out of
/// the decoder while the step runs.
pub(in super::super) struct Lane {
    pub(in super::super) seq: SeqId,
    pub(in super::super) token: u32,
    pub(in super::super) state: DecoderState,
}

/// One sequence's slice of a batched multi-lane (or solo `L=1`) speculative
/// verify wave. Carries a zero-clone [`VerifyLaneTicket`] instead of per-row
/// cloned `DecoderState` snapshots.
pub(in super::super) struct VerifyLane {
    pub(in super::super) seq: SeqId,
    pub(in super::super) tokens: Vec<u32>,
    pub(in super::super) state: DecoderState,
    /// Lightweight per-layer rollback/commit ticket populated by `verify_lanes`.
    pub(in super::super) ticket: Option<VerifyLaneTicket>,
}

impl Decoder {
    fn swap_lane(&mut self, state: &mut DecoderState) {
        std::mem::swap(&mut self.caches, &mut state.caches);
        std::mem::swap(&mut self.history, &mut state.history);
        std::mem::swap(&mut self.positions, &mut state.positions);
        std::mem::swap(&mut self.rope_delta, &mut state.rope_delta);
        std::mem::swap(&mut self.media_digests, &mut state.media_digests);
        std::mem::swap(&mut self.media_prompt_len, &mut state.media_prompt_len);
        std::mem::swap(&mut self.last_chunk_hidden, &mut state.last_chunk_hidden);
        std::mem::swap(&mut self.cancelled, &mut state.cancelled);
        std::mem::swap(&mut self.route_guard, &mut state.route_guard);
        std::mem::swap(&mut self.metal_pending_gdn, &mut state.metal_pending_gdn);
        std::mem::swap(&mut self.cuda_pending_gdn, &mut state.cuda_pending_gdn);
    }

    /// `run` with `state` in the decoder and, with `pages`, `seq`'s page table active.
    pub(super) fn as_seq_state<R>(
        &mut self,
        seq: SeqId,
        state: &mut DecoderState,
        pages: bool,
        run: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        if pages {
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 lane step has no paged cache"))?
                .activate_request(seq)
                .map_err(Error::from_reason)?;
        }
        self.swap_lane(state);
        let out = run(self);
        self.swap_lane(state);
        out
    }

    fn as_lane<R>(
        &mut self,
        lane: &mut Lane,
        pages: bool,
        run: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        self.as_seq_state(lane.seq, &mut lane.state, pages, run)
    }

    /// One decode step of `lanes` (2 through [`LANE_ROWS`] distinct
    /// sequences): `[rows, 1, vocabulary]` logits, row `j` for `lanes[j]`.
    pub(in super::super) fn lanes_step(&mut self, lanes: &mut [Lane]) -> Result<MxArray> {
        let (logits, _) = self.lanes_step_with_taps(lanes, false)?;
        Ok(logits)
    }

    /// Pure-greedy [`lanes_step_with_taps`] returning `([rows] Int32, taps)`
    /// via fused `lm_head_q8_argmax` without materializing `[rows, 248320]` logits.
    pub(in super::super) fn lanes_step_greedy_with_taps(
        &mut self,
        lanes: &mut [Lane],
        capture_taps: bool,
    ) -> Result<(MxArray, Vec<Option<TappedRows>>)> {
        self.lanes_step_inner(lanes, capture_taps, true)
    }

    /// [`lanes_step`] with optional per-lane hidden tap capture (used when
    /// 0-draft multi-lane `verify_mtp` dispatches through `lanes_step`).
    pub(in super::super) fn lanes_step_with_taps(
        &mut self,
        lanes: &mut [Lane],
        capture_taps: bool,
    ) -> Result<(MxArray, Vec<Option<TappedRows>>)> {
        self.lanes_step_inner(lanes, capture_taps, false)
    }

    fn lanes_step_inner(
        &mut self,
        lanes: &mut [Lane],
        capture_taps: bool,
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<Option<TappedRows>>)> {
        if !(2..=LANE_ROWS).contains(&lanes.len()) {
            return Err(Error::from_reason(format!(
                "Qwen4 lane step takes 2-{LANE_ROWS} rows, not {}",
                lanes.len()
            )));
        }
        for lane in lanes.iter() {
            self.check_tree_commit_failed(lane.seq)?;
        }
        self.flush_pending_tree_commit("qwen4::decoder::lanes_step")?;
        self.settle_lanes_metal_pending_gdn(lanes)?;
        for lane in lanes.iter_mut() {
            if lane.state.cuda_pending_gdn.iter().any(Option::is_some) {
                self.as_lane(lane, false, Decoder::settle_cuda_pending_gdn)?;
            }
        }
        self.rotary_tables.get_mut().clear();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let mut recorded: Vec<(SeqId, usize)> = Vec::with_capacity(lanes.len());
        let result = self.lanes_pass(lanes, capture_taps, greedy_argmax, &mut recorded);
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.index_planes = None;
        self.rotary_tables.get_mut().clear();
        if result.is_ok() {
            self.weights
                .live
                .lane_steps
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            #[cfg(test)]
            {
                self.lane_steps += 1;
            }
        } else {
            crate::array::synchronize();
            if let Some(adapter) = &mut self.paged {
                adapter.discard_pending_pool_writes();
                for (seq, count) in recorded {
                    if adapter.activate_request(seq).is_ok() {
                        let _ = adapter.rollback_last_tokens(count as u32);
                    }
                }
            }
        }
        result
    }

    fn lanes_pass(
        &mut self,
        lanes: &mut [Lane],
        capture_taps: bool,
        greedy_argmax: bool,
        recorded: &mut Vec<(SeqId, usize)>,
    ) -> Result<(MxArray, Vec<Option<TappedRows>>)> {
        let rows = lanes.len();
        let (tap_layers, tap_mode): (Vec<usize>, hidden_taps::TapMode) = if capture_taps {
            (
                self.hidden_tap_layers()
                    .map(<[usize]>::to_vec)
                    .unwrap_or_default(),
                self.hidden_tap_mode()
                    .unwrap_or(hidden_taps::TapMode::StreamMean),
            )
        } else {
            (Vec::new(), hidden_taps::TapMode::StreamMean)
        };
        let mut tap_buffers: Vec<Vec<Option<MxArray>>> = if tap_layers.is_empty() {
            Vec::new()
        } else {
            vec![vec![None; tap_layers.len()]; rows]
        };
        let base_positions: Vec<usize> = lanes.iter().map(|l| l.state.history.len()).collect();
        let mut starts = Vec::with_capacity(rows);
        for lane in lanes.iter_mut() {
            let seq = lane.seq;
            let token = lane.token;
            starts.push(self.as_lane(lane, true, |d| d.lane_start(seq, token, recorded))?);
        }
        let mut x = MxArray::concatenate_many(starts.iter().collect(), Some(1))?;
        drop(starts);
        // Hash PLE ONCE before Layer 0 and overlap parallel `pread` + NEON decode
        // with WaveQsaLayout / WaveGdnLayout / Layer 0 GPU compute.
        let mut pending_ple = {
            let mut ple_specs = [(&[][..], &[][..]); LANE_ROWS];
            let n = lanes.len();
            for (slot, lane) in ple_specs[..n].iter_mut().zip(lanes.iter()) {
                *slot = (
                    lane.state.history.as_slice(),
                    std::slice::from_ref(&lane.token),
                );
            }
            self.begin_async_ple_lanes(&ple_specs[..n])?
        };
        let wave_qsa_layout = match &self.paged {
            Some(adapter) if self.can_use_paged_qsa_batch(x.dtype()?) => {
                Some(WaveQsaLayout::from_step_lanes(
                    adapter,
                    lanes,
                    Some(&mut self.gather_block_cache.borrow_mut()),
                )?)
            }
            _ => None,
        };
        let wave_gdn_layout = WaveGdnLayout::from_step_lanes(lanes.len())?;
        let direct_metal = self
            .weights
            .direct_identity_ready(self.config.num_hidden_layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let direct_cuda = self
            .weights
            .direct_identity_ready(self.config.num_hidden_layers)
            && super::super::cuda_qwen4_fast_enabled();
        let layers = self.config.num_hidden_layers;
        let mut next_normed: Option<MxArray> = None;
        for i in 0..layers {
            let want_mix = !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::NextAttnMix
                && i > 0
                && tap_layers.contains(&(i - 1));
            let (next, carried_normed, tapped_mix) = self.lanes_layer(
                &x,
                lanes,
                i,
                wave_qsa_layout.as_ref(),
                Some(&wave_gdn_layout),
                next_normed.as_ref(),
                want_mix,
                &mut pending_ple,
            )?;
            if !tap_layers.is_empty() {
                match tap_mode {
                    hidden_taps::TapMode::StreamMean => {
                        if let Some(slot) = tap_layers.iter().position(|&l| l == i) {
                            let mean = hidden_taps::stream_mean(
                                &next,
                                self.config.hc_count,
                                self.config.hidden_size,
                            )?;
                            for (j, buf) in tap_buffers.iter_mut().enumerate() {
                                buf[slot] = Some(mean.slice_axis(1, j as i64, j as i64 + 1)?);
                            }
                        }
                    }
                    hidden_taps::TapMode::NextAttnMix => {
                        if let Some(mixed) = tapped_mix
                            && i > 0
                            && let Some(slot) = tap_layers.iter().position(|&l| l + 1 == i)
                        {
                            let mixed_bf16 = hidden_taps::to_bf16(&mixed)?;
                            for (j, buf) in tap_buffers.iter_mut().enumerate() {
                                buf[slot] =
                                    Some(mixed_bf16.slice_axis(1, j as i64, j as i64 + 1)?);
                            }
                        }
                    }
                }
            }
            let mid_layer = if layers >= 8 { layers / 2 } else { 24 };
            let should_submit = if direct_metal {
                i == 0 || i + 1 == mid_layer
            } else if direct_cuda {
                i == 0 || i == 3 || ((i + 1).is_multiple_of(12) && i + 1 < layers)
            } else {
                true
            };
            if should_submit {
                if let Some(ref normed) = carried_normed {
                    self.submit(&[&next, normed], "qwen4::decoder::lanes_layer")?;
                } else {
                    self.submit(&[&next], "qwen4::decoder::lanes_layer")?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }
        super::super::memory::maintain_freelist(self.weights.plan.physical_bytes);
        let (mixed, _) = self.hyper_rows(
            &x,
            "hyper_connection_mixer",
            "output_hc",
            false,
            next_normed.as_ref(),
        )?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                    .reshape(&[rows as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                .reshape(&[rows as i64, 1, -1])?
        };
        let lane_taps: Vec<Option<TappedRows>> = if tap_layers.is_empty() {
            (0..rows).map(|_| None).collect()
        } else {
            tap_buffers
                .into_iter()
                .zip(base_positions)
                .map(|(buf, first)| {
                    let hidden = buf
                        .into_iter()
                        .zip(&tap_layers)
                        .map(|(t, &layer)| {
                            t.ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Qwen4 lane tap at layer {layer} was not taken"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(Some(TappedRows { first, hidden }))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            // Direct-mode Metal: ONE merged barrier flushing dirty KV/index pool
            // writes + recurrent/conv states + taps + index planes (plus `&logits`
            // for pure-greedy argmax which has no post-head sampling ops). Mark
            // pool writes clean ONLY after submission returns `Ok(())`.
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 lane step has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let mut state_and_planes: Vec<&MxArray> = std::iter::once(&x)
                .chain(pool_writes.iter())
                .chain(
                    lanes
                        .iter()
                        .flat_map(|lane| lane.state.caches.iter().flat_map(LayerCache::arrays)),
                )
                .chain(lane_taps.iter().flatten().flat_map(|t| t.hidden.iter()))
                .chain(planes.iter())
                .collect();
            if greedy_argmax {
                state_and_planes.push(&logits);
            }
            MxArray::flush_graph_barrier_with_context(&state_and_planes, "qwen4::decoder::lanes")?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else if routes.is_none() && direct_cuda {
            // Direct-mode CUDA: bundle dirty KV/index pool writes + lane states +
            // taps + planes into one non-blocking async eval batch, returning
            // lazy `logits` so sampling drains the wave in ONE sync. Mark pool
            // writes clean ONLY after submission returns `Ok(())`.
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 lane step has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let state_and_planes: Vec<_> = std::iter::once(&x)
                .chain(pool_writes.iter())
                .chain(
                    lanes
                        .iter()
                        .flat_map(|lane| lane.state.caches.iter().flat_map(LayerCache::arrays)),
                )
                .chain(lane_taps.iter().flatten().flat_map(|t| t.hidden.iter()))
                .chain(planes.iter())
                .collect();
            MxArray::async_eval_arrays_with_context(&state_and_planes, "qwen4::decoder::lanes")?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else {
            let tape = routes
                .as_ref()
                .filter(|routes| !routes.is_empty())
                .map(|routes| {
                    MxArray::concatenate_many(routes.iter().map(|(_, ids)| ids).collect(), Some(0))
                })
                .transpose()?;
            let completed: Vec<_> = std::iter::once(&logits)
                .chain(std::iter::once(&x))
                .chain(
                    lanes
                        .iter()
                        .flat_map(|lane| lane.state.caches.iter().flat_map(LayerCache::arrays)),
                )
                .chain(lane_taps.iter().flatten().flat_map(|t| t.hidden.iter()))
                .chain(tape.iter())
                .chain(planes.iter())
                .collect();
            MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::lanes")?;
            // The K/V writes are inputs of the last row's page reads and the
            // index stores are in `completed`: this only clears their marks.
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 lane step has no paged cache"))?
                .eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
            if let (Some(routes), Some(tape)) = (routes, tape) {
                let layers: Vec<_> = routes.iter().map(|(layer, _)| *layer).collect();
                if !self.weights.commit_device_routes(
                    &layers,
                    &tape.to_uint32()?,
                    rows * self.config.num_experts_per_tok,
                )? {
                    return Err(Error::from_reason(
                        "Qwen4 lane step routes lost their expert banks",
                    ));
                }
            }
        }
        for (j, lane) in lanes.iter_mut().enumerate() {
            lane.state.history.push(lane.token);
            lane.state.last_chunk_hidden = vec![x.slice_axis(1, j as i64, j as i64 + 1)?];
        }
        Ok((logits, lane_taps))
    }

    /// Batched speculative verification across `1..=LANE_ROWS` lanes (`1..=16`
    /// total rows): reads weights once, runs batched PLE pre-conv (1 call),
    /// batched deferred-fold GDN (36 dispatches/wave, zero speculative state
    /// DRAM writes), and batched paged QSA (12 dispatches/wave, zero
    /// `gather_window` intermediate copies), returning a zero-clone
    /// [`VerifyLaneTicket`] per lane.
    pub(in super::super) fn verify_lanes(
        &mut self,
        lanes: &mut [VerifyLane],
        capture_taps: bool,
    ) -> Result<MxArray> {
        self.verify_lanes_inner(lanes, capture_taps, false)
    }

    /// Pure-greedy [`verify_lanes`] returning `[total_rows]` Int32 argmax token
    /// IDs via fused `lm_head_q8_argmax` without materializing `[M, 248320]` logits.
    pub(in super::super) fn verify_lanes_greedy(
        &mut self,
        lanes: &mut [VerifyLane],
        capture_taps: bool,
    ) -> Result<MxArray> {
        self.verify_lanes_inner(lanes, capture_taps, true)
    }

    fn verify_lanes_inner(
        &mut self,
        lanes: &mut [VerifyLane],
        capture_taps: bool,
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        if lanes.is_empty()
            || lanes.len() > LANE_ROWS
            || !(1..=VERIFY_LANE_MAX_TOTAL_ROWS).contains(&total_rows)
            || lanes
                .iter()
                .any(|l| l.tokens.is_empty() || l.tokens.len() > 8)
        {
            return Err(Error::from_reason(format!(
                "Qwen4 batched verify requires 1-{LANE_ROWS} lanes and 1-{VERIFY_LANE_MAX_TOTAL_ROWS} total rows (got {} lanes, {total_rows} rows)",
                lanes.len()
            )));
        }
        for lane in lanes.iter() {
            self.check_tree_commit_failed(lane.seq)?;
        }
        self.flush_pending_tree_commit("qwen4::decoder::verify_lanes")?;
        self.settle_cuda_pending_gdn()?;
        for lane in lanes.iter_mut() {
            if lane.state.cuda_pending_gdn.iter().any(Option::is_some) {
                self.as_seq_state(
                    lane.seq,
                    &mut lane.state,
                    false,
                    Decoder::settle_cuda_pending_gdn,
                )?;
            }
        }
        self.rotary_tables.get_mut().clear();
        let started = std::time::Instant::now();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let pass = std::mem::replace(&mut self.decode_pass, true);
        let mut recorded: Vec<(SeqId, usize)> = Vec::with_capacity(lanes.len());
        let result = (|| {
            self.check_verify_forward_headroom()?;
            self.verify_lanes_pass(
                lanes,
                total_rows,
                capture_taps,
                greedy_argmax,
                &mut recorded,
            )
        })();
        self.decode_pass = pass;
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.index_planes = None;
        self.rotary_tables.get_mut().clear();
        if result.is_ok() {
            self.observe_pass(total_rows, started.elapsed());
            if lanes.len() >= 2 {
                #[cfg(test)]
                {
                    self.verify_lane_waves += 1;
                }
            }
        } else {
            crate::array::synchronize();
            if let Some(adapter) = &mut self.paged {
                adapter.discard_pending_pool_writes();
                for (seq, count) in recorded {
                    if adapter.activate_request(seq).is_ok() {
                        let _ = adapter.rollback_last_tokens(count as u32);
                    }
                }
            }
        }
        result
    }

    fn verify_lanes_pass(
        &mut self,
        lanes: &mut [VerifyLane],
        total_rows: usize,
        capture_taps: bool,
        greedy_argmax: bool,
        recorded: &mut Vec<(SeqId, usize)>,
    ) -> Result<MxArray> {
        let layers = self.config.num_hidden_layers;
        let is_solo = lanes.len() == 1;
        let layer_ctx = if is_solo {
            "qwen4::decoder::verify"
        } else {
            "qwen4::decoder::verify_lanes_layer"
        };
        let finish_ctx = if is_solo {
            "qwen4::decoder::verify"
        } else {
            "qwen4::decoder::verify_lanes"
        };
        let (tap_layers, tap_mode): (Vec<usize>, hidden_taps::TapMode) = if capture_taps {
            (
                self.hidden_tap_layers()
                    .map(<[usize]>::to_vec)
                    .unwrap_or_default(),
                self.hidden_tap_mode()
                    .unwrap_or(hidden_taps::TapMode::StreamMean),
            )
        } else {
            (Vec::new(), hidden_taps::TapMode::StreamMean)
        };
        let mut tap_buffers: Vec<Vec<Option<MxArray>>> = if tap_layers.is_empty() {
            Vec::new()
        } else {
            vec![vec![None; tap_layers.len()]; lanes.len()]
        };
        let base_positions: Vec<usize> = lanes.iter().map(|l| l.state.history.len()).collect();
        let mut all_token_rows: Vec<usize> = Vec::with_capacity(total_rows);
        for lane in lanes.iter_mut() {
            let base = lane.state.history.len();
            if base + lane.tokens.len() > self.context_window
                || lane
                    .tokens
                    .iter()
                    .any(|&t| t as usize >= self.config.vocab_size)
            {
                return Err(Error::from_reason(
                    "Qwen4 verify lane tokens exceed vocabulary/context",
                ));
            }
            self.paged_chunk_start = base;
            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify lane has no paged cache"))?;
            adapter
                .activate_request(lane.seq)
                .map_err(Error::from_reason)?;
            if adapter.request_tokens() != lane.state.history.as_slice() {
                return Err(Error::from_reason("Qwen4 verify lane frontier mismatch"));
            }
            adapter
                .record_tokens(&lane.tokens)
                .map_err(Error::from_reason)?;
            // Register rollback IMMEDIATELY after `record_tokens` succeeds so a
            // subsequent prefetch or embedding lookup failure rolls back this lane.
            recorded.push((lane.seq, lane.tokens.len()));
            #[cfg(test)]
            check_fail_lane_start_after_record()?;
            all_token_rows.extend(lane.tokens.iter().map(|&t| t as usize));
            lane.ticket = Some(VerifyLaneTicket::new(base, lane.tokens.clone(), layers));
        }
        let emb_key = self.key("embed_tokens.weight", "token_embd.weight");
        self.weights.advise_mmap_rows(&emb_key, &all_token_rows);
        if !self.weights.skips_row_prefetch(&emb_key) {
            self.weights
                .prefetch_table_rows(&emb_key, &all_token_rows)?;
        }
        let mut pending_ple = {
            let mut ple_specs = [(&[][..], &[][..]); LANE_ROWS];
            let n = lanes.len();
            for (slot, lane) in ple_specs[..n].iter_mut().zip(lanes.iter()) {
                *slot = (lane.state.history.as_slice(), lane.tokens.as_slice());
            }
            let pending = self.begin_async_ple_lanes(&ple_specs[..n])?;
            if pending.is_none() {
                self.prefetch_ple_rows_lanes(&ple_specs[..n])?;
            }
            pending
        };
        let emb = self
            .weights
            .lookup_rows(&emb_key, &all_token_rows)?
            .reshape(&[1, total_rows as i64, self.config.hidden_size as i64])?;
        let mut x = MxArray::tile(&emb, &[1, 1, self.config.hc_count as i32])?;
        let wave_qsa_layout = match &self.paged {
            Some(adapter) if self.can_use_paged_qsa_batch(x.dtype()?) => {
                Some(WaveQsaLayout::from_verify_lanes(
                    adapter,
                    lanes,
                    Some(&mut self.gather_block_cache.borrow_mut()),
                )?)
            }
            _ => None,
        };
        let first_linear = (0..layers).find(|&l| self.config.linear(l));
        let wave_gdn_layout = WaveGdnLayout::from_verify_lanes(lanes, first_linear)?;
        let direct_metal = self.weights.direct_identity_ready(layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let direct_cuda =
            self.weights.direct_identity_ready(layers) && super::super::cuda_qwen4_fast_enabled();
        let mut next_normed: Option<MxArray> = None;
        for i in 0..layers {
            let want_mix = !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::NextAttnMix
                && i > 0
                && tap_layers.contains(&(i - 1));
            let (next, carried_normed, tapped_mix) = self.verify_lanes_layer_with_layout(
                &x,
                lanes,
                i,
                wave_qsa_layout.as_ref(),
                Some(&wave_gdn_layout),
                next_normed.as_ref(),
                want_mix,
                &mut pending_ple,
            )?;
            if !tap_layers.is_empty() {
                match tap_mode {
                    hidden_taps::TapMode::StreamMean => {
                        if let Some(slot) = tap_layers.iter().position(|&l| l == i) {
                            let mean = hidden_taps::stream_mean(
                                &next,
                                self.config.hc_count,
                                self.config.hidden_size,
                            )?;
                            let mut offset = 0i64;
                            for (lane_idx, lane) in lanes.iter().enumerate() {
                                let len = lane.tokens.len() as i64;
                                tap_buffers[lane_idx][slot] = if is_solo {
                                    Some(mean.clone())
                                } else {
                                    Some(mean.slice_axis(1, offset, offset + len)?)
                                };
                                offset += len;
                            }
                        }
                    }
                    hidden_taps::TapMode::NextAttnMix => {
                        if let Some(mixed) = tapped_mix
                            && i > 0
                            && let Some(slot) = tap_layers.iter().position(|&l| l + 1 == i)
                        {
                            let mixed_bf16 = hidden_taps::to_bf16(&mixed)?;
                            let mut offset = 0i64;
                            for (lane_idx, lane) in lanes.iter().enumerate() {
                                let len = lane.tokens.len() as i64;
                                tap_buffers[lane_idx][slot] = if is_solo {
                                    Some(mixed_bf16.clone())
                                } else {
                                    Some(mixed_bf16.slice_axis(1, offset, offset + len)?)
                                };
                                offset += len;
                            }
                        }
                    }
                }
            }
            let mid_layer = if layers >= 8 { layers / 2 } else { 24 };
            let should_submit = if direct_metal {
                i == 0 || i + 1 == mid_layer
            } else if direct_cuda {
                i == 0 || i == 3 || ((i + 1).is_multiple_of(12) && i + 1 < layers)
            } else {
                true
            };
            if should_submit {
                if let Some(ref normed) = carried_normed {
                    self.submit(&[&next, normed], layer_ctx)?;
                } else {
                    self.submit(&[&next], layer_ctx)?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }
        super::super::memory::maintain_freelist(self.weights.plan.physical_bytes);
        let (mixed, _) = self.hyper_rows(
            &x,
            "hyper_connection_mixer",
            "output_hc",
            false,
            next_normed.as_ref(),
        )?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                    .reshape(&[total_rows as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                .reshape(&[total_rows as i64, 1, -1])?
        };
        let mut offset = 0i64;
        for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            let r_l = lane.tokens.len();
            let mut hidden_rows = Vec::with_capacity(r_l);
            for j in 0..r_l {
                hidden_rows.push(x.slice_axis(1, offset + j as i64, offset + j as i64 + 1)?);
            }
            offset += r_l as i64;
            let taps = if !tap_layers.is_empty() {
                let hidden = tap_buffers[lane_idx]
                    .iter_mut()
                    .zip(&tap_layers)
                    .map(|(t, &layer)| {
                        t.take().ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 verify_lanes tap at layer {layer} was not taken"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(TappedRows {
                    first: base_positions[lane_idx],
                    hidden,
                })
            } else {
                None
            };
            if let Some(ticket) = lane.ticket.as_mut() {
                ticket.hidden_rows = hidden_rows;
                ticket.taps = taps;
            }
        }
        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            // Direct-mode Metal: ONE merged barrier flushing dirty KV/index pool
            // writes + settled pre-wave states + tiny tapes + taps + planes +
            // `&logits` (LAST, mirroring CUDA `verify_lanes`) so `output_hc +
            // lm_head` co-schedule in CB #1 with zero redundant second pool-write
            // barrier. Mark pool writes clean ONLY after submission succeeds.
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let mut state_and_taps: Vec<&MxArray> = Vec::new();
            state_and_taps.push(&x);
            state_and_taps.extend(pool_writes.iter());
            for lane in lanes.iter() {
                state_and_taps.extend(lane.state.caches.iter().flat_map(LayerCache::arrays));
                if let Some(ticket) = lane.ticket.as_ref() {
                    state_and_taps.extend(ticket.arrays());
                }
            }
            state_and_taps.extend(planes.iter());
            state_and_taps.push(&logits);
            MxArray::flush_graph_barrier_with_context(&state_and_taps, finish_ctx)?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else if routes.is_none() && direct_cuda {
            // Direct-mode CUDA: submit dirty KV/index pool writes + settled
            // states + tiny tapes + taps + planes + logits (LAST, matching
            // `verify_tree_deferred`) in one non-blocking async batch so
            // `output_hc + lm_head` execute continuously without splitting into
            // a separate GPU batch. Mark pool writes clean ONLY after
            // submission returns `Ok(())`.
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let mut state_and_taps: Vec<&MxArray> = Vec::new();
            state_and_taps.push(&x);
            state_and_taps.extend(pool_writes.iter());
            for lane in lanes.iter() {
                state_and_taps.extend(lane.state.caches.iter().flat_map(LayerCache::arrays));
                if let Some(ticket) = lane.ticket.as_ref() {
                    state_and_taps.extend(ticket.arrays());
                }
            }
            state_and_taps.extend(planes.iter());
            state_and_taps.push(&logits);
            MxArray::async_eval_arrays_with_context(&state_and_taps, finish_ctx)?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else {
            let tape = routes
                .as_ref()
                .filter(|routes| !routes.is_empty())
                .map(|routes| {
                    MxArray::concatenate_many(routes.iter().map(|(_, ids)| ids).collect(), Some(0))
                })
                .transpose()?;
            let mut completed: Vec<&MxArray> = Vec::new();
            completed.push(&logits);
            completed.push(&x);
            for lane in lanes.iter() {
                completed.extend(lane.state.caches.iter().flat_map(LayerCache::arrays));
                if let Some(ticket) = lane.ticket.as_ref() {
                    completed.extend(ticket.arrays());
                }
            }
            if let Some(ref t) = tape {
                completed.push(t);
            }
            completed.extend(planes.iter());
            MxArray::eval_arrays_with_context(&completed, finish_ctx)?;
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes has no paged cache"))?
                .eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
            if let (Some(routes), Some(tape)) = (routes, tape) {
                let layers: Vec<_> = routes.iter().map(|(layer, _)| *layer).collect();
                if !self.weights.commit_device_routes(
                    &layers,
                    &tape.to_uint32()?,
                    total_rows * self.config.num_experts_per_tok,
                )? {
                    return Err(Error::from_reason(
                        "Qwen4 verify_lanes routes lost their expert banks",
                    ));
                }
            }
        }
        Ok(logits)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(in super::super) fn verify_lanes_layer(
        &mut self,
        x: &MxArray,
        lanes: &mut [VerifyLane],
        i: usize,
    ) -> Result<MxArray> {
        let mut no_ple = None;
        let (out, _, _) =
            self.verify_lanes_layer_with_layout(x, lanes, i, None, None, None, false, &mut no_ple)?;
        Ok(out)
    }

    /// Mix PLE `key`/`value` into `x` across `lanes` at layer `i` and populate
    /// each lane's `PleVerifyTape { pre_conv, conv_in }`, dispatching single-pass
    /// CUDA or Metal fused `ple_gate_conv_tree_metal` when `allow_fused` and
    /// geometry are eligible, falling back cleanly to `ple_pre_conv` +
    /// `ple_conv_stateless`.
    fn verify_lanes_ple_mix(
        &mut self,
        x: &MxArray,
        key: &MxArray,
        value: &MxArray,
        lanes: &mut [VerifyLane],
        i: usize,
        allow_fused: bool,
    ) -> Result<MxArray> {
        let dtype = x.dtype()?;
        let width = x.shape_at(2)?;
        let is_single_lane = lanes.len() == 1;
        let cuda_fused_ple = allow_fused
            && super::super::cuda_qwen4_fast_enabled()
            && self.config.hidden_size == 2560
            && self.config.hc_count == 4
            && self.config.ple_conv_kernel_size == 4
            && self.config.ngram_size == 3
            && dtype == DType::BFloat16
            && key.dtype()? == DType::BFloat16
            && value.dtype()? == DType::BFloat16;
        let metal_fused_ple = allow_fused
            && !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && self.config.hidden_size >= 64
            && self.config.hidden_size <= 4096
            && self.config.hidden_size.is_multiple_of(64)
            && self.config.hc_count == 4
            && self.config.ple_conv_kernel_size == 4
            && self.config.ngram_size == 3
            && dtype == DType::BFloat16
            && key.dtype()? == DType::BFloat16
            && value.dtype()? == DType::BFloat16;
        let mut fused_result: Option<(Vec<MxArray>, Vec<(Option<MxArray>, MxArray)>)> = None;
        if cuda_fused_ple || metal_fused_ple {
            let (norm_key_w, norm_query_w, norm_conv_w, conv_w) = if !self.in_mtp()
                && let Some(Some(meta)) = self.ple_meta.get(i)
            {
                (
                    self.weights.dense(&meta.norm_key)?,
                    self.weights.dense(&meta.norm_query)?,
                    self.weights.dense(&meta.norm_conv)?,
                    self.weights.dense(&meta.conv1d)?,
                )
            } else {
                let p = format!("layers.{i}.ple");
                let g = format!("blk.{i}");
                (
                    self.dense(
                        &format!("{p}.norm_key.weight"),
                        &format!("{g}.ple_norm_key.weight"),
                    )?,
                    self.dense(
                        &format!("{p}.norm_query.weight"),
                        &format!("{g}.ple_norm_query.weight"),
                    )?,
                    self.dense(
                        &format!("{p}.norm_conv.weight"),
                        &format!("{g}.ple_norm_conv.weight"),
                    )?,
                    self.dense(
                        &format!("{p}.conv1d.weight"),
                        &format!("{g}.ple_conv1d.weight"),
                    )?,
                )
            };
            let eps = self.config.rms_norm_eps as f32;
            let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
            let kernel_size = self.config.ple_conv_kernel_size;
            let dilation = self.config.ngram_size;
            let mut parts = Vec::with_capacity(lanes.len());
            let mut tapes = Vec::with_capacity(lanes.len());
            let mut offset = 0i64;
            let mut all_ok = true;
            for lane in lanes.iter() {
                let r_l = lane.tokens.len();
                let lo = offset;
                let hi = offset + r_l as i64;
                let pre_conv = lane.state.caches[i].ple_conv.clone();
                if cuda_fused_ple {
                    let (lane_x, lane_key, lane_value) = if is_single_lane {
                        (x.clone(), key.clone(), value.clone())
                    } else {
                        (
                            x.slice_axis(1, lo, hi)?,
                            key.slice_axis(1, lo, hi)?,
                            value.slice_axis(1, lo, hi)?,
                        )
                    };
                    if let Some((out, conv_in)) = crate::kernels::qwen4::ple_gate_conv_tree_cuda(
                        &lane_x,
                        &lane_key,
                        &lane_value,
                        &norm_key_w,
                        &norm_query_w,
                        &norm_conv_w,
                        &conv_w,
                        pre_conv.as_ref(),
                        None,
                        eps,
                        weight_offset,
                        true,
                    )? {
                        parts.push(out);
                        tapes.push((pre_conv, conv_in));
                    } else {
                        all_ok = false;
                        break;
                    }
                } else {
                    let parent_i32 = self.ple_chain_parent(r_l)?;
                    let metal_out = if is_single_lane {
                        crate::kernels::qwen4::metal::ple_gate_conv_tree_metal(
                            x,
                            key,
                            value,
                            &norm_key_w,
                            &norm_query_w,
                            &norm_conv_w,
                            &conv_w,
                            pre_conv.as_ref(),
                            &parent_i32,
                            kernel_size,
                            dilation,
                            eps,
                            weight_offset,
                            true,
                            true,
                        )?
                    } else {
                        let lane_x = x.slice_axis(1, lo, hi)?;
                        let lane_key = key.slice_axis(1, lo, hi)?;
                        let lane_value = value.slice_axis(1, lo, hi)?;
                        crate::kernels::qwen4::metal::ple_gate_conv_tree_metal(
                            &lane_x,
                            &lane_key,
                            &lane_value,
                            &norm_key_w,
                            &norm_query_w,
                            &norm_conv_w,
                            &conv_w,
                            pre_conv.as_ref(),
                            &parent_i32,
                            kernel_size,
                            dilation,
                            eps,
                            weight_offset,
                            true,
                            true,
                        )?
                    };
                    if let Some((out, Some(conv_in))) = metal_out {
                        parts.push(out);
                        tapes.push((pre_conv, conv_in));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                offset = hi;
            }
            if all_ok {
                fused_result = Some((parts, tapes));
            }
        }
        if let Some((mut parts, tapes)) = fused_result {
            for (lane, (pre_conv, conv_in)) in lanes.iter_mut().zip(tapes) {
                if let Some(ticket) = lane.ticket.as_mut() {
                    ticket.ple_tapes[i] = Some(PleVerifyTape { pre_conv, conv_in });
                }
            }
            if parts.len() == 1 {
                Ok(parts.remove(0))
            } else {
                MxArray::concatenate_many(parts.iter().collect(), Some(1))
            }
        } else {
            // Token-independent PLE pre-conv stage ONCE across all [1, T_tot, 4H] rows.
            let (gated_value, conv_in) = self.ple_pre_conv(x, key, value, i)?;
            let mut parts = Vec::with_capacity(lanes.len());
            let mut offset = 0i64;
            for lane in lanes.iter_mut() {
                let r_l = lane.tokens.len() as i64;
                let lo = offset;
                let hi = offset + r_l;
                let (lane_x, lane_val, lane_conv_in) = if is_single_lane {
                    (x.clone(), gated_value.clone(), conv_in.clone())
                } else {
                    (
                        x.slice_axis(1, lo, hi)?,
                        gated_value.slice_axis(1, lo, hi)?,
                        conv_in.slice_axis(1, lo, hi)?,
                    )
                };
                let pre_conv = lane.state.caches[i].ple_conv.clone();
                let convolved = self.ple_conv_stateless(&lane_conv_in, pre_conv.as_ref(), i)?;
                let out = lane_x.add(&lane_val.add(&convolved)?)?;
                if let Some(ticket) = lane.ticket.as_mut() {
                    ticket.ple_tapes[i] = Some(PleVerifyTape {
                        pre_conv,
                        conv_in: lane_conv_in.reshape(&[r_l, width])?,
                    });
                }
                parts.push(out);
                offset = hi;
            }
            if parts.len() == 1 {
                Ok(parts.remove(0))
            } else {
                MxArray::concatenate_many(parts.iter().collect(), Some(1))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_lanes_layer_with_layout(
        &mut self,
        x: &MxArray,
        lanes: &mut [VerifyLane],
        i: usize,
        wave_qsa_layout: Option<&WaveQsaLayout>,
        wave_gdn_layout: Option<&WaveGdnLayout>,
        attn_normed: Option<&MxArray>,
        want_mix: bool,
        pending_ple: &mut Option<ple::PendingPleBatch>,
    ) -> Result<(MxArray, Option<MxArray>, Option<MxArray>)> {
        let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
        let x = if has_ple {
            let dtype = x.dtype()?;
            let embeddings = match self.finish_async_ple(pending_ple, i, dtype)? {
                Some(emb) => emb,
                None => {
                    if lanes.len() <= LANE_ROWS {
                        let mut specs = [(&[][..], &[][..]); LANE_ROWS];
                        for (slot, lane) in specs[..lanes.len()].iter_mut().zip(lanes.iter()) {
                            *slot = (lane.state.history.as_slice(), lane.tokens.as_slice());
                        }
                        self.ple_embeddings_lanes(&specs[..lanes.len()], i, dtype)?
                    } else {
                        let specs: Vec<(&[u32], &[u32])> = lanes
                            .iter()
                            .map(|l| (l.state.history.as_slice(), l.tokens.as_slice()))
                            .collect();
                        self.ple_embeddings_lanes(&specs, i, dtype)?
                    }
                }
            };
            let (key, value) = self.ple_projections(&embeddings, i)?;
            self.verify_lanes_ple_mix(x, &key, &value, lanes, i, true)?
        } else {
            x.clone()
        };
        let (mixed, gate) = self.hyper_rows(
            &x,
            &format!("layers.{i}.attn_hyper_connection"),
            &format!("blk.{i}.hc_attn"),
            true,
            if has_ple { None } else { attn_normed },
        )?;
        let tapped_mix = want_mix.then(|| mixed.clone());
        let branch = if self.config.linear(i) {
            let p = format!("layers.{i}.linear_attn");
            let g = format!("blk.{i}");
            let projections = self.gdn_projections(&mixed, &p, &g)?;
            let dtype = mixed.dtype()?;
            let out =
                self.gdn_verify_lanes_layer(dtype, &projections, lanes, i, wave_gdn_layout)?;
            self.linear_rows(
                &out,
                &format!("{p}.out_proj.weight"),
                &format!("{g}.ssm_out.weight"),
            )?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
            let out =
                self.qsa_verify_lanes_layer(&mixed, &projections, lanes, i, wave_qsa_layout)?;
            self.linear_rows(
                &out,
                &format!("layers.{i}.self_attn.o_proj.weight"),
                &format!("blk.{i}.attn_output.weight"),
            )?
        };
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 attention is missing its injection gate"))?;
        let (x, normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
        let (mixed, gate) = self.hyper_rows(
            &x,
            &format!("layers.{i}.mlp_hyper_connection"),
            &format!("blk.{i}.hc_ffn"),
            true,
            normed.as_ref(),
        )?;
        let branch = self.moe_rows(&mixed, i)?;
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 MLP is missing its injection gate"))?;
        let (next, next_normed) = self.inject_for_next_layer_or_output(&x, &branch, &gate, i)?;
        Ok((next, next_normed, tapped_mix))
    }

    /// Inject `branch` into `x` and fuse the next layer's `hc_attn_norm` (when
    /// not a PLE layer) or `output_hc_norm` (at the last layer) via AOT
    /// `inject_norm` on Metal/CUDA.
    pub(super) fn inject_for_next_layer_or_output(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        i: usize,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let fuse_fast = super::super::cuda_qwen4_fast_enabled()
            || (self.gguf() && crate::engine::persistence::compiled_forward_backend_available());
        let next_layer = i + 1;
        if fuse_fast && next_layer < self.config.num_hidden_layers {
            if !self.config.ple_layer_ids.contains(&(next_layer + 1)) {
                return self.inject_for_hyper(
                    x,
                    branch,
                    gate,
                    &format!("layers.{next_layer}.attn_hyper_connection.hc_norm.weight"),
                    &format!("blk.{next_layer}.hc_attn_norm.weight"),
                    true,
                );
            }
        } else if fuse_fast && next_layer == self.config.num_hidden_layers && !self.in_mtp() {
            return self.inject_for_hyper(
                x,
                branch,
                gate,
                "hyper_connection_mixer.hc_norm.weight",
                "output_hc_norm.weight",
                true,
            );
        }
        Ok((Self::inject(x, branch, gate)?, None))
    }

    /// Batched Metal AOT `gdn_decode_batch` across all `L` AR lanes in ONE
    /// dispatch (zero per-lane `row(j)` / `complete_gdn` / `concatenate_many`).
    fn gdn_lanes_step_layer(
        &mut self,
        dtype: DType,
        projections: &GdnProjections,
        lanes: &mut [Lane],
        i: usize,
    ) -> Result<Option<MxArray>> {
        let c = self.config.clone();
        let (kh, nh, kd, vd) = (
            c.linear_num_key_heads as i64,
            c.linear_num_value_heads as i64,
            c.linear_key_head_dim as i64,
            c.linear_value_head_dim as i64,
        );
        if !self.gguf()
            || super::super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || dtype != DType::BFloat16
            || !c.gdn_metal_heads_supported()
            || !(2..=8).contains(&c.linear_conv_kernel_dim)
            || c.output_gate_type != "sigmoid"
            || projections.qkv.dtype()? != DType::BFloat16
            || projections.z.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        let conv_w = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ssm_conv1d.weight"),
        )?;
        if conv_w.dtype()? != DType::Float32 {
            return Ok(None);
        }
        let (scale, dt) = self.gdn_scale_dt(i, &p, &g)?;
        let norm_raw = self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?;
        let norm_w = if norm_raw.dtype()? == DType::Float32 {
            norm_raw
        } else {
            norm_raw.astype(DType::Float32)?
        };
        let hist_len = (c.linear_conv_kernel_dim - 1) as i64;
        let qkv_width = 2 * kh * kd + nh * vd;
        let mut states = Vec::with_capacity(lanes.len());
        let mut convs = Vec::with_capacity(lanes.len());
        for lane in lanes.iter() {
            let s = match &lane.state.caches[i].recurrent {
                Some(s) => {
                    let s = if s.dtype()? == DType::Float32 {
                        s.clone()
                    } else {
                        s.astype(DType::Float32)?
                    };
                    s.reshape(&[1, nh, vd, kd])?
                }
                None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            };
            let h = match &lane.state.caches[i].conv {
                Some(h) => h.reshape(&[1, hist_len, qkv_width])?,
                None => MxArray::zeros(&[1, hist_len, qkv_width], Some(DType::BFloat16))?,
            };
            states.push(s);
            convs.push(h);
        }
        let state_in = MxArray::concatenate_many(states.iter().collect(), Some(0))?;
        let conv_in = MxArray::concatenate_many(convs.iter().collect(), Some(0))?;
        let Some((y, state_out, conv_out)) = crate::kernels::qwen4::metal::gdn_decode_batch(
            &projections.qkv,
            &projections.z,
            &projections.a,
            &projections.b,
            &conv_w,
            &scale,
            &dt,
            &norm_w,
            &state_in,
            &conv_in,
            c.rms_norm_eps,
        )?
        else {
            return Ok(None);
        };
        for (j, lane) in lanes.iter_mut().enumerate() {
            lane.state.caches[i].recurrent =
                Some(state_out.slice_axis(0, j as i64, j as i64 + 1)?);
            lane.state.caches[i].conv = Some(
                conv_out
                    .slice_axis(0, j as i64, j as i64 + 1)?
                    .reshape(&[hist_len, qkv_width])?,
            );
        }
        Ok(Some(y))
    }

    /// The lane's frontier check, its page cursor's record, its row
    /// requests and its embedding, as the stream entering layer 0.
    fn lane_start(
        &mut self,
        seq: SeqId,
        token: u32,
        recorded: &mut Vec<(SeqId, usize)>,
    ) -> Result<MxArray> {
        let base = self.history.len();
        if base + 1 > self.context_window || token as usize >= self.config.vocab_size {
            return Err(Error::from_reason(
                "Qwen4 lane token exceeds vocabulary/context",
            ));
        }
        self.paged_chunk_start = base;
        let adapter = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 lane step has no paged cache"))?;
        if adapter.request_tokens() != self.history {
            return Err(Error::from_reason("Qwen4 lane frontier mismatch"));
        }
        adapter
            .record_tokens(&[token])
            .map_err(Error::from_reason)?;
        // Register rollback IMMEDIATELY after `record_tokens` succeeds so a
        // subsequent prefetch or embedding lookup failure rolls back this lane.
        recorded.push((seq, 1));
        #[cfg(test)]
        check_fail_lane_start_after_record()?;
        if self.gguf() && self.weights.can_direct_inline(super::ple::GGUF_PLE_KEY) {
            // PLE rows are hashed and launched ONCE across all lanes in `lanes_pass`
            // via `begin_async_ple_lanes` before Layer 0; prefetch embedding only here.
            let embedding = self.embed_key();
            if !self.weights.skips_row_prefetch(&embedding) {
                self.weights
                    .prefetch_table_rows(&embedding, &[token as usize])?;
            }
        } else {
            self.prefetch_window_rows(&[token], &[], true)?;
        }
        MxArray::tile(
            &self.embed_token(token)?,
            &[1, 1, self.config.hc_count as i32],
        )
    }

    /// Layer `i` over the lanes' `[1, rows, 4H]` streams.
    #[allow(clippy::too_many_arguments)]
    fn lanes_layer(
        &mut self,
        x: &MxArray,
        lanes: &mut [Lane],
        i: usize,
        wave_qsa_layout: Option<&WaveQsaLayout>,
        wave_gdn_layout: Option<&WaveGdnLayout>,
        attn_normed: Option<&MxArray>,
        want_mix: bool,
        pending_ple: &mut Option<ple::PendingPleBatch>,
    ) -> Result<(MxArray, Option<MxArray>, Option<MxArray>)> {
        let row = |a: &MxArray, j: usize| a.slice_axis(1, j as i64, j as i64 + 1);
        let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
        let x = if has_ple {
            let dtype = x.dtype()?;
            let embeddings = match self.finish_async_ple(pending_ple, i, dtype)? {
                Some(emb) => emb,
                None => {
                    if lanes.len() <= LANE_ROWS {
                        let mut specs = [(&[][..], &[][..]); LANE_ROWS];
                        for (slot, lane) in specs[..lanes.len()].iter_mut().zip(lanes.iter()) {
                            *slot = (
                                lane.state.history.as_slice(),
                                std::slice::from_ref(&lane.token),
                            );
                        }
                        self.ple_embeddings_lanes(&specs[..lanes.len()], i, dtype)?
                    } else {
                        let specs: Vec<(&[u32], &[u32])> = lanes
                            .iter()
                            .map(|l| (l.state.history.as_slice(), std::slice::from_ref(&l.token)))
                            .collect();
                        self.ple_embeddings_lanes(&specs, i, dtype)?
                    }
                }
            };
            let (key, value) = self.ple_projections(&embeddings, i)?;
            let mut parts = Vec::with_capacity(lanes.len());
            for (j, lane) in lanes.iter_mut().enumerate() {
                let input = row(x, j)?;
                let (key, value) = (row(&key, j)?, row(&value, j)?);
                let out = self.as_lane(lane, false, |d| {
                    let mut cache = std::mem::take(&mut d.caches[i]);
                    let out = d.ple_mix_with_residual(&input, &key, &value, i, &mut cache, true);
                    d.caches[i] = cache;
                    out
                })?;
                parts.push(out);
            }
            MxArray::concatenate_many(parts.iter().collect(), Some(1))?
        } else {
            x.clone()
        };
        let (mixed, gate) = self.hyper_rows(
            &x,
            &format!("layers.{i}.attn_hyper_connection"),
            &format!("blk.{i}.hc_attn"),
            true,
            if has_ple { None } else { attn_normed },
        )?;
        let tapped_mix = want_mix.then(|| mixed.clone());
        let branch = if self.config.linear(i) {
            let p = format!("layers.{i}.linear_attn");
            let g = format!("blk.{i}");
            let projections = self.gdn_projections(&mixed, &p, &g)?;
            let dtype = mixed.dtype()?;
            let out = if let Some(batched) =
                self.gdn_lanes_step_layer_cuda(&projections, lanes, i, wave_gdn_layout)?
            {
                batched
            } else if let Some(batched) =
                self.gdn_lanes_step_layer(dtype, &projections, lanes, i)?
            {
                batched
            } else {
                let mut outputs = Vec::with_capacity(lanes.len());
                for (j, lane) in lanes.iter_mut().enumerate() {
                    let projections = projections.row(j)?;
                    outputs.push(self.as_lane(lane, false, |d| {
                        let mut cache = std::mem::take(&mut d.caches[i]);
                        let out = d.gdn_mix(dtype, &projections, i, &mut cache);
                        d.caches[i] = cache;
                        out
                    })?);
                }
                MxArray::concatenate_many(outputs.iter().collect(), Some(1))?
            };
            self.linear_rows(
                &out,
                &format!("{p}.out_proj.weight"),
                &format!("{g}.ssm_out.weight"),
            )?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
            let out = if let Some(batched) =
                self.qsa_lanes_step_layer(&mixed, &projections, lanes, i, wave_qsa_layout)?
            {
                batched
            } else {
                let mut outputs = Vec::with_capacity(lanes.len());
                for (j, lane) in lanes.iter_mut().enumerate() {
                    let input = row(&mixed, j)?;
                    let projections = projections.row(j)?;
                    outputs.push(self.as_lane(lane, true, |d| {
                        d.paged_chunk_start = d.history.len();
                        let mut cache = std::mem::take(&mut d.caches[i]);
                        let out =
                            d.attention_projected(&input, i, &mut cache, &projections, false, true);
                        d.caches[i] = cache;
                        out
                    })?);
                }
                MxArray::concatenate_many(outputs.iter().collect(), Some(1))?
            };
            self.linear_rows(
                &out,
                &format!("layers.{i}.self_attn.o_proj.weight"),
                &format!("blk.{i}.attn_output.weight"),
            )?
        };
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 attention is missing its injection gate"))?;
        let (x, normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
        let (mixed, gate) = self.hyper_rows(
            &x,
            &format!("layers.{i}.mlp_hyper_connection"),
            &format!("blk.{i}.hc_ffn"),
            true,
            normed.as_ref(),
        )?;
        let branch = self.moe_rows(&mixed, i)?;
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 MLP is missing its injection gate"))?;
        let (next, next_normed) = self.inject_for_next_layer_or_output(&x, &branch, &gate, i)?;
        Ok((next, next_normed, tapped_mix))
    }
}

#[cfg(test)]
mod verify_lanes_ple_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn verify_lanes_metal_fused_ple_matches_unfused_b1_and_b4() {
        if !cfg!(target_os = "macos")
            || crate::models::qwen4_exp::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp");
        let raw_cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap())
                .unwrap();
        let cfg = crate::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
        let store = crate::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
        let mut decoder = Decoder::new(cfg, store).unwrap();

        // Upgrade fixture geometry to Metal fused PLE requirements (`H=64, hc=4, k=4, d=3`).
        let h: usize = 64;
        let hc: usize = 4;
        let w: usize = h * hc;
        let ple_layer: usize = 1; // layer_id = 2
        let mut upgraded = (*decoder.config).clone();
        upgraded.hidden_size = h;
        upgraded.hc_count = hc;
        upgraded.ple_conv_kernel_size = 4;
        upgraded.ngram_size = 3;
        upgraded.ple_layer_ids = vec![ple_layer + 1];
        decoder.config = std::sync::Arc::new(upgraded);

        let det_f32 = |n: usize, seed: u32, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|idx| {
                    let mut v = (idx as u32).wrapping_mul(0x9E37_79B1).wrapping_add(seed);
                    v ^= v >> 16;
                    v = v.wrapping_mul(0x045D_9F3B);
                    let unit = ((v & 0xFFFF) as f32 / 32767.5) - 1.0;
                    unit * amp
                })
                .collect()
        };
        let make_dense_weight = |arr: MxArray| crate::models::qwen4_exp::weights::Weight {
            values: arr,
            dense_bf16: None,
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        };
        let nk_w = MxArray::from_float32(&det_f32(w, 101, 0.35), &[1, w as i64]).unwrap();
        let nq_w = MxArray::from_float32(&det_f32(w, 107, 0.35), &[1, w as i64]).unwrap();
        let nc_w = MxArray::from_float32(&det_f32(w, 113, 0.35), &[1, w as i64]).unwrap();
        let conv_w = MxArray::from_float32(&det_f32(w * 4, 127, 0.3), &[w as i64, 4]).unwrap();

        let nk_name = decoder.key("layers.1.ple.norm_key.weight", "blk.1.ple_norm_key.weight");
        let nq_name = decoder.key(
            "layers.1.ple.norm_query.weight",
            "blk.1.ple_norm_query.weight",
        );
        let nc_name = decoder.key(
            "layers.1.ple.norm_conv.weight",
            "blk.1.ple_norm_conv.weight",
        );
        let conv_name = decoder.key("layers.1.ple.conv1d.weight", "blk.1.ple_conv1d.weight");
        decoder
            .weights
            .install_test_bank(&nk_name, vec![w], make_dense_weight(nk_w));
        decoder
            .weights
            .install_test_bank(&nq_name, vec![w], make_dense_weight(nq_w));
        decoder
            .weights
            .install_test_bank(&nc_name, vec![w], make_dense_weight(nc_w));
        decoder
            .weights
            .install_test_bank(&conv_name, vec![w, 4], make_dense_weight(conv_w));

        let max_diff = |a: &MxArray, b: &MxArray| -> f32 {
            let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
            let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert_eq!(av.len(), bv.len());
            av.iter()
                .zip(bv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        let layers = decoder.config.num_hidden_layers;
        for (label, lens) in [("B=1", &[5usize][..]), ("B=4", &[1usize, 3, 4, 8][..])] {
            let total_rows: usize = lens.iter().sum();
            let x = MxArray::from_float32(
                &det_f32(total_rows * w, 211 + total_rows as u32, 0.6),
                &[1, total_rows as i64, w as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let key = MxArray::from_float32(
                &det_f32(total_rows * w, 223 + total_rows as u32, 0.6),
                &[1, total_rows as i64, w as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let value = MxArray::from_float32(
                &det_f32(total_rows * h, 229 + total_rows as u32, 0.6),
                &[1, total_rows as i64, h as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            let build_lanes = || -> Vec<VerifyLane> {
                lens.iter()
                    .enumerate()
                    .map(|(idx, &r)| {
                        let mut state = DecoderState {
                            caches: (0..layers).map(|_| LayerCache::default()).collect(),
                            ..DecoderState::default()
                        };
                        // Mix `pre_conv = None` (lane 0) and `Some(hist)` (other lanes).
                        if idx > 0 || lens.len() == 1 {
                            let hist = MxArray::from_float32(
                                &det_f32(9 * w, 307 + idx as u32 * 17, 0.3),
                                &[9, w as i64],
                            )
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                            state.caches[ple_layer].ple_conv = Some(hist);
                        }
                        let tokens: Vec<u32> =
                            (0..r).map(|j| ((idx * 7 + j + 1) % 64) as u32).collect();
                        VerifyLane {
                            seq: (idx + 1) as SeqId,
                            ticket: Some(VerifyLaneTicket::new(idx * 4, tokens.clone(), layers)),
                            tokens,
                            state,
                        }
                    })
                    .collect()
            };

            let mut fused_lanes = build_lanes();
            let mut ref_lanes = build_lanes();

            let fused_out = decoder
                .verify_lanes_ple_mix(&x, &key, &value, &mut fused_lanes, ple_layer, true)
                .unwrap();
            let ref_out = decoder
                .verify_lanes_ple_mix(&x, &key, &value, &mut ref_lanes, ple_layer, false)
                .unwrap();

            let out_diff = max_diff(&fused_out, &ref_out);
            assert!(
                out_diff < 3e-2,
                "{label}: Metal fused verify_lanes PLE output drifted from unfused (max_diff={out_diff})"
            );

            for (lane_idx, (fl, rl)) in fused_lanes.iter().zip(ref_lanes.iter()).enumerate() {
                let r = fl.tokens.len();
                assert!(
                    decoder.ple_chain_parents[r - 1].is_some(),
                    "{label}: expected cached ple_chain_parents[{}]",
                    r - 1
                );
                let ft = fl.ticket.as_ref().unwrap().ple_tapes[ple_layer]
                    .as_ref()
                    .expect("fused lane must populate PleVerifyTape");
                let rt = rl.ticket.as_ref().unwrap().ple_tapes[ple_layer]
                    .as_ref()
                    .expect("unfused lane must populate PleVerifyTape");
                assert_eq!(ft.pre_conv.is_some(), rt.pre_conv.is_some());
                assert_eq!(
                    ft.conv_in.shape().unwrap().as_ref(),
                    rt.conv_in.shape().unwrap().as_ref(),
                    "{label} lane {lane_idx}: conv_in shape mismatch"
                );
                let conv_diff = max_diff(&ft.conv_in, &rt.conv_in);
                assert!(
                    conv_diff < 3e-2,
                    "{label} lane {lane_idx}: PleVerifyTape.conv_in drifted (max_diff={conv_diff})"
                );
            }

            // Bitwise (0-ULP) parity check against Metal AR `ple_mix_with_residual`
            // (`ple_gate_conv_metal`) for EVERY lane's output AND committed `ple_conv`
            // history after a partial accept (`keep = r.min(3)`): proves `verify_lanes`
            // Metal fused PLE matches Metal AR decode & solo tree bit-for-bit.
            let mut ar_offset = 0i64;
            for (lane_idx, fl) in fused_lanes.iter().enumerate() {
                let r = fl.tokens.len();
                let lo = ar_offset;
                let hi = ar_offset + r as i64;
                ar_offset = hi;
                let lx = x.slice_axis(1, lo, hi).unwrap();
                let lk = key.slice_axis(1, lo, hi).unwrap();
                let lv = value.slice_axis(1, lo, hi).unwrap();
                let mut ar_cache = LayerCache {
                    ple_conv: fl.state.caches[ple_layer].ple_conv.clone(),
                    ..Default::default()
                };
                let ar_out = decoder
                    .ple_mix_with_residual(&lx, &lk, &lv, ple_layer, &mut ar_cache, true)
                    .unwrap();
                let lane_fused = fused_out.slice_axis(1, lo, hi).unwrap();
                assert_eq!(
                    lane_fused.to_uint16_native().unwrap(),
                    ar_out.to_uint16_native().unwrap(),
                    "{label} lane {lane_idx}: verify_lanes Metal fused PLE output must be 0-ULP identical to Metal AR ple_mix_with_residual"
                );
                // Also verify committed `ple_conv` history after partial accept
                // matches running Metal AR over the accepted prefix `keep` tokens.
                let keep = r.min(3);
                let mut partial_cache = LayerCache {
                    ple_conv: fl.state.caches[ple_layer].ple_conv.clone(),
                    ..Default::default()
                };
                let _ = decoder
                    .ple_mix_with_residual(
                        &lx.slice_axis(1, 0, keep as i64).unwrap(),
                        &lk.slice_axis(1, 0, keep as i64).unwrap(),
                        &lv.slice_axis(1, 0, keep as i64).unwrap(),
                        ple_layer,
                        &mut partial_cache,
                        true,
                    )
                    .unwrap();
                let ft = fl.ticket.as_ref().unwrap().ple_tapes[ple_layer]
                    .as_ref()
                    .unwrap();
                let committed_hist = crate::models::qwen4_exp::math::advance_conv_history(
                    ft.pre_conv.as_ref(),
                    &ft.conv_in,
                    keep,
                    4,
                    3,
                )
                .unwrap()
                .unwrap();
                assert_eq!(
                    committed_hist.to_uint16_native().unwrap(),
                    partial_cache
                        .ple_conv
                        .as_ref()
                        .unwrap()
                        .to_uint16_native()
                        .unwrap(),
                    "{label} lane {lane_idx}: committed ple_conv history after partial accept must be 0-ULP identical to Metal AR"
                );
            }
        }
    }
}
