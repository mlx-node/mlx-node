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

/// One sequence's row of a lane step: its next token and its state, out of
/// the decoder while the step runs.
pub(in super::super) struct Lane {
    pub(in super::super) seq: SeqId,
    pub(in super::super) token: u32,
    pub(in super::super) state: DecoderState,
}

/// One sequence's slice of a batched multi-lane speculative verify wave.
pub(in super::super) struct VerifyLane {
    pub(in super::super) seq: SeqId,
    pub(in super::super) tokens: Vec<u32>,
    pub(in super::super) state: DecoderState,
    /// `after[j]` is this lane's `DecoderState` after verifying `tokens[..=j]`.
    pub(in super::super) after: Vec<DecoderState>,
    /// Captured hidden taps for this lane's `tokens` (if tapping was enabled).
    pub(in super::super) taps: Option<TappedRows>,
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
    }

    /// `run` with `state` in the decoder and, with `pages`, `seq`'s page table active.
    fn as_seq_state<R>(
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

    /// [`lanes_step`] with optional per-lane hidden tap capture (used when
    /// 0-draft multi-lane `verify_mtp` dispatches through `lanes_step`).
    pub(in super::super) fn lanes_step_with_taps(
        &mut self,
        lanes: &mut [Lane],
        capture_taps: bool,
    ) -> Result<(MxArray, Vec<Option<TappedRows>>)> {
        if !(2..=LANE_ROWS).contains(&lanes.len()) {
            return Err(Error::from_reason(format!(
                "Qwen4 lane step takes 2-{LANE_ROWS} rows, not {}",
                lanes.len()
            )));
        }
        self.rotary_tables.get_mut().clear();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let result = self.lanes_pass(lanes, capture_taps);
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
        }
        result
    }

    fn lanes_pass(
        &mut self,
        lanes: &mut [Lane],
        capture_taps: bool,
    ) -> Result<(MxArray, Vec<Option<TappedRows>>)> {
        let rows = lanes.len();
        let tap_layers: Vec<usize> = if capture_taps {
            self.hidden_tap_layers()
                .map(<[usize]>::to_vec)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut tap_buffers: Vec<Vec<Option<MxArray>>> = if tap_layers.is_empty() {
            Vec::new()
        } else {
            vec![vec![None; tap_layers.len()]; rows]
        };
        let base_positions: Vec<usize> = lanes.iter().map(|l| l.state.history.len()).collect();
        let mut starts = Vec::with_capacity(rows);
        for lane in lanes.iter_mut() {
            let token = lane.token;
            starts.push(self.as_lane(lane, true, |d| d.lane_start(token))?);
        }
        let mut x = MxArray::concatenate_many(starts.iter().collect(), Some(1))?;
        drop(starts);
        let direct_metal = self
            .weights
            .direct_identity_ready(self.config.num_hidden_layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        for i in 0..self.config.num_hidden_layers {
            let next = self.lanes_layer(&x, lanes, i)?;
            if !tap_layers.is_empty()
                && let Some(slot) = tap_layers.iter().position(|&l| l == i)
            {
                let mean =
                    hidden_taps::stream_mean(&next, self.config.hc_count, self.config.hidden_size)?;
                for (j, buf) in tap_buffers.iter_mut().enumerate() {
                    buf[slot] = Some(mean.slice_axis(1, j as i64, j as i64 + 1)?);
                }
            }
            if !direct_metal || matches!(i, 0 | 8 | 16 | 24 | 32 | 40) {
                self.submit(&[&next], "qwen4::decoder::lanes_layer")?;
            }
            x = next;
        }
        super::super::memory::maintain_freelist(self.weights.plan.physical_bytes);
        let (mixed, _) = self.hyper_rows(&x, "hyper_connection_mixer", "output_hc", false, None)?;
        let logits = self
            .linear_rows(&mixed, "lm_head.weight", "output.weight")?
            .reshape(&[rows as i64, 1, -1])?;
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
            // Direct-mode Metal: async pool writes + async barrier on states/planes/taps,
            // returning lazy `logits` so decode + KV writes + sampling join in ONE sync.
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 lane step has no paged cache"))?
                .async_eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
            let state_and_planes: Vec<_> = std::iter::once(&x)
                .chain(
                    lanes
                        .iter()
                        .flat_map(|lane| lane.state.caches.iter().flat_map(LayerCache::arrays)),
                )
                .chain(lane_taps.iter().flatten().flat_map(|t| t.hidden.iter()))
                .chain(planes.iter())
                .collect();
            MxArray::flush_graph_barrier_with_context(&state_and_planes, "qwen4::decoder::lanes")?;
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

    /// Batched multi-lane speculative verification: runs ONE 48-layer forward
    /// pass across `lanes` (`lanes.len() >= 2`, total rows `<= 16`), reading
    /// 125B weights once instead of once per lane. Every row carries the exact
    /// bits of a solo `verify_chunk` on its sequence.
    pub(in super::super) fn verify_lanes(
        &mut self,
        lanes: &mut [VerifyLane],
        capture_taps: bool,
    ) -> Result<MxArray> {
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        if lanes.len() < 2
            || !(2..=VERIFY_LANE_MAX_TOTAL_ROWS).contains(&total_rows)
            || lanes
                .iter()
                .any(|l| l.tokens.is_empty() || l.tokens.len() > 4)
        {
            return Err(Error::from_reason(format!(
                "Qwen4 batched verify requires >=2 lanes and 2-{VERIFY_LANE_MAX_TOTAL_ROWS} total rows (got {} lanes, {total_rows} rows)",
                lanes.len()
            )));
        }
        self.settle_cuda_pending_gdn()?;
        self.rotary_tables.get_mut().clear();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        self.index_planes = Some(Vec::new());
        let result = self.verify_lanes_pass(lanes, total_rows, capture_taps);
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.index_planes = None;
        self.rotary_tables.get_mut().clear();
        if result.is_ok() {
            #[cfg(test)]
            {
                self.verify_lane_waves += 1;
            }
        } else {
            crate::array::synchronize();
        }
        result
    }

    fn verify_lanes_pass(
        &mut self,
        lanes: &mut [VerifyLane],
        total_rows: usize,
        capture_taps: bool,
    ) -> Result<MxArray> {
        let layers = self.config.num_hidden_layers;
        let tap_layers: Vec<usize> = if capture_taps {
            self.hidden_tap_layers()
                .map(<[usize]>::to_vec)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut tap_buffers: Vec<Vec<Option<MxArray>>> = if tap_layers.is_empty() {
            Vec::new()
        } else {
            vec![vec![None; tap_layers.len()]; lanes.len()]
        };
        let base_positions: Vec<usize> = lanes.iter().map(|l| l.state.history.len()).collect();
        let mut starts = Vec::with_capacity(lanes.len());
        for lane in lanes.iter_mut() {
            let tokens = lane.tokens.clone();
            let start = self.as_seq_state(lane.seq, &mut lane.state, true, |d| {
                d.lane_verify_start(&tokens)
            })?;
            starts.push(start);
            let mut after = Vec::with_capacity(tokens.len());
            for j in 0..tokens.len() {
                let mut hist = lane.state.history.clone();
                hist.extend_from_slice(&tokens[..=j]);
                after.push(DecoderState {
                    caches: vec![LayerCache::default(); layers],
                    history: hist,
                    positions: lane.state.positions.clone(),
                    rope_delta: lane.state.rope_delta,
                    media_digests: lane.state.media_digests.clone(),
                    media_prompt_len: lane.state.media_prompt_len,
                    last_chunk_hidden: Vec::new(),
                    cancelled: lane.state.cancelled.clone(),
                    route_guard: lane.state.route_guard.clone(),
                });
            }
            lane.after = after;
        }
        let mut x = MxArray::concatenate_many(starts.iter().collect(), Some(1))?;
        drop(starts);
        let direct_metal = self.weights.direct_identity_ready(layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        for i in 0..layers {
            let next = self.verify_lanes_layer(&x, lanes, i)?;
            if !tap_layers.is_empty()
                && let Some(slot) = tap_layers.iter().position(|&l| l == i)
            {
                let mean =
                    hidden_taps::stream_mean(&next, self.config.hc_count, self.config.hidden_size)?;
                let mut offset = 0i64;
                for (lane_idx, lane) in lanes.iter().enumerate() {
                    let len = lane.tokens.len() as i64;
                    tap_buffers[lane_idx][slot] = Some(mean.slice_axis(1, offset, offset + len)?);
                    offset += len;
                }
            }
            if !direct_metal || matches!(i, 0 | 8 | 16 | 24 | 32 | 40) {
                self.submit(&[&next], "qwen4::decoder::verify_lanes_layer")?;
            }
            x = next;
        }
        super::super::memory::maintain_freelist(self.weights.plan.physical_bytes);
        let (mixed, _) = self.hyper_rows(&x, "hyper_connection_mixer", "output_hc", false, None)?;
        let logits = self
            .linear_rows(&mixed, "lm_head.weight", "output.weight")?
            .reshape(&[total_rows as i64, 1, -1])?;
        let mut offset = 0i64;
        for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            let r_l = lane.tokens.len();
            let mut hidden_rows = Vec::with_capacity(r_l);
            for (j, after_j) in lane.after.iter_mut().enumerate().take(r_l) {
                let row_h = x.slice_axis(1, offset + j as i64, offset + j as i64 + 1)?;
                after_j.last_chunk_hidden = vec![row_h.clone()];
                hidden_rows.push(row_h);
            }
            offset += r_l as i64;
            lane.state.history.extend_from_slice(&lane.tokens);
            lane.state.last_chunk_hidden = hidden_rows;
            if !tap_layers.is_empty() {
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
                lane.taps = Some(TappedRows {
                    first: base_positions[lane_idx],
                    hidden,
                });
            }
        }
        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes has no paged cache"))?
                .async_eval_pending_pool_writes()
                .map_err(Error::from_reason)?;
            let state_and_taps: Vec<_> = std::iter::once(&x)
                .chain(lanes.iter().flat_map(|lane| {
                    lane.after
                        .iter()
                        .flat_map(DecoderState::arrays)
                        .chain(lane.state.caches.iter().flat_map(LayerCache::arrays))
                        .chain(lane.taps.iter().flat_map(|t| t.hidden.iter()))
                }))
                .chain(planes.iter())
                .collect();
            MxArray::flush_graph_barrier_with_context(
                &state_and_taps,
                "qwen4::decoder::verify_lanes",
            )?;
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
                .chain(lanes.iter().flat_map(|lane| {
                    lane.after
                        .iter()
                        .flat_map(DecoderState::arrays)
                        .chain(lane.state.caches.iter().flat_map(LayerCache::arrays))
                        .chain(lane.taps.iter().flat_map(|t| t.hidden.iter()))
                }))
                .chain(tape.iter())
                .chain(planes.iter())
                .collect();
            MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::verify_lanes")?;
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

    fn lane_verify_start(&mut self, tokens: &[u32]) -> Result<MxArray> {
        let base = self.history.len();
        if base + tokens.len() > self.context_window
            || tokens.iter().any(|&t| t as usize >= self.config.vocab_size)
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
        if adapter.request_tokens() != self.history {
            return Err(Error::from_reason("Qwen4 verify lane frontier mismatch"));
        }
        adapter.record_tokens(tokens).map_err(Error::from_reason)?;
        self.prefetch_window_rows(tokens, &[], true)?;
        let key = self.key("embed_tokens.weight", "token_embd.weight");
        let rows: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        let emb = self.weights.lookup_rows(&key, &rows)?.reshape(&[
            1,
            tokens.len() as i64,
            self.config.hidden_size as i64,
        ])?;
        MxArray::tile(&emb, &[1, 1, self.config.hc_count as i32])
    }

    fn verify_lanes_layer(
        &mut self,
        x: &MxArray,
        lanes: &mut [VerifyLane],
        i: usize,
    ) -> Result<MxArray> {
        let row = |a: &MxArray, j: usize| a.slice_axis(1, j as i64, j as i64 + 1);
        let x = if self.config.ple_layer_ids.contains(&(i + 1)) {
            let dtype = x.dtype()?;
            let mut embeddings = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                let tokens = lane.tokens.clone();
                embeddings.push(self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                    d.ple_embeddings(&tokens, i, dtype)
                })?);
            }
            let embeddings = MxArray::concatenate_many(embeddings.iter().collect(), Some(1))?;
            let (key, value) = self.ple_projections(&embeddings, i)?;
            let mut parts = Vec::with_capacity(lanes.len());
            let mut offset = 0usize;
            for lane in lanes.iter_mut() {
                let r_l = lane.tokens.len();
                let mut lane_parts = Vec::with_capacity(r_l);
                let mut ple_convs = Vec::with_capacity(r_l);
                for j in 0..r_l {
                    let input = row(x, offset + j)?;
                    let (k_j, v_j) = (row(&key, offset + j)?, row(&value, offset + j)?);
                    let (out, saved_conv) =
                        self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                            let mut cache = std::mem::take(&mut d.caches[i]);
                            let out =
                                d.ple_mix_with_residual(&input, &k_j, &v_j, i, &mut cache, true);
                            let conv = cache.ple_conv.clone();
                            d.caches[i] = cache;
                            out.map(|o| (o, conv))
                        })?;
                    lane_parts.push(out);
                    ple_convs.push(saved_conv);
                }
                for (after_j, conv) in lane.after.iter_mut().zip(ple_convs) {
                    after_j.caches[i].ple_conv = conv;
                }
                parts.push(if lane_parts.len() == 1 {
                    lane_parts.remove(0)
                } else {
                    MxArray::concatenate_many(lane_parts.iter().collect(), Some(1))?
                });
                offset += r_l;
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
            None,
        )?;
        let branch = if self.config.linear(i) {
            let p = format!("layers.{i}.linear_attn");
            let g = format!("blk.{i}");
            let projections = self.gdn_projections(&mixed, &p, &g)?;
            let dtype = mixed.dtype()?;
            let mut outputs = Vec::with_capacity(lanes.len());
            let mut offset = 0usize;
            for lane in lanes.iter_mut() {
                let r_l = lane.tokens.len();
                let mut lane_outputs = Vec::with_capacity(r_l);
                let mut gdn_states = Vec::with_capacity(r_l);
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
                    gdn_states.push((conv, rec));
                }
                for (after_j, (conv, rec)) in lane.after.iter_mut().zip(gdn_states) {
                    after_j.caches[i].conv = conv;
                    after_j.caches[i].recurrent = rec;
                }
                outputs.push(if lane_outputs.len() == 1 {
                    lane_outputs.remove(0)
                } else {
                    MxArray::concatenate_many(lane_outputs.iter().collect(), Some(1))?
                });
                offset += r_l;
            }
            let out = MxArray::concatenate_many(outputs.iter().collect(), Some(1))?;
            self.linear_rows(
                &out,
                &format!("{p}.out_proj.weight"),
                &format!("{g}.ssm_out.weight"),
            )?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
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
                let lane_tokens = lane.tokens.clone();
                let (out, saved) = self.as_seq_state(lane.seq, &mut lane.state, true, |d| {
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
                    );
                    d.caches[i] = cache;
                    out.map(|o| (o, saved))
                })?;
                for (after_j, saved_j) in lane.after.iter_mut().zip(saved) {
                    after_j.caches[i].keys = saved_j.keys;
                    after_j.caches[i].values = saved_j.values;
                    after_j.caches[i].flat_kv_rows = saved_j.flat_kv_rows;
                    after_j.caches[i].index_tail = saved_j.index_tail;
                    after_j.caches[i].index_keys = saved_j.index_keys;
                    after_j.caches[i].flat_index_blocks = saved_j.flat_index_blocks;
                    after_j.caches[i].index_blocks = saved_j.index_blocks;
                }
                outputs.push(out);
                offset += r_l;
            }
            let out = MxArray::concatenate_many(outputs.iter().collect(), Some(1))?;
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
        Self::inject(&x, &branch, &gate)
    }

    /// The lane's frontier check, its page cursor's record, its row
    /// requests and its embedding, as the stream entering layer 0.
    fn lane_start(&mut self, token: u32) -> Result<MxArray> {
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
        self.prefetch_window_rows(&[token], &[], true)?;
        MxArray::tile(
            &self.embed_token(token)?,
            &[1, 1, self.config.hc_count as i32],
        )
    }

    /// Layer `i` over the lanes' `[1, rows, 4H]` streams.
    fn lanes_layer(&mut self, x: &MxArray, lanes: &mut [Lane], i: usize) -> Result<MxArray> {
        let row = |a: &MxArray, j: usize| a.slice_axis(1, j as i64, j as i64 + 1);
        let x = if self.config.ple_layer_ids.contains(&(i + 1)) {
            let dtype = x.dtype()?;
            let mut embeddings = Vec::with_capacity(lanes.len());
            for lane in lanes.iter_mut() {
                let token = lane.token;
                embeddings
                    .push(self.as_lane(lane, false, |d| d.ple_embeddings(&[token], i, dtype))?);
            }
            let embeddings = MxArray::concatenate_many(embeddings.iter().collect(), Some(1))?;
            let (key, value) = self.ple_projections(&embeddings, i)?;
            let mut parts = Vec::with_capacity(lanes.len());
            for (j, lane) in lanes.iter_mut().enumerate() {
                let input = row(x, j)?;
                let (key, value) = (row(&key, j)?, row(&value, j)?);
                let ple = self.as_lane(lane, false, |d| {
                    let mut cache = std::mem::take(&mut d.caches[i]);
                    let ple = d.ple_mix(&input, &key, &value, i, &mut cache);
                    d.caches[i] = cache;
                    ple
                })?;
                parts.push(input.add(&ple)?);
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
            None,
        )?;
        let branch = if self.config.linear(i) {
            let p = format!("layers.{i}.linear_attn");
            let g = format!("blk.{i}");
            let projections = self.gdn_projections(&mixed, &p, &g)?;
            let dtype = mixed.dtype()?;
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
            let out = MxArray::concatenate_many(outputs.iter().collect(), Some(1))?;
            self.linear_rows(
                &out,
                &format!("{p}.out_proj.weight"),
                &format!("{g}.ssm_out.weight"),
            )?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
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
            let out = MxArray::concatenate_many(outputs.iter().collect(), Some(1))?;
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
        Self::inject(&x, &branch, &gate)
    }
}
