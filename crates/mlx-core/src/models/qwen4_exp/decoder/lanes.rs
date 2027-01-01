//! One decode or speculative-verify pass over 2-8 sequences on the row-exact
//! kernels: projections, mixers, router, experts and head read their weights
//! once for all rows (up to 32 total rows), and row `j` carries the bits of
//! its sequence's one-row step / one-lane `verify_chunk`. The per-row part
//! (PLE mix, GDN state, attention with its page write) runs with that lane's
//! own state and page table. On Metal direct mode, KV pool writes and states
//! flush asynchronously so Verify/Decode + KV writes + Acceptance join in one
//! blocking sync in the scheduler.
use super::*;
use crate::transformer::paged_kv_cache_adapter::SeqId;

/// The most sequences one lane step takes (`MAX_LANES = 8`).
pub const LANE_ROWS: usize = super::super::MAX_LANES;

/// Maximum total rows stacked into one multi-lane `verify_lanes` pass on CUDA
/// (also the compile-time array capacity bound for `WaveCostModel`).
pub const VERIFY_LANE_MAX_TOTAL_ROWS: usize = 32;

/// Maximum total rows stacked into one multi-lane `verify_lanes` pass on Metal,
/// matching Metal `dense_nax` / `hc_down_act` / `lm_head_*_argmax` (`M <= 32`) caps.
pub const VERIFY_LANE_MAX_TOTAL_ROWS_METAL: usize = 32;

/// Runtime maximum total rows for `verify_lanes`: `32` on CUDA fast mode
/// and Metal (e.g. `4` lanes × up to `8` rows/lane, or `8` lanes × `4` rows/lane).
#[inline]
pub fn verify_lane_max_total_rows() -> usize {
    verify_lane_max_total_rows_for(super::super::cuda_qwen4_fast_enabled())
}

/// Pure helper backing [`verify_lane_max_total_rows`] for deterministic tests
/// and backend-specific `WaveCostModel` instances.
#[inline]
pub const fn verify_lane_max_total_rows_for(cuda_fast: bool) -> usize {
    if cuda_fast {
        VERIFY_LANE_MAX_TOTAL_ROWS
    } else {
        VERIFY_LANE_MAX_TOTAL_ROWS_METAL
    }
}

/// Push `arr` into `out` only if its underlying MLX handle has not been queued
/// yet (`seen`) AND it still has pending lazy work (`!mlx_array_is_available`).
#[inline]
fn push_unique_unevaluated<'a>(
    arr: &'a MxArray,
    out: &mut Vec<&'a MxArray>,
    seen: &mut std::collections::HashSet<usize>,
) {
    let ptr = arr.as_raw_ptr() as usize;
    if seen.insert(ptr) && !unsafe { mlx_sys::mlx_array_is_available(arr.as_raw_ptr()) } {
        out.push(arr);
    }
}

/// Push any unevaluated pre-wave cache arrays from `cache` into `out`, skipping
/// already-materialized handles and pushing any `conv_origin` shared batch
/// buffer once instead of evaluating per-lane lazy `conv` slice+reshape views.
fn push_pending_cache_arrays<'a>(
    cache: &'a LayerCache,
    out: &mut Vec<&'a MxArray>,
    seen: &mut std::collections::HashSet<usize>,
) {
    if let Some(conv) = &cache.conv {
        if let Some((weak_h, shared_buf, _)) = &cache.conv_origin
            && weak_h
                .upgrade()
                .is_some_and(|h| std::sync::Arc::ptr_eq(&h, &conv.handle))
        {
            push_unique_unevaluated(shared_buf, out, seen);
        } else {
            push_unique_unevaluated(conv, out, seen);
        }
    }
    for arr in cache
        .recurrent
        .iter()
        .chain(cache.ple_conv.iter())
        .chain(cache.keys.iter())
        .chain(cache.values.iter())
        .chain(cache.index_keys.iter())
        .chain(cache.index_tail.iter())
    {
        push_unique_unevaluated(arr, out, seen);
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_FAIL_LANE_START_AFTER_RECORD: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct LaneStartFailGuard(usize);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for LaneStartFailGuard {
    fn drop(&mut self) {
        TEST_FAIL_LANE_START_AFTER_RECORD.with(|cell| cell.set(self.0));
    }
}

/// Test-only guard: fails the `on_call`-th `lane_verify_start` / `lane_start`
/// call (1-based) immediately AFTER `adapter.record_tokens(...)` succeeds,
/// exercising post-record embedding/prefetch rollback cleanup.
#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_lane_start_after_record(on_call: usize) -> LaneStartFailGuard {
    let prev = TEST_FAIL_LANE_START_AFTER_RECORD.with(|cell| {
        let prev = cell.get();
        cell.set(on_call);
        prev
    });
    LaneStartFailGuard(prev)
}

#[cfg(any(test, feature = "test-hooks"))]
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
pub struct Lane {
    pub seq: SeqId,
    pub token: u32,
    pub state: DecoderState,
}

/// One sequence's slice of a batched multi-lane (or solo `L=1`) speculative
/// verify wave. Carries a zero-clone [`VerifyLaneTicket`] instead of per-row
/// cloned `DecoderState` snapshots.
pub struct VerifyLane {
    pub seq: SeqId,
    pub tokens: Vec<u32>,
    pub state: DecoderState,
    /// Lightweight per-layer rollback/commit ticket populated by `verify_lanes`.
    pub ticket: Option<VerifyLaneTicket>,
}

/// One sequence's slice of a batched multi-lane CUDA VerifyTree wave
/// (`L in 1..=LANE_ROWS`, `1 <= tree.len() <= 16`, `sum(tree.len()) <= 32`).
/// Populates a standard [`TreeVerifyTicket`] per lane so commit, compaction,
/// PLE/GDN conv rebuild, Design-B checkpointing, and abort reuse the exact
/// solo tree commit machinery.
pub struct VerifyTreeLane<'a> {
    pub seq: SeqId,
    pub tree: &'a crate::models::qwen3_5::verify_tree::VerifyTree,
    /// Optional pre-built solo `TreeDeviceViews` (only consulted on the rare
    /// per-lane GDN fallback; `None` skips uploading 4 unused tensors/lane).
    pub views: Option<&'a crate::models::qwen3_5::verify_tree::TreeDeviceViews>,
    pub state: DecoderState,
    pub ticket: Option<TreeVerifyTicket>,
    pub taps: Option<TappedRows>,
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
        let prev_ssd_seq = self.active_ssd_seq;
        if pages {
            if let Some(adapter) = self.paged.as_mut() {
                adapter.activate_request(seq).map_err(Error::from_reason)?;
            } else if let Some(ssd_kv) = self.ssd_kv.as_ref() {
                if !ssd_kv.has_seq(seq) {
                    return Err(Error::from_reason(format!(
                        "Qwen4 lane step seq {seq} is not registered in SSD KV pool"
                    )));
                }
                self.active_ssd_seq = Some(seq);
            } else {
                return Err(Error::from_reason("Qwen4 lane step has no paged cache"));
            }
        }
        self.swap_lane(state);
        let out = run(self);
        self.swap_lane(state);
        if pages {
            self.active_ssd_seq = prev_ssd_seq;
        }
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
    pub fn lanes_step_with_taps(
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
            #[cfg(any(test, feature = "test-hooks"))]
            {
                self.lane_steps += 1;
            }
        } else {
            self.abort_ssd_kv_prefetch();
            crate::array::synchronize();
            if let Some(adapter) = &mut self.paged {
                adapter.discard_pending_pool_writes();
                for (seq, count) in recorded {
                    if adapter.activate_request(seq).is_ok() {
                        let _ = adapter.rollback_last_tokens(count as u32);
                    }
                }
            } else if self.ssd_kv.is_some() {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                    for &(seq, count) in &recorded {
                        if let Some(cur) = ssd_kv.seq_len(seq) {
                            let _ = ssd_kv.rollback_seq_to_len(seq, cur.saturating_sub(count));
                        }
                    }
                }
                for (seq, _) in recorded {
                    self.clear_ssd_kv_prefetch_for_seq(seq);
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
        let ssd_seq_ids: Vec<u32> = lanes.iter().map(|l| l.seq).collect();
        if self.ssd_kv.is_some() {
            let prefetch_lanes: Vec<(u32, usize, usize)> = lanes
                .iter()
                .zip(base_positions.iter())
                .map(|(l, &base)| (l.seq, base, 1))
                .collect();
            self.begin_ssd_kv_prefetch_pass_lanes(&prefetch_lanes)?;
        }
        let wave_qsa_layout = if self.can_use_paged_qsa_batch(x.dtype()?) {
            if let Some(adapter) = &self.paged {
                Some(WaveQsaLayout::from_step_lanes(
                    adapter,
                    lanes,
                    Some(&mut self.gather_block_cache.borrow_mut()),
                )?)
            } else if let Some(ssd_kv) = &self.ssd_kv {
                Some(WaveQsaLayout::from_ssd_kv_step_lanes(ssd_kv, lanes)?)
            } else {
                None
            }
        } else {
            None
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
            self.finish_ssd_kv_prefetch_for_layer(i)?;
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
            self.clear_ssd_kv_layer_ready();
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
            let ple_ready = match pending_ple.as_ref() {
                Some(batch) if batch.has_layer(i + 1) => !batch.has_unfinished_for_layer(i + 1),
                _ => self.weights.pinned_ple_bytes() > 0,
            };
            let should_submit = Self::verify_lanes_should_submit_for_ple(
                layers,
                i,
                direct_metal,
                direct_cuda,
                ple_ready,
            ) || self.ssd_kv_prefetch_pre_wait_submit_due(i);
            if should_submit {
                if let Some(ref normed) = carried_normed {
                    let extra = Self::carried_hc_prologue_arrays(normed);
                    if extra.is_empty() {
                        self.submit(&[&next, normed], "qwen4::decoder::lanes_layer")?;
                    } else {
                        let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(2 + extra.len());
                        submit_refs.push(&next);
                        submit_refs.push(normed);
                        submit_refs.extend(extra.iter());
                        self.submit(&submit_refs, "qwen4::decoder::lanes_layer")?;
                    }
                } else {
                    self.submit(&[&next], "qwen4::decoder::lanes_layer")?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }
        self.finish_ssd_kv_prefetch_pass_lanes(&ssd_seq_ids, true)?;
        let (mixed, _) = self.hyper_rows_output(&x, next_normed.as_ref())?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.lm_head_linear_rows(&mixed)?
                    .reshape(&[rows as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.lm_head_linear_rows(&mixed)?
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
            // writes + recurrent/conv states + taps + index planes + SSD prefetch
            // arrays (plus `&logits` for pure-greedy argmax which has no post-head
            // sampling ops). Mark pool writes clean ONLY after submission returns `Ok(())`.
            let pool_writes = if let Some(adapter) = self.paged.as_ref() {
                adapter.pending_pool_write_arrays_for_eval()
            } else if let Some(ssd_kv) = self.ssd_kv.as_ref() {
                ssd_kv.pending_gpu_write_arrays()
            } else {
                return Err(Error::from_reason("Qwen4 lane step has no paged cache"));
            };
            let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
            let mut state_and_planes: Vec<&MxArray> = std::iter::once(&x)
                .chain(pool_writes.iter())
                .chain(ssd_prefetch.iter())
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
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.mark_pending_gpu_writes_submitted();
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
            let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
            let completed: Vec<_> = std::iter::once(&logits)
                .chain(std::iter::once(&x))
                .chain(ssd_prefetch.iter())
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
            if let Some(adapter) = self.paged.as_mut() {
                adapter
                    .eval_pending_pool_writes()
                    .map_err(Error::from_reason)?;
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.eval_pending_gpu_writes()?;
            } else {
                return Err(Error::from_reason("Qwen4 lane step has no paged cache"));
            }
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

    /// Pure helper deciding whether `verify_lanes_pass` should emit a mid-pass
    /// async flush after layer `i`.
    ///
    /// - Direct CUDA: preserves `L0`, `L4` (when `layers > 8`), and mid-pass.
    /// - Direct Metal: matches `verify_tree_direct_metal_should_submit`:
    ///   when PLE is disk-backed (`!ple_pinned`), flushes at `L0`; mid-pass
    ///   flushes sit on full-attention QSA boundaries (`3 | 15 | 27 | 39` for
    ///   `layers >= 44`, `3 | 15 | 27` for `layers >= 32`, `3` and `layers / 2`
    ///   for `9..32`, none for `<= 8`).
    /// - Non-direct: flushes every layer.
    #[inline]
    pub const fn verify_lanes_should_submit_for_ple(
        layers: usize,
        i: usize,
        direct_metal: bool,
        direct_cuda: bool,
        ple_pinned: bool,
    ) -> bool {
        if direct_cuda {
            let mid_layer = if layers >= 8 { layers / 2 } else { 24 };
            i == 0 || (layers > 8 && i == 4) || i + 1 == mid_layer
        } else if direct_metal {
            if !ple_pinned && i == 0 {
                return true;
            }
            if layers >= 44 {
                matches!(i, 3 | 15 | 27 | 39)
            } else if layers >= 32 {
                matches!(i, 3 | 15 | 27)
            } else if layers > 8 {
                i == 3 || i == layers / 2
            } else {
                false
            }
        } else {
            true
        }
    }

    /// Whether `verify_lanes_pass` should emit a mid-pass flush after layer `i`.
    #[inline]
    pub fn verify_lanes_should_submit(
        &self,
        i: usize,
        direct_metal: bool,
        direct_cuda: bool,
    ) -> bool {
        Self::verify_lanes_should_submit_for_ple(
            self.config.num_hidden_layers,
            i,
            direct_metal,
            direct_cuda,
            self.weights.pinned_ple_bytes() > 0,
        )
    }

    /// Batched speculative verification across `1..=LANE_ROWS` lanes (`1..=32`
    /// total rows): reads weights once, runs batched PLE pre-conv (1 call),
    /// batched deferred-fold GDN (36 dispatches/wave, zero speculative state
    /// DRAM writes), and batched paged QSA (12 dispatches/wave, zero
    /// `gather_window` intermediate copies), returning a zero-clone
    /// [`VerifyLaneTicket`] per lane.
    pub(in super::super) fn clear_active_gdn_caches(&mut self) {
        for cache in &mut self.caches {
            cache.recurrent = None;
            cache.conv = None;
            cache.conv_origin = None;
        }
        self.metal_pending_gdn.fill(None);
        self.cuda_pending_gdn.fill(None);
    }

    pub fn verify_lanes(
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

    /// Batched multi-lane paged BF16 CUDA deferred-GDN tree verification pass
    /// (`L in 1..=LANE_ROWS`, each lane `1 <= tree.len() <= 16`,
    /// `total_rows = sum(tree.len()) <= 32`):
    /// - ONE concatenated 48L mHC + NVFP4 MoE + LM head pass over `[T_tot]` rows
    /// - Layer-1 PLE via tree-aware batched embeddings + `ple_mix_tree_cuda` per lane
    /// - 36× GDN via existing solo `cuda_verify_gdn_tree` per lane (folding each
    ///   lane's own `cuda_pending_gdn` in-register; settling any incompatible
    ///   `metal_pending_gdn` from a prior linear wave cleanly before starting)
    /// - 12× QSA via ONE batched `paged_qk_norm_rope_kv_write_cuda` + ONE batched
    ///   `paged_qsa_attention_batch_lanes_tree_cuda` across all `T_tot` rows
    /// - Returns lazy `[T_tot]` Int32 argmax (when `greedy_argmax && supports_lm_head_greedy`)
    ///   or lazy `[T_tot, vocab]` BF16 logits, submitted in one CUDA async batch.
    pub fn verify_lanes_tree_deferred(
        &mut self,
        lanes: &mut [VerifyTreeLane<'_>],
        capture_taps: bool,
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.verify_lanes_tree_deferred_with_export(lanes, capture_taps, greedy_argmax, false)
    }

    pub fn verify_lanes_tree_deferred_with_export(
        &mut self,
        lanes: &mut [VerifyTreeLane<'_>],
        capture_taps: bool,
        greedy_argmax: bool,
        export_blocks: bool,
    ) -> Result<MxArray> {
        let total_rows: usize = lanes.iter().map(|l| l.tree.len()).sum();
        let max_total_rows = verify_lane_max_total_rows();
        if lanes.is_empty()
            || lanes.len() > LANE_ROWS
            || !(1..=max_total_rows).contains(&total_rows)
            || lanes.iter().any(|l| {
                let t = l.tree.len();
                !(1..=crate::models::qwen3_5::verify_tree::MAX_TREE_NODES).contains(&t)
                    || l.views.is_some_and(|v| v.tree_len != t)
            })
        {
            return Err(Error::from_reason(format!(
                "Qwen4 multi-lane tree verify requires 1-{LANE_ROWS} lanes, 1-16 nodes/lane, and 1-{max_total_rows} total rows (got {} lanes, {total_rows} rows)",
                lanes.len()
            )));
        }
        if !super::super::cuda_qwen4_fast_enabled()
            || self.paged.is_none()
            || !matches!(
                self.config.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            )
        {
            return Err(Error::from_reason(
                "Qwen4 multi-lane deferred CUDA tree verification requires paged BF16/NVFP4 CUDA fast mode",
            ));
        }
        for lane in lanes.iter() {
            self.check_tree_commit_failed(lane.seq)?;
        }
        self.flush_pending_tree_commit("qwen4::decoder::verify_lanes_tree")?;
        // Settle any pending 1D linear (`metal_pending_gdn` / `SharedGdnBatchTape`)
        // deferred GDN state before entering tree GDN mode; keep each lane's
        // `cuda_pending_gdn` armed so `cuda_verify_gdn_tree` folds it in-register!
        self.settle_metal_pending_gdn()?;
        for lane in lanes.iter_mut() {
            if lane.state.metal_pending_gdn.iter().any(Option::is_some) {
                self.as_seq_state(
                    lane.seq,
                    &mut lane.state,
                    false,
                    Decoder::settle_metal_pending_gdn,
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
            self.verify_lanes_tree_pass(
                lanes,
                total_rows,
                capture_taps,
                greedy_argmax,
                export_blocks,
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
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.verify_lane_waves += 1;
                    self.verify_lane_tree_waves += 1;
                }
            }
        } else {
            crate::array::synchronize();
            for lane in lanes.iter_mut() {
                if let Some(mut ticket) = lane.ticket.take() {
                    for i in 0..lane.state.caches.len() {
                        if let Some(tape) = ticket.gdn_tapes.get_mut(i).and_then(Option::take) {
                            lane.state.caches[i].conv = tape.pre_conv;
                        }
                    }
                }
                lane.taps = None;
            }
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

    fn verify_lanes_tree_pass(
        &mut self,
        lanes: &mut [VerifyTreeLane<'_>],
        total_rows: usize,
        capture_taps: bool,
        greedy_argmax: bool,
        export_blocks_requested: bool,
        recorded: &mut Vec<(SeqId, usize)>,
    ) -> Result<MxArray> {
        let layers = self.config.num_hidden_layers;
        let is_solo = lanes.len() == 1;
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
            let t_l = lane.tree.len();
            if base + t_l > self.context_window
                || lane
                    .tree
                    .tokens
                    .iter()
                    .any(|&t| t as usize >= self.config.vocab_size)
            {
                return Err(Error::from_reason(
                    "Qwen4 multi-lane tree tokens exceed vocabulary/context",
                ));
            }
            if !lane.state.positions.is_empty() || lane.state.rope_delta != 0 {
                return Err(Error::from_reason(
                    "Qwen4 multi-lane tree verify does not support MRoPE lanes",
                ));
            }
            self.paged_chunk_start = base;
            let adapter = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 multi-lane tree has no paged cache"))?;
            adapter
                .activate_request(lane.seq)
                .map_err(Error::from_reason)?;
            if adapter.request_tokens() != lane.state.history.as_slice() {
                return Err(Error::from_reason(
                    "Qwen4 multi-lane tree frontier mismatch",
                ));
            }
            adapter
                .record_tokens(&lane.tree.tokens)
                .map_err(Error::from_reason)?;
            recorded.push((lane.seq, t_l));
            all_token_rows.extend(lane.tree.tokens.iter().map(|&t| t as usize));
            lane.ticket = Some(TreeVerifyTicket {
                base_history_len: base,
                tree_tokens: lane.tree.tokens.clone(),
                gdn_tapes: vec![None; layers],
                ple_tapes: vec![None; layers],
                attn_tapes: vec![None; layers],
                qsa_block_selection: None,
            });
            lane.taps = None;
        }

        let emb_key = self.key("embed_tokens.weight", "token_embd.weight");
        self.weights.advise_mmap_rows(&emb_key, &all_token_rows);
        if !self.weights.skips_row_prefetch(&emb_key) {
            self.weights
                .prefetch_table_rows(&emb_key, &all_token_rows)?;
        }
        let mut pending_ple = if !self.config.ple_layer_ids.is_empty() {
            let mut ple_specs = [(&[][..], &[][..], &[][..]); LANE_ROWS];
            let n = lanes.len();
            for (slot, lane) in ple_specs[..n].iter_mut().zip(lanes.iter()) {
                *slot = (
                    lane.state.history.as_slice(),
                    lane.tree.tokens.as_slice(),
                    lane.tree.parent.as_slice(),
                );
            }
            let pending = self.begin_async_ple_tree_lanes(&ple_specs[..n])?;
            if pending.is_none() {
                self.prefetch_tree_ple_rows_lanes(&ple_specs[..n])?;
            }
            pending
        } else {
            None
        };
        let emb = self
            .weights
            .lookup_rows(&emb_key, &all_token_rows)?
            .reshape(&[1, total_rows as i64, self.config.hidden_size as i64])?;
        let emb = if emb.dtype()? == DType::BFloat16 {
            emb
        } else {
            emb.astype(DType::BFloat16)?
        };
        let mut x = MxArray::tile(&emb, &[1, 1, self.config.hc_count as i32])?;

        // Pack ALL wave metadata (PLE conv taps, QSA dense+sparse tables, and
        // GDN wave routing tables) into ONE pinned buffer upload.
        let mut wave_pack = crate::array::PackedU32Builder::with_capacity(1024, 24);
        let ple_tap_slots: Vec<Option<crate::array::PackedU32Slot>> =
            if self.config.ple_layer_ids.is_empty() {
                vec![None; lanes.len()]
            } else {
                let mut flat = Vec::new();
                let mut slots = Vec::with_capacity(lanes.len());
                for lane in lanes.iter() {
                    let taps = lane.tree.ple_conv_taps();
                    let t = taps.len();
                    flat.clear();
                    flat.reserve(t * 4);
                    for row in &taps {
                        flat.extend_from_slice(row);
                    }
                    slots.push(Some(wave_pack.push_i32(&flat, &[t as i64, 4])?));
                }
                slots
            };
        let pending_qsa_plan =
            self.prepare_paged_multi_lane_tree_qsa_plan(lanes, &mut wave_pack)?;
        let first_linear = (0..layers).find(|&l| self.config.linear(l));
        let pending_gdn_layout = cuda_deferred::WaveTreeGdnLayout::prepare_from_verify_tree_lanes(
            lanes,
            first_linear,
            &mut wave_pack,
        )?;
        let packed_wave = wave_pack.finish()?;
        let ple_taps_per_lane: Vec<Option<MxArray>> = ple_tap_slots
            .into_iter()
            .map(|slot| slot.map(|s| packed_wave[s.index()].clone()))
            .collect();
        let paged_tree_plan = pending_qsa_plan.finish(&packed_wave);
        let wave_tree_gdn_layout = pending_gdn_layout.finish(&packed_wave);
        let direct_cuda =
            self.weights.direct_identity_ready(layers) && super::super::cuda_qwen4_fast_enabled();
        let last_qsa_layer = (0..layers).rev().find(|&l| !self.config.linear(l));
        let mut wave_block_selection: Option<crate::kernels::qwen4::PagedQsaBlockSelection> = None;
        let mut next_normed: Option<MxArray> = None;

        for i in 0..layers {
            self.check_cancelled()?;
            let want_mix = !tap_layers.is_empty()
                && tap_mode == hidden_taps::TapMode::NextAttnMix
                && i > 0
                && tap_layers.contains(&(i - 1));
            let export_blocks =
                export_blocks_requested && capture_taps && Some(i) == last_qsa_layer;
            let (next, carried_normed, tapped_mix, layer_block_sel) = self
                .verify_lanes_tree_layer(
                    &x,
                    lanes,
                    i,
                    &paged_tree_plan,
                    &wave_tree_gdn_layout,
                    &ple_taps_per_lane,
                    &mut pending_ple,
                    next_normed.as_ref(),
                    want_mix,
                    export_blocks,
                )?;
            if let Some(sel) = layer_block_sel {
                wave_block_selection = Some(sel);
            }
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
                                let len = lane.tree.len() as i64;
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
                                let len = lane.tree.len() as i64;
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
            let should_submit = if direct_cuda {
                i == 0 || i + 1 == mid_layer
            } else {
                true
            };
            if should_submit {
                if let Some(ref normed) = carried_normed {
                    self.submit(&[&next, normed], "qwen4::decoder::verify_lanes_tree_layer")?;
                } else {
                    self.submit(&[&next], "qwen4::decoder::verify_lanes_tree_layer")?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }
        let (mixed, _) = self.hyper_rows_output(&x, next_normed.as_ref())?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.lm_head_linear_rows(&mixed)?
                    .reshape(&[total_rows as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.lm_head_linear_rows(&mixed)?
                .reshape(&[total_rows as i64, -1])?
        };
        if !tap_layers.is_empty() {
            for (lane_idx, lane) in lanes.iter_mut().enumerate() {
                let hidden = tap_buffers[lane_idx]
                    .iter_mut()
                    .zip(&tap_layers)
                    .map(|(t, &layer)| {
                        t.take().ok_or_else(|| {
                            Error::from_reason(format!(
                                "Qwen4 verify_lanes_tree tap at layer {layer} was not taken"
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
        if routes.is_none() && direct_cuda {
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes_tree has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let mut completed: Vec<&MxArray> = Vec::new();
            completed.push(&x);
            completed.extend(pool_writes.iter());
            for lane in lanes.iter() {
                completed.extend(lane.state.caches.iter().flat_map(LayerCache::arrays));
                if let Some(ticket) = lane.ticket.as_ref() {
                    for tape in ticket.gdn_tapes.iter().flatten() {
                        completed.push(&tape.qkv);
                        completed.push(&tape.k);
                        completed.push(&tape.v);
                        completed.push(&tape.g);
                        completed.push(&tape.beta);
                    }
                    for tape in ticket.ple_tapes.iter().flatten() {
                        completed.push(&tape.conv_in);
                    }
                    for tape in ticket.attn_tapes.iter().flatten() {
                        completed.push(&tape.ik_rows);
                    }
                }
                if let Some(taps) = lane.taps.as_ref() {
                    completed.extend(taps.hidden.iter());
                }
            }
            if let Some(ref sel) = wave_block_selection {
                completed.push(&sel.block_ids);
                completed.push(&sel.num_selected);
                completed.push(&sel.row_is_dense);
            }
            completed.extend(planes.iter());
            completed.push(&logits);
            MxArray::async_eval_arrays_with_context(
                &completed,
                "qwen4::decoder::verify_lanes_tree",
            )?;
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
                    for tape in ticket.gdn_tapes.iter().flatten() {
                        completed.push(&tape.qkv);
                        completed.push(&tape.k);
                        completed.push(&tape.v);
                        completed.push(&tape.g);
                        completed.push(&tape.beta);
                    }
                    for tape in ticket.ple_tapes.iter().flatten() {
                        completed.push(&tape.conv_in);
                    }
                    for tape in ticket.attn_tapes.iter().flatten() {
                        completed.push(&tape.ik_rows);
                    }
                }
                if let Some(taps) = lane.taps.as_ref() {
                    completed.extend(taps.hidden.iter());
                }
            }
            if let Some(ref sel) = wave_block_selection {
                completed.push(&sel.block_ids);
                completed.push(&sel.num_selected);
                completed.push(&sel.row_is_dense);
            }
            if let Some(ref t) = tape {
                completed.push(t);
            }
            completed.extend(planes.iter());
            MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::verify_lanes_tree")?;
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes_tree has no paged cache"))?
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
                        "Qwen4 verify_lanes_tree routes lost their expert banks",
                    ));
                }
            }
        }
        Ok(logits)
    }

    /// Batched multi-lane CUDA tree GDN layer (`1 <= L <= 4`, 2 launches/layer):
    /// runs `gdn_tree_batch_lanes_cuda` ONCE across all lanes with zero per-lane
    /// projection slicing, zero output concat, zero tape slicing, and in-place
    /// `state_out` donation. Returns `Ok(None)` cleanly (restoring all taken
    /// states/pending updates) if ineligible or rejected by the kernel.
    fn cuda_verify_gdn_lanes_tree_batched(
        &mut self,
        projections: &GdnProjections,
        lanes: &mut [VerifyTreeLane<'_>],
        i: usize,
        layout: &cuda_deferred::WaveTreeGdnLayout,
    ) -> Result<Option<MxArray>> {
        let num_lanes = lanes.len();
        let c = self.config.clone();
        let (nh, kh, kd, vd) = (
            c.linear_num_value_heads as i64,
            c.linear_num_key_heads as i64,
            c.linear_key_head_dim as i64,
            c.linear_value_head_dim as i64,
        );
        if !super::super::cuda_qwen4_fast_enabled()
            || num_lanes == 0
            || num_lanes > 4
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
        let layers = c.num_hidden_layers;
        for lane in lanes.iter_mut() {
            if lane.state.cuda_pending_gdn.len() != layers {
                lane.state.cuda_pending_gdn.resize(layers, None);
            }
            if let Some(pend) = lane.state.cuda_pending_gdn[i].as_ref()
                && pend.keep > 16
            {
                return Ok(None);
            }
        }
        let conv_w = self.gdn_conv1d_weight(i)?;
        let conv_w = if conv_w.dtype()? != DType::Float32 {
            conv_w.astype(DType::Float32)?
        } else {
            conv_w
        };
        if conv_w.dtype()? != DType::Float32 {
            return Ok(None);
        }
        let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
        let norm_w = self.gdn_norm_weight(i)?;
        if !matches!(norm_w.dtype()?, DType::Float32 | DType::BFloat16) {
            return Ok(None);
        }

        // Check whether this layer's pending keeps/indices match the wave-level
        // precomputed arrays (true for all 36 GDN layers in steady state).
        let mut cur_prev_keep = [0i32; 4];
        let mut cur_prev_indices = [0i32; 4 * 16];
        let mut active_prev_mask = 0u32;
        let mut active_prev_conv_mask = 0u32;
        let mut need_dummy_state = false;
        let mut need_dummy_conv = false;
        let mut need_dummy_prev_qkv = false;
        let mut need_dummy_prev = false;
        for (l, lane) in lanes.iter().enumerate() {
            if lane.state.caches[i].recurrent.is_none() {
                need_dummy_state = true;
            }
            if lane.state.caches[i].conv.is_none() {
                need_dummy_conv = true;
            }
            if let Some(pend) = lane.state.cuda_pending_gdn[i].as_ref()
                && pend.keep > 0
            {
                cur_prev_keep[l] = pend.keep as i32;
                active_prev_mask |= 1u32 << l;
                if pend.prev_qkv.is_some() {
                    active_prev_conv_mask |= 1u32 << l;
                } else {
                    need_dummy_prev_qkv = true;
                }
                let base = pend.row_offset as i32;
                for j in 0..pend.keep {
                    let local = pend.accepted_nodes.get(j).copied().unwrap_or(j as i32);
                    cur_prev_indices[l * 16 + j] = base + local;
                }
            } else {
                need_dummy_prev = true;
                need_dummy_prev_qkv = true;
            }
        }
        let conv_width = (2 * kh + nh) * kd;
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

        let matches_wave = active_prev_mask == layout.expected_active_prev_mask
            && cur_prev_keep[..num_lanes] == layout.expected_prev_keep[..]
            && cur_prev_indices[..num_lanes * 16] == layout.expected_prev_indices[..];
        let (prev_keep_owned, prev_indices_owned) = if matches_wave {
            (None, None)
        } else {
            (
                Some(MxArray::from_int32(
                    &cur_prev_keep[..num_lanes],
                    &[num_lanes as i64],
                )?),
                Some(MxArray::from_int32(
                    &cur_prev_indices[..num_lanes * 16],
                    &[num_lanes as i64, 16],
                )?),
            )
        };
        let prev_keep_arr = prev_keep_owned.as_ref().unwrap_or(&layout.prev_keep_arr);
        let prev_indices_arr = prev_indices_owned
            .as_ref()
            .unwrap_or(&layout.prev_indices_arr);

        // Take each lane's `recurrent` and `cuda_pending_gdn[i]` out before the
        // primitive call so sole-owned lanes (`Arc::strong_count == 1` and
        // already available) can safely donate their recurrent buffer in-place
        // via `inplace_state_mask`; restore EVERYTHING on `Err` or `Ok(None)`.
        let mut taken_states: Vec<Option<MxArray>> = Vec::with_capacity(num_lanes);
        let mut taken_pendings: Vec<Option<cuda_deferred::CudaPendingGdn>> =
            Vec::with_capacity(num_lanes);
        for lane in lanes.iter_mut() {
            taken_states.push(lane.state.caches[i].recurrent.take());
            taken_pendings.push(lane.state.cuda_pending_gdn[i].take());
        }
        let mut inplace_state_mask = 0u32;
        for (l, state_opt) in taken_states.iter().enumerate() {
            if (active_prev_mask & (1u32 << l)) != 0
                && let Some(state) = state_opt.as_ref()
                && std::sync::Arc::strong_count(&state.handle) == 1
                && unsafe { mlx_sys::mlx_array_is_available(state.as_raw_ptr()) }
            {
                inplace_state_mask |= 1u32 << l;
            }
        }

        let call_res = (|| -> Result<Option<crate::kernels::qwen4::GdnTreeBatchLanesOutputs>> {
            let mut state_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);
            let mut conv_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);
            let mut prev_qkv_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);
            let mut pk_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);
            let mut pv_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);
            let mut pg_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);
            let mut pb_refs: Vec<&MxArray> = Vec::with_capacity(num_lanes);

            for l in 0..num_lanes {
                let s_ref = match taken_states[l].as_ref() {
                    Some(s) => s,
                    None => dummy_state.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 tree GDN batch missing dummy_state")
                    })?,
                };
                state_refs.push(s_ref);
                let c_ref = match lanes[l].state.caches[i].conv.as_ref() {
                    Some(c) => c,
                    None => dummy_conv.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 tree GDN batch missing dummy_conv")
                    })?,
                };
                conv_refs.push(c_ref);
                if let Some(pend) = taken_pendings[l].as_ref().filter(|p| p.keep > 0) {
                    let pqkv_ref = match pend.prev_qkv.as_ref() {
                        Some(pq) => pq,
                        None => dummy_prev_qkv.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 tree GDN batch missing dummy_prev_qkv")
                        })?,
                    };
                    prev_qkv_refs.push(pqkv_ref);
                    pk_refs.push(&pend.k);
                    pv_refs.push(&pend.v);
                    pg_refs.push(&pend.g);
                    pb_refs.push(&pend.beta);
                } else {
                    let pqkv_ref = dummy_prev_qkv.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 tree GDN batch missing dummy_prev_qkv")
                    })?;
                    prev_qkv_refs.push(pqkv_ref);
                    let (dk, dv, dg, db) = dummy_prev.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 tree GDN batch missing dummy_prev")
                    })?;
                    pk_refs.push(dk);
                    pv_refs.push(dv);
                    pg_refs.push(dg);
                    pb_refs.push(db);
                }
            }

            crate::kernels::qwen4::gdn_tree_batch_lanes_cuda(
                &projections.qkv,
                &projections.z,
                &projections.a,
                &projections.b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &layout.row_offsets_arr,
                &layout.conv_taps_arr,
                &layout.parent_arr,
                prev_keep_arr,
                prev_indices_arr,
                &state_refs,
                &conv_refs,
                &prev_qkv_refs,
                &pk_refs,
                &pv_refs,
                &pg_refs,
                &pb_refs,
                active_prev_mask,
                active_prev_conv_mask,
                inplace_state_mask,
                c.rms_norm_eps,
                self.gguf(),
                c.output_gate_type == "sigmoid",
            )
        })();

        let batch_out = match call_res {
            Ok(Some(out)) => out,
            Ok(None) => {
                for (l, lane) in lanes.iter_mut().enumerate() {
                    lane.state.caches[i].recurrent = taken_states[l].take();
                    lane.state.cuda_pending_gdn[i] = taken_pendings[l].take();
                }
                return Ok(None);
            }
            Err(err) => {
                for (l, lane) in lanes.iter_mut().enumerate() {
                    lane.state.caches[i].recurrent = taken_states[l].take();
                    lane.state.cuda_pending_gdn[i] = taken_pendings[l].take();
                }
                return Err(err);
            }
        };

        let crate::kernels::qwen4::GdnTreeBatchLanesOutputs {
            out,
            k_tape,
            v_tape,
            g_tape,
            beta_tape,
            conv_outs,
            state_outs,
        } = batch_out;
        for (l, ((lane, conv_out), state_out)) in
            lanes.iter_mut().zip(conv_outs).zip(state_outs).enumerate()
        {
            if (active_prev_conv_mask & (1u32 << l)) != 0 {
                lane.state.caches[i].conv = Some(conv_out);
            }
            // Capture `pre_conv` AFTER installing `settled_conv_out` so
            // `abort_tree_deferred`, `cell_from_tree_prefix`, and mid-pass
            // rollback all see the settled pre-wave conv (while lanes with
            // `active_prev_conv_mask` bit 0 keep original `cache.conv` untouched
            // to preserve `Arc::strong_count` on shared prefix cells and avoid
            // aliasing `dummy_conv`).
            let pre_conv = lane.state.caches[i].conv.clone();
            if (active_prev_mask & (1u32 << l)) == 0 {
                // `prev_keep[l] == 0`: kernel skipped writing `state_out`, so
                // keep the original `MxArray` (or `None`) untouched to preserve
                // `Arc::strong_count` on any shared prefix `Cell` and avoid
                // aliasing `dummy_state` across layers/lanes.
                lane.state.caches[i].recurrent = taken_states[l].take();
            } else {
                lane.state.caches[i].recurrent = Some(state_out);
            }
            if let Some(ticket) = lane.ticket.as_mut() {
                ticket.gdn_tapes[i] = Some(VerifyGdnLayerTape {
                    qkv: projections.qkv.clone(),
                    pre_conv,
                    k: k_tape.clone(),
                    v: v_tape.clone(),
                    g: g_tape.clone(),
                    beta: beta_tape.clone(),
                    row_offset: layout.row_offsets[l],
                    row_len: lane.tree.len(),
                });
            }
        }
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_lanes_tree_layer(
        &mut self,
        x: &MxArray,
        lanes: &mut [VerifyTreeLane<'_>],
        i: usize,
        paged_tree_plan: &attention_window::PagedMultiLaneTreeQsaPlan,
        wave_tree_gdn_layout: &cuda_deferred::WaveTreeGdnLayout,
        ple_taps_per_lane: &[Option<MxArray>],
        pending_ple: &mut Option<ple::PendingPleBatch>,
        attn_normed: Option<&MxArray>,
        want_mix: bool,
        export_blocks: bool,
    ) -> Result<(
        MxArray,
        Option<MxArray>,
        Option<MxArray>,
        Option<crate::kernels::qwen4::PagedQsaBlockSelection>,
    )> {
        let is_solo = lanes.len() == 1;
        let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
        let x = if has_ple {
            let dtype = x.dtype()?;
            let ple_started = std::time::Instant::now();
            let ple_emb = match self.finish_async_ple(pending_ple, i, dtype)? {
                Some(emb) => emb,
                None => {
                    let mut specs = [(&[][..], &[][..], &[][..]); LANE_ROWS];
                    let n = lanes.len();
                    for (slot, lane) in specs[..n].iter_mut().zip(lanes.iter()) {
                        *slot = (
                            lane.state.history.as_slice(),
                            lane.tree.tokens.as_slice(),
                            lane.tree.parent.as_slice(),
                        );
                    }
                    self.ple_embeddings_tree_lanes(&specs[..n], i, dtype)?
                }
            };
            self.weights.live.record_tree_ple(ple_started.elapsed());
            let (pk, pv) = self.ple_projections(&ple_emb, i)?;
            let mut parts = Vec::with_capacity(lanes.len());
            let mut offset = 0i64;
            for (lane_idx, lane) in lanes.iter_mut().enumerate() {
                let r_l = lane.tree.len() as i64;
                let lo = offset;
                let hi = offset + r_l;
                let (lane_x, lane_pk, lane_pv) = if is_solo {
                    (x.clone(), pk.clone(), pv.clone())
                } else {
                    (
                        x.slice_axis(1, lo, hi)?,
                        pk.slice_axis(1, lo, hi)?,
                        pv.slice_axis(1, lo, hi)?,
                    )
                };
                let pre_ple_conv = lane.state.caches[i].ple_conv.clone();
                let taps = ple_taps_per_lane[lane_idx].as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 multi-lane tree PLE missing ple_conv_taps_i32")
                })?;
                let (out_x, conv_in) = self.ple_mix_tree_cuda(
                    &lane_x,
                    &lane_pk,
                    &lane_pv,
                    i,
                    pre_ple_conv.as_ref(),
                    taps,
                )?;
                if let Some(ticket) = lane.ticket.as_mut() {
                    ticket.ple_tapes[i] = Some(VerifyPleLayerTape {
                        pre_conv: pre_ple_conv,
                        conv_in,
                    });
                }
                parts.push(out_x);
                offset = hi;
            }
            if parts.len() == 1 {
                parts.remove(0)
            } else {
                MxArray::concatenate_many(parts.iter().collect(), Some(1))?
            }
        } else {
            x.clone()
        };
        let (mixed, gate) =
            self.hyper_rows_attn(&x, i, if has_ple { None } else { attn_normed })?;
        let tapped_mix = want_mix.then(|| mixed.clone());
        let mut layer_block_sel = None;
        let branch = if self.config.linear(i) {
            let projections = self.gdn_projections_for_layer(&mixed, i)?;
            let out = if let Some(batched) = self.cuda_verify_gdn_lanes_tree_batched(
                &projections,
                lanes,
                i,
                wave_tree_gdn_layout,
            )? {
                batched
            } else {
                let mut outputs = Vec::with_capacity(lanes.len());
                let mut offset = 0usize;
                for lane in lanes.iter_mut() {
                    let r_l = lane.tree.len();
                    let lane_proj = if is_solo {
                        GdnProjections {
                            qkv: projections.qkv.clone(),
                            z: projections.z.clone(),
                            a: projections.a.clone(),
                            b: projections.b.clone(),
                        }
                    } else {
                        projections.slice_rows(offset, offset + r_l)?
                    };
                    let fallback_views;
                    let views = match lane.views {
                        Some(v) => v,
                        None => {
                            fallback_views = lane.tree.to_device_views()?;
                            &fallback_views
                        }
                    };
                    let (out_l, tape) =
                        self.as_seq_state(lane.seq, &mut lane.state, false, |d| {
                            let mut cache = std::mem::take(&mut d.caches[i]);
                            let res = d.cuda_verify_gdn_tree(&lane_proj, i, &mut cache, views);
                            d.caches[i] = cache;
                            res
                        })?;
                    if let Some(ticket) = lane.ticket.as_mut() {
                        ticket.gdn_tapes[i] = Some(tape);
                    }
                    outputs.push(out_l);
                    offset += r_l;
                }
                if outputs.len() == 1 {
                    outputs.remove(0)
                } else {
                    MxArray::concatenate_many(outputs.iter().collect(), Some(1))?
                }
            };
            self.gdn_out_proj_rows(&out, i)?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
            let (out, block_sel) = self.cuda_verify_attention_lanes_tree(
                &mixed,
                i,
                &projections,
                lanes,
                paged_tree_plan,
                export_blocks,
            )?;
            layer_block_sel = block_sel;
            self.qsa_out_proj_rows(&out, i)?
        };
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 multi-lane tree attention missing gate"))?;
        let (x, normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
        let (mixed, gate) = self.hyper_rows_mlp(&x, i, normed.as_ref())?;
        let branch = self.moe_rows(&mixed, i)?;
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 multi-lane tree MLP missing gate"))?;
        let (next, next_normed) = self.inject_for_next_layer_or_output(&x, &branch, &gate, i)?;
        Ok((next, next_normed, tapped_mix, layer_block_sel))
    }

    fn verify_lanes_inner(
        &mut self,
        lanes: &mut [VerifyLane],
        capture_taps: bool,
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        let total_rows: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        let max_total_rows = verify_lane_max_total_rows();
        if lanes.is_empty()
            || lanes.len() > LANE_ROWS
            || !(1..=max_total_rows).contains(&total_rows)
            || lanes
                .iter()
                .any(|l| l.tokens.is_empty() || l.tokens.len() > max_total_rows)
        {
            return Err(Error::from_reason(format!(
                "Qwen4 batched verify requires 1-{LANE_ROWS} lanes and 1-{max_total_rows} total rows (got {} lanes, {total_rows} rows)",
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
        let initial_pending_gdn_counts: Vec<usize> = lanes
            .iter()
            .map(|l| {
                l.state
                    .metal_pending_gdn
                    .iter()
                    .filter(|s| s.is_some())
                    .count()
            })
            .collect();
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
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.verify_lane_waves += 1;
                }
            }
        } else {
            // Any lane whose GDN state was mutated in-place by this failed wave
            // (clearing its replay tape before the wave completed) cannot be
            // safely retried because an intermediate CUDA graph commit may have
            // failed after detaching its replacement handles. Drop all replaced
            // GDN cache handles and quarantine only those mutated lanes BEFORE
            // synchronizing and rolling back paged KV writes, while leaving
            // untouched peer lanes (and any inherited lazy caches) intact.
            let reason = match &result {
                Err(err) => format!(
                    "verify_lanes failed after in-place GDN mutation: {}",
                    err.reason
                ),
                Ok(_) => unreachable!(),
            };
            for (lane, init_pending_cnt) in lanes.iter_mut().zip(initial_pending_gdn_counts) {
                let cur_pending_cnt = lane
                    .state
                    .metal_pending_gdn
                    .iter()
                    .filter(|s| s.is_some())
                    .count();
                if cur_pending_cnt < init_pending_cnt {
                    for cache in &mut lane.state.caches {
                        cache.recurrent = None;
                        cache.conv = None;
                        cache.conv_origin = None;
                    }
                    lane.state.metal_pending_gdn.fill(None);
                    lane.state.cuda_pending_gdn.fill(None);
                    self.mark_tree_commit_failed(lane.seq, reason.clone());
                }
            }
            self.abort_ssd_kv_prefetch();
            crate::array::synchronize();
            if let Some(adapter) = &mut self.paged {
                adapter.discard_pending_pool_writes();
                for (seq, count) in recorded {
                    if adapter.activate_request(seq).is_ok() {
                        let _ = adapter.rollback_last_tokens(count as u32);
                    }
                }
            } else if self.ssd_kv.is_some() {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                    for &(seq, count) in &recorded {
                        if let Some(cur) = ssd_kv.seq_len(seq) {
                            let _ = ssd_kv.rollback_seq_to_len(seq, cur.saturating_sub(count));
                        }
                    }
                }
                for (seq, _) in recorded {
                    self.clear_ssd_kv_prefetch_for_seq(seq);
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
            if let Some(adapter) = self.paged.as_mut() {
                adapter
                    .activate_request(lane.seq)
                    .map_err(Error::from_reason)?;
                if adapter.request_tokens() != lane.state.history.as_slice() {
                    return Err(Error::from_reason("Qwen4 verify lane frontier mismatch"));
                }
                adapter
                    .record_tokens(&lane.tokens)
                    .map_err(Error::from_reason)?;
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                if ssd_kv.seq_tokens(lane.seq) != Some(lane.state.history.as_slice()) {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV verify lane frontier mismatch",
                    ));
                }
                ssd_kv.record_seq_tokens(lane.seq, &lane.tokens)?;
            } else {
                return Err(Error::from_reason("Qwen4 verify lane has no paged cache"));
            }
            // Register rollback IMMEDIATELY after `record_tokens` succeeds so a
            // subsequent prefetch or embedding lookup failure rolls back this lane.
            recorded.push((lane.seq, lane.tokens.len()));
            #[cfg(any(test, feature = "test-hooks"))]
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
        let ssd_seq_ids: Vec<u32> = lanes.iter().map(|l| l.seq).collect();
        if self.ssd_kv.is_some() {
            let prefetch_lanes: Vec<(u32, usize, usize)> = lanes
                .iter()
                .zip(base_positions.iter())
                .map(|(l, &base)| (l.seq, base, l.tokens.len()))
                .collect();
            self.begin_ssd_kv_prefetch_pass_lanes(&prefetch_lanes)?;
        }
        let wave_qsa_layout = if self.can_use_paged_qsa_batch(x.dtype()?) {
            if let Some(adapter) = &self.paged {
                Some(WaveQsaLayout::from_verify_lanes(
                    adapter,
                    lanes,
                    Some(&mut self.gather_block_cache.borrow_mut()),
                )?)
            } else if let Some(ssd_kv) = &self.ssd_kv {
                Some(WaveQsaLayout::from_ssd_kv_verify_lanes(ssd_kv, lanes)?)
            } else {
                None
            }
        } else {
            None
        };
        let first_linear = (0..layers).find(|&l| self.config.linear(l));
        let wave_gdn_layout = WaveGdnLayout::from_verify_lanes(lanes, first_linear)?;
        let direct_metal = self.weights.direct_identity_ready(layers)
            && crate::engine::persistence::compiled_forward_backend_available();
        let direct_cuda =
            self.weights.direct_identity_ready(layers) && super::super::cuda_qwen4_fast_enabled();
        let mut next_normed: Option<MxArray> = None;
        for i in 0..layers {
            self.finish_ssd_kv_prefetch_for_layer(i)?;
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
            self.clear_ssd_kv_layer_ready();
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
            let ple_ready = match pending_ple.as_ref() {
                Some(batch) if batch.has_layer(i + 1) => !batch.has_unfinished_for_layer(i + 1),
                _ => self.weights.pinned_ple_bytes() > 0,
            };
            let should_submit = Self::verify_lanes_should_submit_for_ple(
                layers,
                i,
                direct_metal,
                direct_cuda,
                ple_ready,
            ) || self.ssd_kv_prefetch_pre_wait_submit_due(i);
            if should_submit {
                if let Some(ref normed) = carried_normed {
                    let extra = Self::carried_hc_prologue_arrays(normed);
                    if extra.is_empty() {
                        self.submit(&[&next, normed], layer_ctx)?;
                    } else {
                        let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(2 + extra.len());
                        submit_refs.push(&next);
                        submit_refs.push(normed);
                        submit_refs.extend(extra.iter());
                        self.submit(&submit_refs, layer_ctx)?;
                    }
                } else {
                    self.submit(&[&next], layer_ctx)?;
                }
            }
            x = next;
            next_normed = carried_normed;
        }
        self.finish_ssd_kv_prefetch_pass_lanes(&ssd_seq_ids, false)?;
        let (mixed, _) = self.hyper_rows_output(&x, next_normed.as_ref())?;
        let logits = if greedy_argmax {
            if let Some(ids) = self.lm_head_greedy(&mixed)? {
                ids
            } else {
                self.lm_head_linear_rows(&mixed)?
                    .reshape(&[total_rows as i64, -1])?
                    .argmax(-1, Some(false))?
            }
        } else {
            self.lm_head_linear_rows(&mixed)?
                .reshape(&[total_rows as i64, 1, -1])?
        };
        let include_hidden_rows = tap_layers.is_empty();
        let mut offset = 0i64;
        for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            let r_l = lane.tokens.len();
            let hidden_rows = if include_hidden_rows {
                if total_rows == 1 {
                    vec![x.clone()]
                } else {
                    let mut rows = Vec::with_capacity(r_l);
                    for j in 0..r_l {
                        rows.push(x.slice_axis(1, offset + j as i64, offset + j as i64 + 1)?);
                    }
                    rows
                }
            } else {
                Vec::new()
            };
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
                ticket.set_hidden_x(x.clone(), offset, r_l);
                ticket.hidden_rows = hidden_rows;
                ticket.taps = taps;
            }
            offset += r_l as i64;
        }
        let routes = self.device_routes.take_tentative();
        let planes = self.index_planes.take().unwrap_or_default();
        if routes.is_none() && direct_metal {
            // Direct-mode Metal: ONE merged barrier flushing dirty KV/index pool
            // writes + unevaluated pre-wave states + deduplicated tiny tapes +
            // taps + planes + SSD prefetch arrays + `&logits` (LAST, mirroring
            // CUDA `verify_lanes`) so `output_hc + lm_head` co-schedule in CB #1
            // with zero redundant second pool-write barrier. Mark pool writes
            // clean ONLY after submission succeeds.
            let pool_writes = if let Some(adapter) = self.paged.as_ref() {
                adapter.pending_pool_write_arrays_for_eval()
            } else if let Some(ssd_kv) = self.ssd_kv.as_ref() {
                ssd_kv.pending_gpu_write_arrays()
            } else {
                return Err(Error::from_reason("Qwen4 verify_lanes has no paged cache"));
            };
            let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
            let mut state_and_taps: Vec<&MxArray> = Vec::with_capacity(64 + lanes.len() * 96);
            let mut seen: std::collections::HashSet<usize> =
                std::collections::HashSet::with_capacity(128 + lanes.len() * 192);
            seen.insert(x.as_raw_ptr() as usize);
            state_and_taps.push(&x);
            for a in &pool_writes {
                if seen.insert(a.as_raw_ptr() as usize) {
                    state_and_taps.push(a);
                }
            }
            for a in &ssd_prefetch {
                if seen.insert(a.as_raw_ptr() as usize) {
                    state_and_taps.push(a);
                }
            }
            for lane in lanes.iter() {
                for cache in &lane.state.caches {
                    push_pending_cache_arrays(cache, &mut state_and_taps, &mut seen);
                }
                if let Some(ticket) = lane.ticket.as_ref() {
                    ticket.push_eval_arrays(&mut state_and_taps, &mut seen, include_hidden_rows);
                }
            }
            for p in &planes {
                push_unique_unevaluated(p, &mut state_and_taps, &mut seen);
            }
            if seen.insert(logits.as_raw_ptr() as usize) {
                state_and_taps.push(&logits);
            }
            MxArray::flush_graph_barrier_with_context(&state_and_taps, finish_ctx)?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.mark_pending_gpu_writes_submitted();
            }
        } else if routes.is_none() && direct_cuda {
            // Direct-mode CUDA: submit dirty KV/index pool writes + unevaluated
            // states + deduplicated tiny tapes + taps + planes + logits (LAST,
            // matching `verify_tree_deferred`) in one non-blocking async batch
            // so `output_hc + lm_head` execute continuously without splitting
            // into a separate GPU batch. Mark pool writes clean ONLY after
            // submission returns `Ok(())`.
            let pool_writes = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 verify_lanes has no paged cache"))?
                .pending_pool_write_arrays_for_eval();
            let mut state_and_taps: Vec<&MxArray> = Vec::with_capacity(64 + lanes.len() * 96);
            let mut seen: std::collections::HashSet<usize> =
                std::collections::HashSet::with_capacity(128 + lanes.len() * 192);
            seen.insert(x.as_raw_ptr() as usize);
            state_and_taps.push(&x);
            for a in &pool_writes {
                if seen.insert(a.as_raw_ptr() as usize) {
                    state_and_taps.push(a);
                }
            }
            for lane in lanes.iter() {
                for cache in &lane.state.caches {
                    push_pending_cache_arrays(cache, &mut state_and_taps, &mut seen);
                }
                if let Some(ticket) = lane.ticket.as_ref() {
                    ticket.push_eval_arrays(&mut state_and_taps, &mut seen, include_hidden_rows);
                }
            }
            for p in &planes {
                push_unique_unevaluated(p, &mut state_and_taps, &mut seen);
            }
            if seen.insert(logits.as_raw_ptr() as usize) {
                state_and_taps.push(&logits);
            }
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
            let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
            let mut completed: Vec<&MxArray> = Vec::with_capacity(64 + lanes.len() * 96);
            let mut seen: std::collections::HashSet<usize> =
                std::collections::HashSet::with_capacity(128 + lanes.len() * 192);
            seen.insert(logits.as_raw_ptr() as usize);
            completed.push(&logits);
            if seen.insert(x.as_raw_ptr() as usize) {
                completed.push(&x);
            }
            for a in &ssd_prefetch {
                if seen.insert(a.as_raw_ptr() as usize) {
                    completed.push(a);
                }
            }
            for lane in lanes.iter() {
                for cache in &lane.state.caches {
                    push_pending_cache_arrays(cache, &mut completed, &mut seen);
                }
                if let Some(ticket) = lane.ticket.as_ref() {
                    ticket.push_eval_arrays(&mut completed, &mut seen, include_hidden_rows);
                }
            }
            if let Some(ref t) = tape
                && seen.insert(t.as_raw_ptr() as usize)
            {
                completed.push(t);
            }
            for p in &planes {
                push_unique_unevaluated(p, &mut completed, &mut seen);
            }
            MxArray::eval_arrays_with_context(&completed, finish_ctx)?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter
                    .eval_pending_pool_writes()
                    .map_err(Error::from_reason)?;
            } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.eval_pending_gpu_writes()?;
            } else {
                return Err(Error::from_reason("Qwen4 verify_lanes has no paged cache"));
            }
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
    pub fn verify_lanes_layer(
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
    pub fn verify_lanes_ple_mix(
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
            && matches!(self.config.hidden_size, 2048 | 2560)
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
        let (mixed, gate) =
            self.hyper_rows_attn(&x, i, if has_ple { None } else { attn_normed })?;
        let tapped_mix = want_mix.then(|| mixed.clone());
        let branch = if self.config.linear(i) {
            let projections = self.gdn_projections_for_layer(&mixed, i)?;
            let dtype = mixed.dtype()?;
            let out =
                self.gdn_verify_lanes_layer(dtype, &projections, lanes, i, wave_gdn_layout)?;
            self.gdn_out_proj_rows(&out, i)?
        } else {
            let ratio = self.config.indexer_compress_ratio.max(1);
            let topk = self.config.indexer_budget / ratio;
            let cuda_paged_needs_indexer =
                !crate::engine::persistence::compiled_forward_backend_available()
                    && super::super::cuda_qwen4_fast_enabled()
                    && wave_qsa_layout.map_or_else(
                        || {
                            self.paged.as_ref().is_some_and(|a| {
                                let bs = a.block_size() as usize;
                                bs > 0
                                    && lanes.iter().any(|l| {
                                        (l.state.history.len() + l.tokens.len()).div_ceil(bs)
                                            * (bs / ratio)
                                            > topk
                                    })
                            })
                        },
                        |l| l.max_pages * (l.page_size / ratio) > topk,
                    );
            let any_sparse = cuda_paged_needs_indexer
                || lanes
                    .iter()
                    .any(|l| (l.state.history.len() + l.tokens.len()) / ratio > topk);
            let projections = self.attention_projections_with_indexer_q(&mixed, i, any_sparse)?;
            let out =
                self.qsa_verify_lanes_layer(&mixed, &projections, lanes, i, wave_qsa_layout)?;
            self.qsa_out_proj_rows(&out, i)?
        };
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 attention is missing its injection gate"))?;
        let (x, normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
        let (mixed, gate) = self.hyper_rows_mlp(&x, i, normed.as_ref())?;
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
                return self.inject_for_attn_prologue(x, branch, gate, next_layer, true);
            }
        } else if fuse_fast && next_layer == self.config.num_hidden_layers && !self.in_mtp() {
            return self.inject_for_output_prologue(x, branch, gate, true);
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
        let conv_w = self.gdn_conv1d_weight(i)?;
        if conv_w.dtype()? != DType::Float32 {
            return Ok(None);
        }
        let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
        let norm_raw = self.gdn_norm_weight(i)?;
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
        if let Some(adapter) = self.paged.as_mut() {
            if adapter.request_tokens() != self.history {
                return Err(Error::from_reason("Qwen4 lane frontier mismatch"));
            }
            adapter
                .record_tokens(&[token])
                .map_err(Error::from_reason)?;
        } else if let Some(ssd_kv) = self.ssd_kv.as_mut() {
            if ssd_kv.seq_tokens(seq) != Some(self.history.as_slice()) {
                return Err(Error::from_reason("Qwen4 SSD KV lane frontier mismatch"));
            }
            ssd_kv.record_seq_tokens(seq, &[token])?;
        } else {
            return Err(Error::from_reason("Qwen4 lane step has no paged cache"));
        }
        // Register rollback IMMEDIATELY after `record_tokens` succeeds so a
        // subsequent prefetch or embedding lookup failure rolls back this lane.
        recorded.push((seq, 1));
        #[cfg(any(test, feature = "test-hooks"))]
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
        let (mixed, gate) =
            self.hyper_rows_attn(&x, i, if has_ple { None } else { attn_normed })?;
        let tapped_mix = want_mix.then(|| mixed.clone());
        let branch = if self.config.linear(i) {
            let projections = self.gdn_projections_for_layer(&mixed, i)?;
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
            self.gdn_out_proj_rows(&out, i)?
        } else {
            let ratio = self.config.indexer_compress_ratio.max(1);
            let topk = self.config.indexer_budget / ratio;
            let cuda_paged_needs_indexer =
                !crate::engine::persistence::compiled_forward_backend_available()
                    && super::super::cuda_qwen4_fast_enabled()
                    && wave_qsa_layout.map_or_else(
                        || {
                            self.paged.as_ref().is_some_and(|a| {
                                let bs = a.block_size() as usize;
                                bs > 0
                                    && lanes.iter().any(|l| {
                                        (l.state.history.len() + 1).div_ceil(bs) * (bs / ratio)
                                            > topk
                                    })
                            })
                        },
                        |l| l.max_pages * (l.page_size / ratio) > topk,
                    );
            let any_sparse = cuda_paged_needs_indexer
                || lanes
                    .iter()
                    .any(|l| (l.state.history.len() + 1) / ratio > topk);
            let projections = self.attention_projections_with_indexer_q(&mixed, i, any_sparse)?;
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
            self.qsa_out_proj_rows(&out, i)?
        };
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 attention is missing its injection gate"))?;
        let (x, normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
        let (mixed, gate) = self.hyper_rows_mlp(&x, i, normed.as_ref())?;
        let branch = self.moe_rows(&mixed, i)?;
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 MLP is missing its injection gate"))?;
        let (next, next_normed) = self.inject_for_next_layer_or_output(&x, &branch, &gate, i)?;
        Ok((next, next_normed, tapped_mix))
    }
}
