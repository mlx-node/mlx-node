use mlx_sys as sys;
use napi::bindgen_prelude::*;
use rand::{Rng, RngExt};

use super::spanned_head::{SpannedVocabLayout, remap_spanned_candidate_ids};
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::LinearProj;
use crate::nn::Embedding;
use crate::sampling::{SparseDistribution, is_greedy_temperature};

pub(super) struct CandidateSelector {
    pub(super) predecessor_codebook: Embedding,
    pub(super) successor_codebook: Embedding,
    pub(super) hidden_projection: LinearProj,
    pub(super) top_k: usize,
    pub(super) rank: usize,
    pub(super) vocab_size: usize,
    pub(super) valid_vocab_size: Option<usize>,
    pub(super) post_softcap: Option<f32>,
}

/// Apply post-correction logit softcap `cap * tanh(clamp(score / cap, -20.0, 20.0))`
/// on FP32 edge scores, preserving `-inf` and non-finite sentinels (matching
/// Splash `sampling.metal:1670-1675`). Identity when `softcap <= 0.0`.
pub(super) fn apply_post_edge_softcap(scores: &MxArray, softcap: f32) -> Result<MxArray> {
    if !softcap.is_finite() || softcap <= 0.0 {
        return Ok(scores.clone());
    }
    let cap = f64::from(softcap);
    // Preserve `-INFINITY` and non-finite sentinels while applying Splash's
    // post-correction softcap `cap * tanh(clamp(sum / cap, -20.0, 20.0))`.
    let neg_inf = MxArray::from_float32(&[f32::NEG_INFINITY], &[1])?;
    let pos_inf = MxArray::from_float32(&[f32::INFINITY], &[1])?;
    let is_finite = scores
        .greater(&neg_inf)?
        .logical_and(&scores.less(&pos_inf)?)?;
    let zero = MxArray::from_float32(&[0.0], &[1])?;
    let safe = is_finite.where_(scores, &zero)?;
    let scaled = safe.mul_scalar(1.0 / cap)?.clip(Some(-20.0), Some(20.0))?;
    let capped = scaled.tanh()?.mul_scalar(cap)?;
    is_finite.where_(&capped, scores)
}

pub(super) fn normalized_selector_probs(scores: &[f32], temperature: f64) -> Result<Vec<f64>> {
    let scale = temperature.max(f64::MIN_POSITIVE);
    let max = scores
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .max_by(f32::total_cmp)
        .ok_or_else(|| Error::from_reason("DFlash2 selector scores are all non-finite"))?;
    let mut probs = scores
        .iter()
        .map(|&score| ((f64::from(score) - f64::from(max)) / scale).exp())
        .collect::<Vec<_>>();
    let total = probs.iter().sum::<f64>();
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::from_reason(
            "DFlash2 selector has no positive probability mass",
        ));
    }
    for prob in &mut probs {
        *prob /= total;
    }
    Ok(probs)
}

fn sample_selector_index<R: Rng + ?Sized>(probs: &[f64], rng: &mut R) -> usize {
    let draw = rng.random::<f64>();
    let mut cumulative = 0.0;
    let mut last = 0usize;
    for (index, &prob) in probs.iter().enumerate() {
        if prob <= 0.0 {
            continue;
        }
        cumulative += prob;
        last = index;
        if draw < cumulative {
            return index;
        }
    }
    last
}

/// The selector's drafted token path.
pub(crate) enum SelectorPath {
    /// Host-walked ids — sampled turns need the score rows on CPU anyway, so
    /// the conditional predecessor walk pays the same readback either way.
    Host(Vec<i32>),
    /// Device-resident greedy path `[L]` i32: the conditional predecessor
    /// walk ran inside the lazy graph (gather + argmax per position), so no
    /// per-cycle GPU→CPU readback gates the verify block on the proposal.
    Device(MxArray),
    /// Device-drawn sampled path `[L]` i32 with the rows it drew from.
    Sampled {
        ids: MxArray,
        rows: crate::engine::backend::DeviceSparseRows,
    },
}

/// The sampled predecessor walk on the device (Metal or CUDA): candidates
/// `[1,L,K]` i32, scores `[L,K,K]` f32, one uniform per position drawn from
/// `rng` on the host. `None` (CPU or contract miss) keeps the host walk.
pub(crate) fn device_sampled_path<R: Rng + ?Sized>(
    candidates: &MxArray,
    scores: &MxArray,
    vocab_size: usize,
    temperature: f64,
    rng: &mut R,
) -> Option<SelectorPath> {
    if matches!(
        crate::accelerator::active_backend(),
        crate::accelerator::ActiveBackend::Cpu
    ) {
        return None;
    }
    let length = candidates.shape_at(1).ok()?;
    let width = candidates.shape_at(2).ok()?;
    let draws: Vec<f32> = (0..length).map(|_| rng.random::<f32>()).collect();
    let uniforms = MxArray::from_float32(&draws, &[length]).ok()?;
    let temperature = MxArray::from_float32(&[temperature as f32], &[1]).ok()?;
    let (ids, probs) =
        crate::kernels::dflash2::sampled_path(candidates, scores, &uniforms, &temperature)?;
    let support = candidates.reshape(&[length, width]).ok()?;
    Some(SelectorPath::Sampled {
        ids,
        rows: crate::engine::backend::DeviceSparseRows {
            ids: support,
            probs,
            vocab_size,
        },
    })
}

impl CandidateSelector {
    /// Fused top-16 over the vocab via the Metal or CUDA primitive. Returns
    /// (ids [B,L,16] i32, values [B,L,16] logits_dtype) ascending by value —
    /// the same contract the argpartition slice produces. `None` falls back to
    /// the generic path for shape, dtype, or backend capability misses.
    fn fused_topk16(&self, logits: &MxArray) -> Option<(MxArray, MxArray)> {
        if self.top_k != 16 {
            return None;
        }
        let shape = logits.shape().ok()?;
        if shape.len() != 3 || shape[0] < 1 {
            return None;
        }
        let (ids, values) = crate::kernels::dflash2::topk16(logits)?;
        // The kernel emits f32 values (widened for the merge compare), while
        // the take_along_axis fallback returns logits.dtype(). bf16→f32 is
        // lossless, so casting back restores bit-parity: `scores`' add then
        // runs in the model dtype instead of promoting to f32 before the
        // final astype — a different rounding that flips near-tie picks.
        let logits_dtype = logits.dtype().ok()?;
        let values = if values.dtype().ok()? == logits_dtype {
            values
        } else {
            values.astype(logits_dtype).ok()?
        };
        let dims = [shape[0], shape[1], self.top_k as i64];
        Some((ids.reshape(&dims).ok()?, values.reshape(&dims).ok()?))
    }

    /// One-dispatch version of the device-resident greedy predecessor walk.
    /// The Metal/CUDA kernel scans each selected score row in reverse with strict
    /// `>`, exactly matching the lazy fallback's reversed MLX argmax: the last
    /// non-NaN maximum wins, NaNs do not win, and an all-NaN/-inf row selects
    /// the final slot. `None` keeps the existing lazy graph as the fallback.
    fn fused_greedy_path(&self, candidates: &MxArray, scores: &MxArray) -> Option<MxArray> {
        crate::kernels::dflash2::greedy_path(candidates, scores)
    }

    /// Same greedy predecessor decisions, with temperature-one confidence for
    /// the GPU verification-row policy. Confidence never changes selected ids.
    pub(super) fn fused_greedy_path_confidence(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
    ) -> Option<(MxArray, MxArray)> {
        crate::kernels::dflash2::greedy_path_confidence(candidates, scores)
    }

    /// Original lazy device walk, retained both as the contract fallback and
    /// as an independent parity oracle for the fused kernel.
    pub(super) fn lazy_greedy_path(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
        length: usize,
    ) -> Result<MxArray> {
        let mut predecessor = MxArray::from_int32(&[0], &[1])?;
        // Preserve the established device path's last-maximum rule by
        // reversing before argmax (which otherwise returns the first max).
        // This matches the host max_by walk for ordinary finite ties, but
        // host total_cmp distinguishes signed zero and ranks NaNs. MLX
        // argmax treats signed zeros as equal and, since upstream a124ac096,
        // returns the first NaN (here the last original NaN slot); the fused
        // kernel preserves these device-path semantics.
        let descending = MxArray::from_int32(
            &(0..self.top_k as i32).rev().collect::<Vec<_>>(),
            &[self.top_k as i64],
        )?;
        let last_index = MxArray::from_int32(&[self.top_k as i32 - 1], &[1])?;
        let mut tokens = Vec::with_capacity(length);
        for position in 0..length {
            let scores_i = scores.slice_axis(0, position as i64, position as i64 + 1)?;
            let row = scores_i.take(&predecessor, 1)?; // [1, 1, K]
            let selected = last_index
                .sub(
                    &row.take(&descending, -1)?
                        .argmax(-1, Some(false))?
                        .reshape(&[1])?,
                )?
                .astype(DType::Int32)?; // [1]
            let cand_i = candidates.slice_axis(1, position as i64, position as i64 + 1)?;
            tokens.push(cand_i.take(&selected, 2)?.reshape(&[1])?); // [1]
            predecessor = selected;
        }
        MxArray::concatenate_many(tokens.iter().collect(), Some(0))
    }

    #[cfg(test)]
    pub(super) fn select<R: Rng + ?Sized>(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchor: u32,
        temperature: f64,
        device_path: bool,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        self.select_spanned(
            hidden,
            logits,
            anchor,
            temperature,
            device_path,
            None,
            confidence,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_spanned<R: Rng + ?Sized>(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchor: u32,
        temperature: f64,
        device_path: bool,
        spanned_layout: Option<SpannedVocabLayout>,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        let anchor_ids = MxArray::from_int32(&[anchor as i32], &[1])?;
        self.select_with_anchor(
            hidden,
            logits,
            &anchor_ids,
            temperature,
            device_path,
            spanned_layout,
            confidence,
            rng,
        )
    }

    fn effective_valid_vocab_size(&self) -> usize {
        self.valid_vocab_size
            .unwrap_or(self.vocab_size)
            .min(self.vocab_size)
    }

    /// Compute top-K candidate vocabulary IDs (`[1, L, K]` Int32) and
    /// predecessor-conditioned transition scores (`[L, K, K]` Float32).
    pub(super) fn select_lattice_arrays(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchor_ids: &MxArray,
        spanned_layout: Option<SpannedVocabLayout>,
    ) -> Result<(MxArray, MxArray)> {
        let length = hidden.shape_at(1)? as usize;
        let logits_vocab = logits.shape_at(2)? as usize;
        let active_vocab = self.effective_valid_vocab_size();
        let logits_sliced;
        let active_logits = if spanned_layout.is_none() && logits_vocab > active_vocab {
            logits_sliced = logits.slice_axis(2, 0, active_vocab as i64)?;
            &logits_sliced
        } else {
            logits
        };
        let (candidates, unary) = match self.fused_topk16(active_logits) {
            Some((ids, values)) => (ids, values),
            None => {
                let vocab = active_logits.shape_at(2)?;
                let candidates = active_logits
                    .argpartition(-(self.top_k as i32), Some(-1))?
                    .slice_axis(2, vocab - self.top_k as i64, vocab)?;
                let unary = active_logits.take_along_axis(&candidates, -1)?;
                (candidates, unary)
            }
        };
        let projected = self.hidden_projection.forward(hidden)?.reshape(&[
            length as i64,
            1,
            self.rank as i64,
        ])?;
        let candidates = candidates.astype(DType::Int32)?;
        let candidates = if let Some(layout) = spanned_layout {
            remap_spanned_candidate_ids(&candidates, layout)?
        } else {
            candidates
        };
        let scores = self.edge_scores(&candidates, &unary, &projected, anchor_ids, length)?;
        Ok((candidates, scores))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_with_anchor<R: Rng + ?Sized>(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchor_ids: &MxArray,
        temperature: f64,
        device_path: bool,
        spanned_layout: Option<SpannedVocabLayout>,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        let length = hidden.shape_at(1)? as usize;
        let (candidates, scores) =
            self.select_lattice_arrays(hidden, logits, anchor_ids, spanned_layout)?;
        self.select_from_lattice(
            &candidates,
            &scores,
            length,
            temperature,
            device_path,
            confidence,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_from_lattice<R: Rng + ?Sized>(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
        length: usize,
        temperature: f64,
        device_path: bool,
        confidence: Option<&mut Option<MxArray>>,
        rng: &mut R,
    ) -> Result<(SelectorPath, Vec<SparseDistribution>)> {
        let greedy = is_greedy_temperature(temperature);
        if greedy && device_path {
            // One custom dispatch replaces the per-position gather + reverse
            // + argmax + gather chain. Contract misses retain that lazy graph,
            // and either result stays device-resident into target verify.
            if let Some(confidence) = confidence
                && let Some((path, probabilities)) =
                    self.fused_greedy_path_confidence(candidates, scores)
            {
                *confidence = Some(probabilities);
                return Ok((SelectorPath::Device(path), Vec::new()));
            }
            let path = match self.fused_greedy_path(candidates, scores) {
                Some(path) => path,
                None => self.lazy_greedy_path(candidates, scores, length)?,
            };
            return Ok((SelectorPath::Device(path), Vec::new()));
        }
        let effective_vocab = self.effective_valid_vocab_size();
        if !greedy
            && device_path
            && let Some(path) =
                device_sampled_path(candidates, scores, effective_vocab, temperature, rng)
        {
            return Ok((path, Vec::new()));
        }

        MxArray::eval_arrays(&[candidates, scores])?;
        let candidate_ids = candidates.to_int32()?;
        let edge_scores = scores.to_float32()?;

        let mut path = Vec::with_capacity(length);
        let mut rows = Vec::with_capacity(if greedy { 0 } else { length });
        let mut predecessor_index = 0usize;
        for position in 0..length {
            let start = (position * self.top_k + predecessor_index) * self.top_k;
            let row = &edge_scores[start..start + self.top_k];
            let selected = if greedy {
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(index, _)| index)
                    .unwrap_or(0)
            } else {
                let probs = normalized_selector_probs(row, temperature)?;
                let support_start = position * self.top_k;
                rows.push(SparseDistribution::from_parts(
                    candidate_ids[support_start..support_start + self.top_k].to_vec(),
                    probs.clone(),
                    effective_vocab,
                )?);
                sample_selector_index(&probs, rng)
            };
            let token = candidate_ids[position * self.top_k + selected];
            path.push(token);
            predecessor_index = selected;
        }
        Ok((SelectorPath::Host(path), rows))
    }

    /// Batched candidate selection across `N` lanes (`hidden: [N, L, H]`,
    /// `logits: [N, L, V]`): runs ONE batched `topk16` / `argpartition`, ONE
    /// batched `hidden_projection`, batched edge scoring (using fused
    /// `selector_edges` per lane when eligible, else ONE batched codebook
    /// lookup + matmul across all `N` lanes), lazy device selection for
    /// device-path lanes, and ONE single `MxArray::eval_arrays` across all
    /// host-walk lanes (1 sync instead of `N`), preserving exact lane-order
    /// RNG draws.
    pub(super) fn select_batched_spanned(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        lanes: &[super::DFlash2BatchProposalLane<'_>],
        spanned_layout: Option<SpannedVocabLayout>,
        rngs: &mut [&mut dyn Rng],
    ) -> Result<Vec<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>>> {
        let n = lanes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let length = hidden.shape_at(1)? as usize;
        let logits_vocab = logits.shape_at(2)? as usize;
        let active_vocab = self.effective_valid_vocab_size();
        let logits_sliced;
        let active_logits = if spanned_layout.is_none() && logits_vocab > active_vocab {
            logits_sliced = logits.slice_axis(2, 0, active_vocab as i64)?;
            &logits_sliced
        } else {
            logits
        };
        let (all_candidates, all_unary) = match self.fused_topk16(active_logits) {
            Some((ids, values)) => (ids, values),
            None => {
                let vocab = active_logits.shape_at(2)?;
                let candidates = active_logits
                    .argpartition(-(self.top_k as i32), Some(-1))?
                    .slice_axis(2, vocab - self.top_k as i64, vocab)?;
                let unary = active_logits.take_along_axis(&candidates, -1)?;
                (candidates, unary)
            }
        };
        let all_candidates = all_candidates.astype(DType::Int32)?;
        let all_candidates = if let Some(layout) = spanned_layout {
            remap_spanned_candidate_ids(&all_candidates, layout)?
        } else {
            all_candidates
        };
        let all_projected = self.hidden_projection.forward(hidden)?; // [N, L, rank]

        let per_lane_scores =
            self.edge_scores_batched(&all_candidates, &all_unary, &all_projected, lanes, length)?;
        let mut per_lane_cands = Vec::with_capacity(n);
        for i in 0..n {
            let bi = i as i64;
            per_lane_cands.push(all_candidates.slice_axis(0, bi, bi + 1)?);
        }

        let effective_vocab = self.effective_valid_vocab_size();
        let mut results: Vec<
            Option<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>>,
        > = (0..n).map(|_| None).collect();
        let mut host_indices = Vec::new();

        // Phase 1: build lazy device paths in exact lane order (zero syncs);
        // defer host-walk lanes so they evaluate together in ONE GPU sync.
        for (i, (lane, rng)) in lanes.iter().zip(rngs.iter_mut()).enumerate() {
            let greedy = is_greedy_temperature(lane.temperature);
            if greedy && lane.device_path {
                let lane_res = (|| {
                    let mut conf = None;
                    if lane.want_confidence
                        && let Some((path, probabilities)) = self
                            .fused_greedy_path_confidence(&per_lane_cands[i], &per_lane_scores[i])
                    {
                        conf = Some(probabilities);
                        return Ok((SelectorPath::Device(path), Vec::new(), conf));
                    }
                    let path = match self.fused_greedy_path(&per_lane_cands[i], &per_lane_scores[i])
                    {
                        Some(path) => path,
                        None => {
                            self.lazy_greedy_path(&per_lane_cands[i], &per_lane_scores[i], length)?
                        }
                    };
                    Ok((SelectorPath::Device(path), Vec::new(), conf))
                })();
                results[i] = Some(lane_res);
            } else if !greedy
                && lane.device_path
                && let Some(path) = device_sampled_path(
                    &per_lane_cands[i],
                    &per_lane_scores[i],
                    effective_vocab,
                    lane.temperature,
                    *rng,
                )
            {
                results[i] = Some(Ok((path, Vec::new(), None)));
            } else {
                host_indices.push(i);
            }
        }

        // Phase 2: evaluate ALL host-walk lanes in ONE single GPU sync, then
        // run per-lane host walk in exact lane order to preserve RNG parity.
        if !host_indices.is_empty() {
            let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(host_indices.len() * 2);
            for &i in &host_indices {
                eval_refs.push(&per_lane_cands[i]);
                eval_refs.push(&per_lane_scores[i]);
            }
            // `all_candidates`, `all_projected`, and `per_lane_scores` are shared across
            // both device-path and host-walk lanes. Propagate any shared eval failure so
            // `propose_with_batched` drops device outputs from the failed command buffer,
            // restores every lane's pre-propose handles, and retries per-lane cleanly.
            MxArray::eval_arrays(&eval_refs)?;
            for &i in &host_indices {
                let lane = &lanes[i];
                let greedy = is_greedy_temperature(lane.temperature);
                let lane_res = (|| {
                    let candidate_ids = per_lane_cands[i].to_int32()?;
                    let edge_scores = per_lane_scores[i].to_float32()?;
                    let mut path = Vec::with_capacity(length);
                    let mut rows = Vec::with_capacity(if greedy { 0 } else { length });
                    let mut predecessor_index = 0usize;
                    for position in 0..length {
                        let start = (position * self.top_k + predecessor_index) * self.top_k;
                        let row = &edge_scores[start..start + self.top_k];
                        let selected = if greedy {
                            row.iter()
                                .enumerate()
                                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                                .map(|(index, _)| index)
                                .unwrap_or(0)
                        } else {
                            let probs = normalized_selector_probs(row, lane.temperature)?;
                            let support_start = position * self.top_k;
                            rows.push(SparseDistribution::from_parts(
                                candidate_ids[support_start..support_start + self.top_k].to_vec(),
                                probs.clone(),
                                effective_vocab,
                            )?);
                            sample_selector_index(&probs, rngs[i])
                        };
                        let token = candidate_ids[position * self.top_k + selected];
                        path.push(token);
                        predecessor_index = selected;
                    }
                    Ok((SelectorPath::Host(path), rows, None))
                })();
                results[i] = Some(lane_res);
            }
        }

        Ok(results
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(Error::from_reason("DFlash2 batched selector lost lane"))
                })
            })
            .collect())
    }

    fn edge_scores_batched(
        &self,
        candidates: &MxArray,
        unary: &MxArray,
        projected: &MxArray,
        lanes: &[super::DFlash2BatchProposalLane<'_>],
        length: usize,
    ) -> Result<Vec<MxArray>> {
        let n = lanes.len();
        let n_i64 = n as i64;
        let len_i64 = length as i64;
        let k_i64 = self.top_k as i64;
        let rank_i64 = self.rank as i64;
        let softcap = self.post_softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda
            && (softcap > 0.0
                || std::env::var("MLX_DFLASH2_SELECTOR_EDGES_FP32").is_ok_and(|v| v == "1"))
            && unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 };
        if self.top_k == 16 && self.rank == 256 && (use_cuda || use_metal) {
            let predecessor = self.predecessor_codebook.get_weight();
            let successor = self.successor_codebook.get_weight();
            let unary_arg;
            let unary_ref = if use_cuda {
                unary
            } else {
                unary_arg = unary.astype(DType::Float32)?;
                &unary_arg
            };
            let mut fused = Vec::with_capacity(n);
            let mut all_ok = true;
            for (i, lane) in lanes.iter().enumerate() {
                let bi = i as i64;
                let cand_i = candidates.slice_axis(0, bi, bi + 1)?;
                let unary_i = unary_ref.slice_axis(0, bi, bi + 1)?;
                let proj_i = projected
                    .slice_axis(0, bi, bi + 1)?
                    .reshape(&[len_i64, 1, rank_i64])?;
                let anchor_i = MxArray::from_int32(&[lane.anchor as i32], &[1])?;
                if let Some(scores) = crate::kernels::dflash2::selector_edges(
                    &cand_i,
                    &unary_i,
                    &proj_i,
                    &predecessor,
                    &successor,
                    &anchor_i,
                    softcap,
                ) {
                    fused.push(scores);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return Ok(fused);
            }
        }

        // Batched MLX edge-score path: ONE successor lookup, ONE anchor lookup,
        // ONE predecessor lookup, and ONE batched `[N, L, K, R] @ [N, L, R, K]` matmul.
        let candidate_flat = candidates.reshape(&[n_i64 * len_i64 * k_i64])?;
        let successors = self
            .successor_codebook
            .forward(&candidate_flat)?
            .reshape(&[n_i64, len_i64, k_i64, rank_i64])?;
        let anchor_vals: Vec<i32> = lanes.iter().map(|lane| lane.anchor as i32).collect();
        let anchor_ids = MxArray::from_int32(&anchor_vals, &[n_i64])?;
        let anchor_embeddings = self
            .predecessor_codebook
            .forward(&anchor_ids)?
            .reshape(&[n_i64, 1, 1, rank_i64])?
            .broadcast_to(&[n_i64, 1, k_i64, rank_i64])?;
        let predecessors = if length > 1 {
            let prev_ids = candidates.slice_axis(1, 0, len_i64 - 1)?;
            let previous = self
                .predecessor_codebook
                .forward(&prev_ids.reshape(&[n_i64 * (len_i64 - 1) * k_i64])?)?
                .reshape(&[n_i64, len_i64 - 1, k_i64, rank_i64])?;
            MxArray::concatenate(&anchor_embeddings, &previous, 1)?
        } else {
            anchor_embeddings
        };
        let proj_4d = projected.reshape(&[n_i64, len_i64, 1, rank_i64])?;
        let edges = predecessors
            .mul(&proj_4d)?
            .matmul(&successors.transpose(Some(&[0, 1, 3, 2]))?)?;
        let all_scores = if softcap > 0.0 {
            let unary_f32 = unary
                .reshape(&[n_i64, len_i64, 1, k_i64])?
                .astype(DType::Float32)?;
            let scores_f32 = edges.astype(DType::Float32)?.add(&unary_f32)?;
            apply_post_edge_softcap(&scores_f32, softcap)?
        } else {
            edges
                .add(&unary.reshape(&[n_i64, len_i64, 1, k_i64])?)?
                .astype(DType::Float32)?
        };
        let mut per_lane = Vec::with_capacity(n);
        for i in 0..n {
            let bi = i as i64;
            per_lane.push(
                all_scores
                    .slice_axis(0, bi, bi + 1)?
                    .reshape(&[len_i64, k_i64, k_i64])?,
            );
        }
        Ok(per_lane)
    }

    pub(super) fn edge_scores(
        &self,
        candidates: &MxArray,
        unary: &MxArray,
        projected: &MxArray,
        anchor_ids: &MxArray,
        length: usize,
    ) -> Result<MxArray> {
        let softcap = self.post_softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda
            && (softcap > 0.0
                || std::env::var("MLX_DFLASH2_SELECTOR_EDGES_FP32").is_ok_and(|v| v == "1"))
            && unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 };
        if self.top_k == 16 && self.rank == 256 && (use_cuda || use_metal) {
            let predecessor = self.predecessor_codebook.get_weight();
            let successor = self.successor_codebook.get_weight();
            let unary_arg;
            let unary_ref = if use_cuda {
                unary
            } else {
                unary_arg = unary.astype(DType::Float32)?;
                &unary_arg
            };
            if let Some(scores) = crate::kernels::dflash2::selector_edges(
                candidates,
                unary_ref,
                projected,
                &predecessor,
                &successor,
                anchor_ids,
                softcap,
            ) {
                return Ok(scores);
            }
        }
        let candidate_flat = candidates.reshape(&[(length * self.top_k) as i64])?;
        let successors = self
            .successor_codebook
            .forward(&candidate_flat)?
            .reshape(&[length as i64, self.top_k as i64, self.rank as i64])?;
        let anchor_embedding = self
            .predecessor_codebook
            .forward(anchor_ids)?
            .reshape(&[1, 1, self.rank as i64])?
            .broadcast_to(&[1, self.top_k as i64, self.rank as i64])?;
        let predecessor_ids = if length > 1 {
            candidates.slice_axis(1, 0, length as i64 - 1)?
        } else {
            MxArray::from_int32(&[], &[0, self.top_k as i64])?
        };
        let predecessors = if length > 1 {
            let previous = self
                .predecessor_codebook
                .forward(&predecessor_ids.reshape(&[((length - 1) * self.top_k) as i64])?)?
                .reshape(&[length as i64 - 1, self.top_k as i64, self.rank as i64])?;
            MxArray::concatenate(&anchor_embedding, &previous, 0)?
        } else {
            anchor_embedding
        };
        let edges = predecessors
            .mul(projected)?
            .matmul(&successors.transpose(Some(&[0, 2, 1]))?)?;
        if softcap > 0.0 {
            let unary_f32 = unary
                .reshape(&[length as i64, 1, self.top_k as i64])?
                .astype(DType::Float32)?;
            let scores_f32 = edges.astype(DType::Float32)?.add(&unary_f32)?;
            apply_post_edge_softcap(&scores_f32, softcap)
        } else {
            let scores = edges.add(&unary.reshape(&[length as i64, 1, self.top_k as i64])?)?;
            scores.astype(DType::Float32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen3_5::config::Qwen3_5Config;
    use crate::models::qwen3_5::dflash2::{
        DFlash2BatchProposalLane, DFlash2ContextCache, DenseTargetView,
        tiny_dflash2_model_with_block,
    };
    use rand::SeedableRng;

    fn tiny_target_cfg() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 32,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    fn det_bf16(shape: &[i64], seed: u64, scale: f32) -> MxArray {
        let len = shape.iter().product::<i64>() as usize;
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            vals.push(u * scale);
        }
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn path_to_ids(path: SelectorPath) -> Vec<i32> {
        match path {
            SelectorPath::Host(ids) => ids,
            SelectorPath::Device(arr) => arr.to_int32().unwrap().to_vec(),
            SelectorPath::Sampled { ids, .. } => ids.to_int32().unwrap().to_vec(),
        }
    }

    /// Regression: in a mixed device-path + host-walk batch, a failed shared
    /// `MxArray::eval_arrays` must propagate `Err` from `select_batched_spanned`
    /// instead of leaking device-lane outputs from the failed command buffer, so
    /// `propose_with_batched` restores every lane's pre-propose handles and
    /// recovers cleanly via per-lane retry.
    #[test]
    fn mixed_device_and_host_batched_selector_eval_error_propagates_and_recovers_per_lane() {
        let target_cfg = tiny_target_cfg();
        let block_len = 4usize;
        let model = tiny_dflash2_model_with_block(&target_cfg, block_len).unwrap();
        let h = model.config.hidden_size as i64;
        let v = model.config.vocab_size as i64;

        // 1. Direct `select_batched_spanned` check: mixed lane 0 (device greedy) +
        //    lane 1 (host sampled). Injecting a failure on `eval_arrays` must return
        //    `Err` for the whole batch rather than `Ok([Ok(device), Err(host)])`.
        {
            let hidden = det_bf16(&[2, block_len as i64, h], 8001, 0.3);
            let logits = det_bf16(&[2, block_len as i64, v], 8002, 0.5);
            let mut ctx0 = DFlash2ContextCache::new(&model.config);
            let mut ctx1 = DFlash2ContextCache::new(&model.config);
            let lanes = vec![
                DFlash2BatchProposalLane {
                    context: &mut ctx0,
                    anchor: 3,
                    temperature: 0.0,
                    device_path: true,
                    want_confidence: false,
                },
                DFlash2BatchProposalLane {
                    context: &mut ctx1,
                    anchor: 7,
                    temperature: 0.75,
                    device_path: false,
                    want_confidence: false,
                },
            ];
            let mut rng0 = rand::rngs::StdRng::seed_from_u64(0x1111);
            let mut rng1 = rand::rngs::StdRng::seed_from_u64(0x2222);
            let mut rng_refs: Vec<&mut dyn Rng> = vec![&mut rng0, &mut rng1];

            let _fail =
                crate::array::fail_native_call_at("eval_arrays", "injected selector eval failure");
            let err = match model.selector.select_batched_spanned(
                &hidden,
                &logits,
                &lanes,
                None,
                &mut rng_refs,
            ) {
                Ok(_) => panic!(
                    "shared batched-selector eval error must return Err instead of leaking device lanes"
                ),
                Err(err) => err,
            };
            assert!(
                err.reason.contains("injected selector eval failure"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 2. End-to-end `propose_with_batched` recovery: mixed device+host batch hits
        //    one-shot `eval_arrays` failure during batched selection, drops failed
        //    outputs, restores pre-propose handles on EVERY lane, and recovers via
        //    `run_per_lane` matching solo reference outputs bit-for-bit.
        {
            let emb_w = det_bf16(&[v, h], 8100, 0.4);
            let target_embed = Embedding::from_weight(&emb_w).unwrap();
            let mut view = DenseTargetView {
                embedding: &target_embed,
                lm_head: None,
            };
            let init_lens = [3usize, 5usize];
            let anchors = [4u32, 9u32];
            let temps = [0.0f64, 0.75f64];
            let device_paths = [true, false];

            let mut solo_caches = Vec::with_capacity(2);
            let mut bat_caches = Vec::with_capacity(2);
            for (i, &init_len) in init_lens.iter().enumerate() {
                let mut sc = DFlash2ContextCache::new(&model.config);
                let mut bc = DFlash2ContextCache::new(&model.config);
                let tokens: Vec<u32> = (0..init_len)
                    .map(|t| ((i * 7 + t + 1) % model.config.vocab_size) as u32)
                    .collect();
                let t0 = det_bf16(&[1, init_len as i64, h], 8200 + i as u64 * 10, 0.3);
                let t1 = det_bf16(&[1, init_len as i64, h], 8201 + i as u64 * 10, 0.3);
                let fused = model.fuse_context(&[t0, t1]).unwrap();
                sc.append(&model, &fused, 0, &tokens).unwrap();
                bc.append(&model, &fused, 0, &tokens).unwrap();
                sc.eval().unwrap();
                bc.eval().unwrap();
                solo_caches.push(sc);
                bat_caches.push(bc);
            }

            let mut expected_ids = Vec::with_capacity(2);
            for i in 0..2 {
                let mut rng = rand::rngs::StdRng::seed_from_u64(0xA000 + i as u64);
                let (path, _) = model
                    .propose_with(
                        &mut view,
                        &mut solo_caches[i],
                        anchors[i],
                        block_len,
                        temps[i],
                        device_paths[i],
                        None,
                        &mut rng,
                    )
                    .unwrap();
                expected_ids.push(path_to_ids(path));
            }

            let mut rngs_owned: Vec<_> = (0..2)
                .map(|i| rand::rngs::StdRng::seed_from_u64(0xA000 + i as u64))
                .collect();
            let mut rng_refs: Vec<&mut dyn Rng> =
                rngs_owned.iter_mut().map(|r| r as &mut dyn Rng).collect();
            let mut batch_lanes: Vec<DFlash2BatchProposalLane<'_>> = bat_caches
                .iter_mut()
                .enumerate()
                .map(|(i, ctx)| DFlash2BatchProposalLane {
                    context: ctx,
                    anchor: anchors[i],
                    temperature: temps[i],
                    device_path: device_paths[i],
                    want_confidence: false,
                })
                .collect();

            let _fail = crate::array::fail_native_call_at(
                "eval_arrays",
                "injected batched selector eval failure",
            );
            let out =
                model.propose_with_batched(&mut view, &mut batch_lanes, &mut rng_refs, block_len);
            assert_eq!(out.len(), 2);
            for (i, res) in out.into_iter().enumerate() {
                let (path, _, _) = res.expect("run_per_lane recovery must succeed for both lanes");
                assert_eq!(
                    path_to_ids(path),
                    expected_ids[i],
                    "recovered lane {i} must match solo reference bit-for-bit"
                );
            }
            // Confirm the armed one-shot failure was actually triggered during batched selection
            // (so a fresh `eval_arrays` now succeeds).
            let probe = MxArray::from_int32(&[1], &[1])
                .unwrap()
                .add(&MxArray::scalar_int(2).unwrap())
                .unwrap();
            MxArray::eval_arrays(&[&probe]).expect(
                "one-shot eval_arrays failure should have been consumed by batched selector",
            );
        }
    }

    /// Reference IEEE-754 f32 host walk matching `dflash2_sampled_path.metal.inc`
    /// and `mlx_dflash2_sampled_path_cuda.cpp` line-for-line.
    fn host_sampled_path_f32(
        candidates: &[i32],
        scores: &[f32],
        uniforms: &[f32],
        temperature: f32,
        length: usize,
        width: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        let scale = temperature.max(f32::MIN_POSITIVE);
        let mut path = vec![0i32; length];
        let mut q = vec![0.0f32; length * width];
        let mut predecessor = 0usize;
        let mut failed = false;
        for position in 0..length {
            let row = (position * width + predecessor) * width;
            let out = position * width;
            let mut maximum = f32::NEG_INFINITY;
            let mut invalid = false;
            for candidate in 0..width {
                let value = scores[row + candidate];
                if value.is_finite() {
                    maximum = maximum.max(value);
                } else if value.is_nan() || value > 0.0 {
                    invalid = true;
                }
            }
            if failed || invalid || !maximum.is_finite() {
                failed = true;
                for candidate in 0..width {
                    q[out + candidate] = 0.0;
                }
                path[position] = -1;
                continue;
            }
            let mut sum = 0.0f32;
            for candidate in 0..width {
                let value = scores[row + candidate];
                let weight = if value.is_finite() {
                    ((value - maximum) / scale).exp()
                } else {
                    0.0
                };
                q[out + candidate] = weight;
                sum += weight;
            }
            let uniform = uniforms[position];
            let mut cumulative = 0.0f32;
            let mut selected = width;
            let mut last = 0usize;
            for candidate in 0..width {
                let probability = q[out + candidate] / sum;
                q[out + candidate] = probability;
                if probability <= 0.0 {
                    continue;
                }
                cumulative += probability;
                last = candidate;
                if selected == width && uniform < cumulative {
                    selected = candidate;
                }
            }
            if selected == width {
                selected = last;
            }
            path[position] = candidates[out + selected];
            predecessor = selected;
        }
        (path, q)
    }

    fn run_raw_sampled_path(
        candidates: &MxArray,
        scores: &MxArray,
        uniforms: &[f32],
        temperature: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let uniforms_arr = MxArray::from_float32(uniforms, &[uniforms.len() as i64]).unwrap();
        let temp_arr = MxArray::from_float32(&[temperature], &[1]).unwrap();
        let (path_arr, q_arr) =
            crate::kernels::dflash2::sampled_path(candidates, scores, &uniforms_arr, &temp_arr)
                .expect("sampled_path unexpectedly declined");
        MxArray::eval_arrays(&[&path_arr, &q_arr]).unwrap();
        (
            path_arr.to_int32().unwrap().to_vec(),
            q_arr.to_float32().unwrap().to_vec(),
        )
    }

    #[test]
    fn device_sampled_path_matches_host_walk_across_edge_cases_with_zero_host_waits() {
        if !unsafe { sys::mlx_metal_is_available() } && !crate::accelerator::cuda_ops_available() {
            return;
        }
        let length = 7usize;
        let width = 16usize;
        let vocab_size = 512usize;

        let mut cand_vals = Vec::with_capacity(length * width);
        for pos in 0..length {
            for k in 0..width {
                cand_vals.push(((pos * 31 + k * 7 + 5) % vocab_size) as i32);
            }
        }
        let mut state = 0x5EED_CAFE_1234_5678u64;
        let mut base_scores = Vec::with_capacity(length * width * width);
        for _ in 0..(length * width * width) {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            base_scores.push(u * 2.5);
        }

        // 1. Normal finite scores + zero host waits on lazy inputs via `device_sampled_path`.
        {
            let candidates =
                MxArray::from_int32(&cand_vals, &[1, length as i64, width as i64]).unwrap();
            let raw_scores =
                MxArray::from_float32(&base_scores, &[length as i64, width as i64, width as i64])
                    .unwrap();
            let zero = MxArray::from_float32(&[0.0], &[1]).unwrap();
            let lazy_scores = raw_scores.add(&zero).unwrap();
            assert!(!lazy_scores.is_available());

            let mut rng_dev = rand::rngs::StdRng::seed_from_u64(0xD5A1_0042);
            let mut rng_ref = rand::rngs::StdRng::seed_from_u64(0xD5A1_0042);
            let ref_uniforms: Vec<f32> = (0..length).map(|_| rng_ref.random::<f32>()).collect();
            let (want_path, want_q) =
                host_sampled_path_f32(&cand_vals, &base_scores, &ref_uniforms, 0.7, length, width);

            crate::array::host_waits::start();
            let path =
                device_sampled_path(&candidates, &lazy_scores, vocab_size, 0.7, &mut rng_dev)
                    .expect("device_sampled_path must succeed on GPU");
            let waits = crate::array::host_waits::take();
            assert!(
                waits.is_empty(),
                "device_sampled_path must incur zero host waits, got: {waits:?}"
            );

            let SelectorPath::Sampled { ids, rows } = path else {
                panic!("expected SelectorPath::Sampled");
            };
            assert!(
                !ids.is_available() && !rows.probs.is_available(),
                "device_sampled_path outputs must stay lazy until caller eval"
            );
            assert_eq!(rows.vocab_size, vocab_size);
            MxArray::eval_arrays(&[&ids, &rows.probs]).unwrap();
            let got_path = ids.to_int32().unwrap().to_vec();
            let got_q = rows.probs.to_float32().unwrap().to_vec();
            assert_eq!(got_path, want_path, "normal path mismatch");
            assert_eq!(got_q.len(), want_q.len());
            for (idx, (&g, &w)) in got_q.iter().zip(&want_q).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-6,
                    "normal q[{idx}] mismatch: got {g} want {w}"
                );
            }
        }

        // 2. Non-contiguous sliced `[1, L, K]` candidates view + partial `-inf` +
        //    edge uniforms (`0.0`, `1.0 - EPSILON`, `1.0`, `selected == K` fallback
        //    with trailing `-inf` slots so `last < K - 1`).
        {
            let mut double_cands = Vec::with_capacity(2 * length * width);
            double_cands.extend((0..length * width).map(|i| (i as i32) + 1000));
            double_cands.extend_from_slice(&cand_vals);
            let sliced_cands =
                MxArray::from_int32(&double_cands, &[2, length as i64, width as i64])
                    .unwrap()
                    .slice_axis(0, 1, 2)
                    .unwrap();

            let mut scores = base_scores.clone();
            // Mask leading and trailing candidates with `-inf` in every row so
            // `uniform = 0.0` picks first positive slot and `uniform = 1.0` falls
            // back to `last < K - 1`.
            for pos in 0..length {
                for pred in 0..width {
                    let row = (pos * width + pred) * width;
                    scores[row] = f32::NEG_INFINITY;
                    scores[row + width - 1] = f32::NEG_INFINITY;
                    scores[row + width - 2] = f32::NEG_INFINITY;
                }
            }
            let scores_arr =
                MxArray::from_float32(&scores, &[length as i64, width as i64, width as i64])
                    .unwrap();
            let edge_uniforms = [
                0.0f32,
                1.0 - f32::EPSILON,
                1.0f32,
                0.5f32,
                0.0f32,
                1.0f32,
                0.999_999_94f32,
            ];
            for temp in [0.6f32, 1e-45f32] {
                let (want_path, want_q) =
                    host_sampled_path_f32(&cand_vals, &scores, &edge_uniforms, temp, length, width);
                let (got_path, got_q) =
                    run_raw_sampled_path(&sliced_cands, &scores_arr, &edge_uniforms, temp);
                assert_eq!(
                    got_path, want_path,
                    "edge/-inf path mismatch at temp={temp}"
                );
                for (idx, (&g, &w)) in got_q.iter().zip(&want_q).enumerate() {
                    if w == 0.0 {
                        assert_eq!(
                            g.to_bits(),
                            0.0f32.to_bits(),
                            "edge/-inf q[{idx}] must be exact +0.0 at temp={temp}"
                        );
                    } else {
                        assert!(
                            (g - w).abs() <= 1e-6,
                            "edge/-inf q[{idx}] mismatch at temp={temp}: got {g} want {w}"
                        );
                    }
                }
            }
        }

        // 3. Failure semantics: NaN, +inf, and all-(-inf) in a reached row at
        //    position 2 must write `path = -1` and `q = 0.0` from position 2 onward,
        //    while preserving valid positions 0..2 bit-for-bit; an unreached NaN row
        //    must NOT poison the walk.
        {
            let candidates =
                MxArray::from_int32(&cand_vals, &[1, length as i64, width as i64]).unwrap();
            let uniforms = [0.25f32, 0.5, 0.75, 0.1, 0.9, 0.4, 0.6];
            let (clean_path, _) =
                host_sampled_path_f32(&cand_vals, &base_scores, &uniforms, 0.8, length, width);
            let pred_at_2 = cand_vals[width..2 * width]
                .iter()
                .position(|&id| id == clean_path[1])
                .unwrap();
            let unreached_pred = (pred_at_2 + 1) % width;

            // Unreached NaN at position 2 must not fail.
            let mut unreached_scores = base_scores.clone();
            unreached_scores[(2 * width + unreached_pred) * width + 3] = f32::NAN;
            let unreached_arr = MxArray::from_float32(
                &unreached_scores,
                &[length as i64, width as i64, width as i64],
            )
            .unwrap();
            let (got_ok_path, _) =
                run_raw_sampled_path(&candidates, &unreached_arr, &uniforms, 0.8);
            assert_eq!(
                got_ok_path, clean_path,
                "NaN in unreached predecessor row must not affect sampled path"
            );

            // Reached NaN, +inf, and all-(-inf) at position 2.
            for (label, poison) in [
                ("nan", Some(f32::NAN)),
                ("pos_inf", Some(f32::INFINITY)),
                ("all_neg_inf", None),
            ] {
                let mut scores = base_scores.clone();
                let row = (2 * width + pred_at_2) * width;
                match poison {
                    Some(bad) => scores[row + 4] = bad,
                    None => {
                        for k in 0..width {
                            scores[row + k] = f32::NEG_INFINITY;
                        }
                    }
                }
                let scores_arr =
                    MxArray::from_float32(&scores, &[length as i64, width as i64, width as i64])
                        .unwrap();
                let (want_path, want_q) =
                    host_sampled_path_f32(&cand_vals, &scores, &uniforms, 0.8, length, width);
                let (got_path, got_q) =
                    run_raw_sampled_path(&candidates, &scores_arr, &uniforms, 0.8);
                assert_eq!(got_path, want_path, "{label}: path mismatch");
                assert_eq!(&got_path[..2], &clean_path[..2], "{label}: prefix damaged");
                assert!(
                    got_path[2..].iter().all(|&id| id == -1),
                    "{label}: failed tail must be -1, got {:?}",
                    &got_path[2..]
                );
                for pos in 2..length {
                    for k in 0..width {
                        assert_eq!(
                            got_q[pos * width + k].to_bits(),
                            0.0f32.to_bits(),
                            "{label}: failed tail q[{pos},{k}] must be exact 0.0"
                        );
                    }
                }
                for idx in 0..(2 * width) {
                    assert!(
                        (got_q[idx] - want_q[idx]).abs() <= 1e-6,
                        "{label}: prefix q[{idx}] mismatch"
                    );
                }
            }
        }
    }
}
