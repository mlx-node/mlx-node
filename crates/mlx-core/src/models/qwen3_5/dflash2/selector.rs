use mlx_sys as sys;
use napi::bindgen_prelude::*;
use rand::{Rng, RngExt};

use super::spanned_head::{SpannedVocabLayout, remap_spanned_candidate_ids};
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, EmbeddingRawView};
use crate::sampling::{SparseDistribution, is_greedy_temperature};

pub struct CandidateSelector {
    pub predecessor_codebook: Embedding,
    pub successor_codebook: Embedding,
    pub hidden_projection: LinearProj,
    pub top_k: usize,
    pub rank: usize,
    pub vocab_size: usize,
    pub valid_vocab_size: Option<usize>,
    pub post_softcap: Option<f32>,
}

/// Apply post-correction logit softcap `cap * tanh(clamp(score / cap, -20.0, 20.0))`
/// on FP32 edge scores, preserving `-inf` and non-finite sentinels (matching
/// Splash `sampling.metal:1670-1675`). Identity when `softcap <= 0.0`.
pub fn apply_post_edge_softcap(scores: &MxArray, softcap: f32) -> Result<MxArray> {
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

pub fn normalized_selector_probs(scores: &[f32], temperature: f64) -> Result<Vec<f64>> {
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
pub enum SelectorPath {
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
pub fn device_sampled_path<R: Rng + ?Sized>(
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
    /// `(ids [B,L,16] i32, values [B,L,16] f32)` ascending by value — the
    /// exact widened logit values without a redundant `f32 -> bf16 -> f32`
    /// round-trip before `DFlash2SelectorEdges` / softcap edge scoring.
    /// `None` falls back to the generic `argpartition` path for shape, dtype,
    /// or backend capability misses.
    fn fused_topk16(&self, logits: &MxArray) -> Option<(MxArray, MxArray)> {
        if self.top_k != 16 {
            return None;
        }
        let shape = logits.shape().ok()?;
        if shape.len() != 3 || shape[0] < 1 {
            return None;
        }
        let (ids, values) = crate::kernels::dflash2::topk16(logits)?;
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
    pub fn fused_greedy_path_confidence(
        &self,
        candidates: &MxArray,
        scores: &MxArray,
    ) -> Option<(MxArray, MxArray)> {
        crate::kernels::dflash2::greedy_path_confidence(candidates, scores)
    }

    /// Original lazy device walk, retained both as the contract fallback and
    /// as an independent parity oracle for the fused kernel.
    pub fn lazy_greedy_path(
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

    #[cfg(feature = "test-hooks")]
    pub fn select<R: Rng + ?Sized>(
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
    pub fn select_spanned<R: Rng + ?Sized>(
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

    fn has_dense_codebooks(&self) -> bool {
        matches!(
            self.predecessor_codebook.raw_view(),
            Some(EmbeddingRawView::Dense(_))
        ) && matches!(
            self.successor_codebook.raw_view(),
            Some(EmbeddingRawView::Dense(_))
        )
    }

    pub(super) fn effective_valid_vocab_size(&self) -> usize {
        self.valid_vocab_size
            .unwrap_or(self.vocab_size)
            .min(self.vocab_size)
    }

    /// Compute top-K candidate vocabulary IDs (`[1, L, K]` Int32) and
    /// predecessor-conditioned transition scores (`[L, K, K]` Float32).
    pub fn select_lattice_arrays(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchor_ids: &MxArray,
        spanned_layout: Option<SpannedVocabLayout>,
    ) -> Result<(MxArray, MxArray)> {
        let logits_vocab = logits.shape_at(2)? as usize;
        let active_vocab = self.effective_valid_vocab_size();
        let logits_sliced;
        let active_logits = if spanned_layout.is_none() && logits_vocab > active_vocab {
            logits_sliced = logits.slice_axis(2, 0, active_vocab as i64)?;
            &logits_sliced
        } else {
            logits
        };
        let logits_dtype = active_logits.dtype()?;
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
        self.select_lattice_arrays_from_topk(
            hidden,
            candidates,
            unary,
            anchor_ids,
            spanned_layout,
            Some(logits_dtype),
        )
    }

    /// Compute predecessor-conditioned transition scores (`[L, K, K]` Float32)
    /// directly from pre-extracted ascending top-K `(candidates [1, L, K],
    /// unary [1, L, K])`, bypassing full-vocab logits materialization.
    pub(super) fn select_lattice_arrays_from_topk(
        &self,
        hidden: &MxArray,
        candidates: MxArray,
        unary: MxArray,
        anchor_ids: &MxArray,
        spanned_layout: Option<SpannedVocabLayout>,
        source_unary_dtype: Option<DType>,
    ) -> Result<(MxArray, MxArray)> {
        let length = hidden.shape_at(1)? as usize;
        let projected = self.hidden_projection.forward(hidden)?.reshape(&[
            length as i64,
            1,
            self.rank as i64,
        ])?;
        let candidates = if candidates.dtype()? == DType::Int32 {
            candidates
        } else {
            candidates.astype(DType::Int32)?
        };
        let candidates = if let Some(layout) = spanned_layout {
            remap_spanned_candidate_ids(&candidates, layout)?
        } else {
            candidates
        };
        let scores = self.edge_scores_with_unary_dtype(
            &candidates,
            &unary,
            &projected,
            anchor_ids,
            length,
            source_unary_dtype,
        )?;
        Ok((candidates, scores))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_with_anchor<R: Rng + ?Sized>(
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
    pub fn select_from_lattice<R: Rng + ?Sized>(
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

    /// Batched lattice array extraction across `N` lanes (`hidden: [N, L, H]`,
    /// `logits: [N, L, V]`, `anchors: &[u32]`): runs ONE batched `topk16` /
    /// `argpartition`, ONE batched `hidden_projection`, and batched edge
    /// scoring, returning unevaluated per-lane `(candidates [1, L, K] Int32,
    /// scores [L, K, K] Float32)` pairs matching [`Self::select_lattice_arrays`].
    pub fn select_lattice_arrays_batched(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchors: &[u32],
        spanned_layout: Option<SpannedVocabLayout>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        let n = anchors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let batch = hidden.shape_at(0)? as usize;
        if batch != n {
            return Err(Error::from_reason(format!(
                "DFlash2 select_lattice_arrays_batched batch {batch} != anchors len {n}"
            )));
        }
        let logits_vocab = logits.shape_at(2)? as usize;
        let active_vocab = self.effective_valid_vocab_size();
        let logits_sliced;
        let active_logits = if spanned_layout.is_none() && logits_vocab > active_vocab {
            logits_sliced = logits.slice_axis(2, 0, active_vocab as i64)?;
            &logits_sliced
        } else {
            logits
        };
        let logits_dtype = active_logits.dtype()?;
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
        self.select_lattice_arrays_batched_from_topk(
            hidden,
            all_candidates,
            all_unary,
            anchors,
            spanned_layout,
            Some(logits_dtype),
        )
    }

    /// Batched lattice array extraction directly from pre-extracted ascending
    /// top-K `(all_candidates [N, L, K], all_unary [N, L, K])`.
    pub(super) fn select_lattice_arrays_batched_from_topk(
        &self,
        hidden: &MxArray,
        all_candidates: MxArray,
        all_unary: MxArray,
        anchors: &[u32],
        spanned_layout: Option<SpannedVocabLayout>,
        source_unary_dtype: Option<DType>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        let n = anchors.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let batch = hidden.shape_at(0)? as usize;
        if batch != n {
            return Err(Error::from_reason(format!(
                "DFlash2 select_lattice_arrays_batched_from_topk batch {batch} != anchors len {n}"
            )));
        }
        let length = hidden.shape_at(1)? as usize;
        let all_candidates = if all_candidates.dtype()? == DType::Int32 {
            all_candidates
        } else {
            all_candidates.astype(DType::Int32)?
        };
        let all_candidates = if let Some(layout) = spanned_layout {
            remap_spanned_candidate_ids(&all_candidates, layout)?
        } else {
            all_candidates
        };
        let all_projected = self.hidden_projection.forward(hidden)?; // [N, L, rank]

        let per_lane_scores = self.edge_scores_batched_anchors(
            &all_candidates,
            &all_unary,
            &all_projected,
            anchors,
            length,
            source_unary_dtype,
        )?;
        let mut pairs = Vec::with_capacity(n);
        for (i, scores) in per_lane_scores.into_iter().enumerate() {
            let bi = i as i64;
            let cands = all_candidates.slice_axis(0, bi, bi + 1)?;
            pairs.push((cands, scores));
        }
        Ok(pairs)
    }

    /// Tensor-anchor counterpart to [`Self::select_lattice_arrays_batched_from_topk`]
    /// for compiled multi-lane head+selector graphs: consumes `anchor_ids: [N]`
    /// Int32 as a traced graph input (never baking host anchor tokens into the
    /// tape) with exact 0-ULP parity to the eager batched selector.
    pub(super) fn select_lattice_arrays_batched_tensor_from_topk(
        &self,
        hidden: &MxArray,
        all_candidates: MxArray,
        all_unary: MxArray,
        anchor_ids: &MxArray,
        spanned_layout: Option<SpannedVocabLayout>,
        source_unary_dtype: Option<DType>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        let n = hidden.shape_at(0)? as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_i64 = n as i64;
        let length = hidden.shape_at(1)? as usize;
        let len_i64 = length as i64;
        let top_k = self.top_k;
        let k_i64 = top_k as i64;
        let rank_i64 = self.rank as i64;
        let all_candidates = if all_candidates.dtype()? == DType::Int32 {
            all_candidates
        } else {
            all_candidates.astype(DType::Int32)?
        };
        let all_candidates = if let Some(layout) = spanned_layout {
            remap_spanned_candidate_ids(&all_candidates, layout)?
        } else {
            all_candidates
        };
        let all_projected = self.hidden_projection.forward(hidden)?; // [N, L, rank]

        let softcap = self.post_softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda
            && (softcap > 0.0
                || !matches!(
                    std::env::var("MLX_DFLASH2_SELECTOR_EDGES_FP32")
                        .ok()
                        .as_deref()
                        .map(str::trim),
                    Some("0" | "false" | "FALSE" | "off" | "OFF")
                ))
            && unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 };
        if top_k == 16 && self.rank == 256 && (use_cuda || use_metal) && self.has_dense_codebooks()
        {
            let predecessor = self.predecessor_codebook.get_weight();
            let successor = self.successor_codebook.get_weight();
            let unary_arg;
            let unary_ref = if use_cuda || all_unary.dtype()? == DType::Float32 {
                &all_unary
            } else {
                unary_arg = all_unary.astype(DType::Float32)?;
                &unary_arg
            };
            if use_metal
                && n > 1
                && let Some(all_scores) = crate::kernels::dflash2::selector_edges(
                    &all_candidates,
                    unary_ref,
                    &all_projected,
                    &predecessor,
                    &successor,
                    anchor_ids,
                    softcap,
                )
            {
                let cand_bounds: Vec<i64> = (1..n_i64).collect();
                let score_bounds: Vec<i64> = (1..n_i64).map(|i| i * len_i64).collect();
                let cand_lanes = all_candidates.split_sections(&cand_bounds, 0)?;
                let score_lanes = all_scores
                    .reshape(&[n_i64 * len_i64, k_i64, k_i64])?
                    .split_sections(&score_bounds, 0)?;
                return Ok(cand_lanes.into_iter().zip(score_lanes).collect());
            }
            let mut pairs = Vec::with_capacity(n);
            let mut all_ok = true;
            for i in 0..n {
                let bi = i as i64;
                let cand_i = all_candidates.slice_axis(0, bi, bi + 1)?;
                let unary_i = unary_ref.slice_axis(0, bi, bi + 1)?;
                let proj_i = all_projected
                    .slice_axis(0, bi, bi + 1)?
                    .reshape(&[len_i64, 1, rank_i64])?;
                let anchor_i = anchor_ids.slice_axis(0, bi, bi + 1)?;
                if let Some(scores) = crate::kernels::dflash2::selector_edges(
                    &cand_i,
                    &unary_i,
                    &proj_i,
                    &predecessor,
                    &successor,
                    &anchor_i,
                    softcap,
                ) {
                    pairs.push((cand_i, scores));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return Ok(pairs);
            }
        }

        // Batched MLX fallback path (exact match to `edge_scores_batched_anchors`,
        // consuming the traced `[N]` Int32 `anchor_ids` tensor directly).
        let candidate_flat = all_candidates.reshape(&[n_i64 * len_i64 * k_i64])?;
        let successors = self
            .successor_codebook
            .forward(&candidate_flat)?
            .reshape(&[n_i64, len_i64, k_i64, rank_i64])?;
        let anchor_embeddings = self
            .predecessor_codebook
            .forward(anchor_ids)?
            .reshape(&[n_i64, 1, 1, rank_i64])?
            .broadcast_to(&[n_i64, 1, k_i64, rank_i64])?;
        let predecessors = if length > 1 {
            let prev_ids = all_candidates.slice_axis(1, 0, len_i64 - 1)?;
            let previous = self
                .predecessor_codebook
                .forward(&prev_ids.reshape(&[n_i64 * (len_i64 - 1) * k_i64])?)?
                .reshape(&[n_i64, len_i64 - 1, k_i64, rank_i64])?;
            MxArray::concatenate(&anchor_embeddings, &previous, 1)?
        } else {
            anchor_embeddings
        };
        let proj_4d = all_projected.reshape(&[n_i64, len_i64, 1, rank_i64])?;
        let edges = predecessors
            .mul(&proj_4d)?
            .matmul(&successors.transpose(Some(&[0, 1, 3, 2]))?)?;
        let unary_4d = all_unary.reshape(&[n_i64, len_i64, 1, k_i64])?;
        let all_scores = if softcap > 0.0 {
            let unary_f32 = if unary_4d.dtype()? == DType::Float32 {
                unary_4d
            } else {
                unary_4d.astype(DType::Float32)?
            };
            let scores_f32 = edges.astype(DType::Float32)?.add(&unary_f32)?;
            apply_post_edge_softcap(&scores_f32, softcap)?
        } else {
            let unary_native = match source_unary_dtype {
                Some(dt) if unary_4d.dtype()? != dt => unary_4d.astype(dt)?,
                _ => unary_4d,
            };
            edges.add(&unary_native)?.astype(DType::Float32)?
        };
        let mut pairs = Vec::with_capacity(n);
        for i in 0..n {
            let bi = i as i64;
            let cands = all_candidates.slice_axis(0, bi, bi + 1)?;
            let scores = all_scores
                .slice_axis(0, bi, bi + 1)?
                .reshape(&[len_i64, k_i64, k_i64])?;
            pairs.push((cands, scores));
        }
        Ok(pairs)
    }

    /// Batched candidate selection across `N` lanes (`hidden: [N, L, H]`,
    /// `logits: [N, L, V]`): runs ONE batched `topk16` / `argpartition`, ONE
    /// batched `hidden_projection`, batched edge scoring (using fused
    /// `selector_edges` per lane when eligible, else ONE batched codebook
    /// lookup + matmul across all `N` lanes), lazy device selection for
    /// device-path lanes, and ONE single `MxArray::eval_arrays` across all
    /// host-walk lanes (1 sync instead of `N`), preserving exact lane-order
    /// RNG draws.
    pub fn select_batched_spanned(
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
        let anchors: Vec<u32> = lanes.iter().map(|lane| lane.anchor).collect();
        let per_lane =
            self.select_lattice_arrays_batched(hidden, logits, &anchors, spanned_layout)?;
        self.select_batched_from_lattice_pairs(per_lane, length, lanes, rngs)
    }

    /// Batched candidate selection directly from pre-extracted ascending top-K
    /// `(all_candidates [N, L, K], all_unary [N, L, K])`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_batched_from_topk(
        &self,
        hidden: &MxArray,
        all_candidates: MxArray,
        all_unary: MxArray,
        lanes: &[super::DFlash2BatchProposalLane<'_>],
        spanned_layout: Option<SpannedVocabLayout>,
        source_unary_dtype: Option<DType>,
        rngs: &mut [&mut dyn Rng],
    ) -> Result<Vec<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>>> {
        let n = lanes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let length = hidden.shape_at(1)? as usize;
        let anchors: Vec<u32> = lanes.iter().map(|lane| lane.anchor).collect();
        let per_lane = self.select_lattice_arrays_batched_from_topk(
            hidden,
            all_candidates,
            all_unary,
            &anchors,
            spanned_layout,
            source_unary_dtype,
        )?;
        self.select_batched_from_lattice_pairs(per_lane, length, lanes, rngs)
    }

    fn select_batched_from_lattice_pairs(
        &self,
        per_lane: Vec<(MxArray, MxArray)>,
        length: usize,
        lanes: &[super::DFlash2BatchProposalLane<'_>],
        rngs: &mut [&mut dyn Rng],
    ) -> Result<Vec<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>>> {
        let n = lanes.len();

        let effective_vocab = self.effective_valid_vocab_size();
        let mut results: Vec<
            Option<Result<(SelectorPath, Vec<SparseDistribution>, Option<MxArray>)>>,
        > = (0..n).map(|_| None).collect();
        let mut host_indices = Vec::new();

        // Phase 1: build lazy device paths in exact lane order (zero syncs);
        // defer host-walk lanes so they evaluate together in ONE GPU sync.
        for (i, (lane, rng)) in lanes.iter().zip(rngs.iter_mut()).enumerate() {
            let (cands_i, scores_i) = &per_lane[i];
            let greedy = is_greedy_temperature(lane.temperature);
            if greedy && lane.device_path {
                let lane_res = (|| {
                    let mut conf = None;
                    if lane.want_confidence
                        && let Some((path, probabilities)) =
                            self.fused_greedy_path_confidence(cands_i, scores_i)
                    {
                        conf = Some(probabilities);
                        return Ok((SelectorPath::Device(path), Vec::new(), conf));
                    }
                    let path = match self.fused_greedy_path(cands_i, scores_i) {
                        Some(path) => path,
                        None => self.lazy_greedy_path(cands_i, scores_i, length)?,
                    };
                    Ok((SelectorPath::Device(path), Vec::new(), conf))
                })();
                results[i] = Some(lane_res);
            } else if !greedy
                && lane.device_path
                && let Some(path) =
                    device_sampled_path(cands_i, scores_i, effective_vocab, lane.temperature, *rng)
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
                eval_refs.push(&per_lane[i].0);
                eval_refs.push(&per_lane[i].1);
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
                    let candidate_ids = per_lane[i].0.to_int32()?;
                    let edge_scores = per_lane[i].1.to_float32()?;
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

    fn edge_scores_batched_anchors(
        &self,
        candidates: &MxArray,
        unary: &MxArray,
        projected: &MxArray,
        anchors: &[u32],
        length: usize,
        source_unary_dtype: Option<DType>,
    ) -> Result<Vec<MxArray>> {
        let n = anchors.len();
        let n_i64 = n as i64;
        let len_i64 = length as i64;
        let k_i64 = self.top_k as i64;
        let rank_i64 = self.rank as i64;
        let softcap = self.post_softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda
            && (softcap > 0.0
                || !matches!(
                    std::env::var("MLX_DFLASH2_SELECTOR_EDGES_FP32")
                        .ok()
                        .as_deref()
                        .map(str::trim),
                    Some("0" | "false" | "FALSE" | "off" | "OFF")
                ))
            && unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 };
        if self.top_k == 16
            && self.rank == 256
            && (use_cuda || use_metal)
            && self.has_dense_codebooks()
        {
            let predecessor = self.predecessor_codebook.get_weight();
            let successor = self.successor_codebook.get_weight();
            let unary_arg;
            let unary_ref = if use_cuda || unary.dtype()? == DType::Float32 {
                unary
            } else {
                unary_arg = unary.astype(DType::Float32)?;
                &unary_arg
            };
            let mut fused = Vec::with_capacity(n);
            let mut all_ok = true;
            for (i, &anchor) in anchors.iter().enumerate() {
                let bi = i as i64;
                let cand_i = candidates.slice_axis(0, bi, bi + 1)?;
                let unary_i = unary_ref.slice_axis(0, bi, bi + 1)?;
                let proj_i = projected
                    .slice_axis(0, bi, bi + 1)?
                    .reshape(&[len_i64, 1, rank_i64])?;
                let anchor_i = MxArray::from_int32(&[anchor as i32], &[1])?;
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
        let anchor_vals: Vec<i32> = anchors.iter().map(|&anchor| anchor as i32).collect();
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
        let unary_4d = unary.reshape(&[n_i64, len_i64, 1, k_i64])?;
        let all_scores = if softcap > 0.0 {
            let unary_f32 = if unary_4d.dtype()? == DType::Float32 {
                unary_4d
            } else {
                unary_4d.astype(DType::Float32)?
            };
            let scores_f32 = edges.astype(DType::Float32)?.add(&unary_f32)?;
            apply_post_edge_softcap(&scores_f32, softcap)?
        } else {
            // Preserve native model-dtype add rounding on the unfused fallback
            // path (matching `take_along_axis`) when `fused_topk16` passed
            // widened FP32 unary values from lower-precision logits.
            let unary_native = match source_unary_dtype {
                Some(dt) if unary_4d.dtype()? != dt => unary_4d.astype(dt)?,
                _ => unary_4d,
            };
            edges.add(&unary_native)?.astype(DType::Float32)?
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

    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub fn edge_scores(
        &self,
        candidates: &MxArray,
        unary: &MxArray,
        projected: &MxArray,
        anchor_ids: &MxArray,
        length: usize,
    ) -> Result<MxArray> {
        self.edge_scores_with_unary_dtype(candidates, unary, projected, anchor_ids, length, None)
    }

    fn edge_scores_with_unary_dtype(
        &self,
        candidates: &MxArray,
        unary: &MxArray,
        projected: &MxArray,
        anchor_ids: &MxArray,
        length: usize,
        source_unary_dtype: Option<DType>,
    ) -> Result<MxArray> {
        let softcap = self.post_softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
        let use_cuda = crate::accelerator::cuda_ops_available();
        let use_metal = !use_cuda
            && (softcap > 0.0
                || !matches!(
                    std::env::var("MLX_DFLASH2_SELECTOR_EDGES_FP32")
                        .ok()
                        .as_deref()
                        .map(str::trim),
                    Some("0" | "false" | "FALSE" | "off" | "OFF")
                ))
            && unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 };
        if self.top_k == 16
            && self.rank == 256
            && (use_cuda || use_metal)
            && self.has_dense_codebooks()
        {
            let predecessor = self.predecessor_codebook.get_weight();
            let successor = self.successor_codebook.get_weight();
            let unary_arg;
            let unary_ref = if use_cuda || unary.dtype()? == DType::Float32 {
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
        let unary_3d = unary.reshape(&[length as i64, 1, self.top_k as i64])?;
        if softcap > 0.0 {
            let unary_f32 = if unary_3d.dtype()? == DType::Float32 {
                unary_3d
            } else {
                unary_3d.astype(DType::Float32)?
            };
            let scores_f32 = edges.astype(DType::Float32)?.add(&unary_f32)?;
            apply_post_edge_softcap(&scores_f32, softcap)
        } else {
            // Preserve native model-dtype add rounding on the unfused fallback
            // path (matching `take_along_axis`) when `fused_topk16` passed
            // widened FP32 unary values from lower-precision logits.
            let unary_native = match source_unary_dtype {
                Some(dt) if unary_3d.dtype()? != dt => unary_3d.astype(dt)?,
                _ => unary_3d,
            };
            let scores = edges.add(&unary_native)?;
            scores.astype(DType::Float32)
        }
    }
}
