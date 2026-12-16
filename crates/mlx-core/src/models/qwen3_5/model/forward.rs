//! Shared prefill/forward numeric core.

use super::*;

use crate::models::forward as fwd;

/// Default prefill chunk size (tokens per chunk).
/// Matches Python mlx-lm's `prefill_step_size` default of 2048.
pub const PREFILL_STEP_SIZE: i64 = 2048;

/// Metal allocator pool size above which a decide drains the free pool.
/// Below this the pool's own reuse is cheaper than a sync+wipe, and the
/// CacheLimitCoordinator cap already bounds steady-state growth.
const CLEF_CLEAR_CACHE_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;

/// High tag on the compiled CLEF decide-backbone `fn_id`: bits 8..31 carry
/// the per-instance `model_id`, the rest of the id is fixed — `shapeless =
/// false` puts each prompt length on its own tape inside the entry's compile
/// cache. `Qwen35Inner`'s Drop erases `COMPILED_DECIDE_TAG | model_id << 8`
/// under `...FFFF_FF00` so an unload releases the captured weights.
pub const COMPILED_DECIDE_TAG: u64 = 0xC1EF_3500_0000_0000;
pub const COMPILED_DECIDE_ERASE_MASK: u64 = 0xFFFF_FFFF_FFFF_FF00;

/// Cap on distinct prompt lengths a model may give a compiled decide tape.
/// `shapeless = false` keeps one tape per T in the process-global compile
/// cache with no eviction; beyond this many shapes a new length runs the
/// eager backbone instead of growing the registry without bound. Decide
/// prompts re-use a small set of lengths, so the cap leaves every realistic
/// workload compiled while pinning worst-case tape memory.
const CLEF_COMPILED_DECIDE_MAX_TAPES: usize = 32;

/// Evaluate all cache arrays across all layers to materialize them on GPU.
/// Must be called between prefill chunks to break lazy dependency chains.
pub fn eval_layer_caches(caches: &Option<Vec<Qwen3_5LayerCache>>) -> Result<()> {
    fwd::eval_layer_caches(caches)
}

/// Async variant of `eval_layer_caches`: kicks GPU on cache materialization
/// but does NOT block the CPU. Used between prefill chunks so the CPU can
/// start building the next chunk's graph while the previous chunk's cache
/// writes are still in flight.
pub fn async_eval_layer_caches(caches: &Option<Vec<Qwen3_5LayerCache>>) {
    fwd::async_eval_layer_caches(caches);
}

/// Chunked prefill: process prompt in chunks of `PREFILL_STEP_SIZE`, evaluating
/// caches and clearing compute cache between chunks to bound peak memory.
///
/// Accepts `&MxArray` shaped `[1, seq_len]`. Slices on GPU — no data roundtrip.
/// For `&[u32]` inputs (from tokenizer), callers convert with `MxArray::from_uint32` first.
#[allow(clippy::too_many_arguments)]
pub fn chunked_prefill(
    prompt: &MxArray,
    embedding: &Embedding,
    layers: &mut [DecoderLayer],
    caches: &mut Option<Vec<Qwen3_5LayerCache>>,
    final_norm: &RMSNorm,
    lm_head: &Option<LinearProj>,
    generation_stream: crate::stream::Stream,
    turn_cancel: Option<&AtomicBool>,
) -> Result<MxArray> {
    chunked_prefill_with_size(
        prompt,
        embedding,
        layers,
        caches,
        final_norm,
        lm_head,
        generation_stream,
        PREFILL_STEP_SIZE,
        turn_cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn chunked_prefill_with_size(
    prompt: &MxArray,
    embedding: &Embedding,
    layers: &mut [DecoderLayer],
    caches: &mut Option<Vec<Qwen3_5LayerCache>>,
    final_norm: &RMSNorm,
    lm_head: &Option<LinearProj>,
    generation_stream: crate::stream::Stream,
    chunk_size: i64,
    turn_cancel: Option<&AtomicBool>,
) -> Result<MxArray> {
    let mut ctx = (embedding, layers, caches, final_norm, lm_head);
    fwd::chunked_prefill(
        &mut ctx,
        prompt,
        generation_stream,
        chunk_size,
        true,
        move |_| turn_cancel,
        |ctx, chunk, is_final| {
            let hidden = forward_pre_norm_inner(chunk, ctx.0, ctx.1, ctx.2)?;
            if is_final {
                project_last_logits_from_pre_norm_hidden(&hidden, ctx.3, ctx.4, ctx.0)
            } else {
                Ok(hidden)
            }
        },
        |ctx| {
            fwd::async_eval_layer_caches(&*ctx.2);
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
            Ok(fwd::ChunkBarrier::Submitted)
        },
    )
}

/// Lock-free forward pass through all layers.
/// Attention layer handles causal masking internally via "causal" SDPA mode.
/// Format an `MxArray`'s shape for logging. Returns `[d0, d1, ...]`
/// or `"<unavailable>"` if `ndim()` fails.
fn shape_dbg(arr: &MxArray) -> String {
    let ndim = match arr.ndim() {
        Ok(n) => n,
        Err(_) => return "<unavailable>".to_string(),
    };
    let mut dims: Vec<i64> = Vec::with_capacity(ndim as usize);
    for axis in 0..ndim {
        match arr.shape_at(axis) {
            Ok(d) => dims.push(d),
            Err(_) => return "<unavailable>".to_string(),
        }
    }
    format!("{:?}", dims)
}

pub fn forward_inner(
    input_ids: &MxArray,
    embedding: &Embedding,
    layers: &mut [DecoderLayer],
    caches: &mut Option<Vec<Qwen3_5LayerCache>>,
    final_norm: &RMSNorm,
    lm_head: &Option<LinearProj>,
) -> Result<MxArray> {
    let h = fwd::forward_body_normed(
        input_ids,
        embedding,
        layers,
        caches,
        final_norm,
        |layer, h, caches, i| {
            layer.forward(h, None, caches.as_mut().map(|c| &mut c[i]), None, true)
        },
    )?;
    fwd::project_logits(&h, lm_head.as_ref(), embedding)
}

pub fn forward_pre_norm_inner(
    input_ids: &MxArray,
    embedding: &Embedding,
    layers: &mut [DecoderLayer],
    caches: &mut Option<Vec<Qwen3_5LayerCache>>,
) -> Result<MxArray> {
    let num_layers = layers.len();
    // Plain layer loop.
    //
    // This is the SHARED pre-norm primitive: it MUST return the full
    // per-position hidden. The MTP prompt-hidden path
    // (`chunked_prefill_with_hidden_with_size`) keeps the result and
    // re-slices it by chunk length, so a last-token slice here would
    // corrupt it. The logits-only callers get the equivalent of the
    // upstream last-token optimization from
    // `project_last_logits_from_pre_norm_hidden` (which slices before
    // `final_norm` + `lm_head`), so the slice deliberately does NOT
    // live in this loop.
    fwd::forward_pre_norm_with(
        input_ids,
        |ids| {
            let h = embedding.forward(ids)?;
            debug!(
                "Qwen3.5 forward_inner: input_ids_shape={} post_embed_shape={}",
                shape_dbg(input_ids),
                shape_dbg(&h),
            );
            Ok(h)
        },
        layers,
        caches,
        |layer, h, caches, i| {
            let out = layer.forward(h, None, caches.as_mut().map(|c| &mut c[i]), None, true)?;
            if i == 0 || i + 1 == num_layers {
                debug!(
                    "Qwen3.5 forward_inner: post_layer[{}/{}] shape={}",
                    i,
                    num_layers,
                    shape_dbg(&out),
                );
            }
            Ok(out)
        },
        None,
    )
}

/// How much of the sequence an external-draft target forward must project.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DFlash2LogitsSpan {
    None,
    All,
    LastRow,
}

/// Device-agnostic DFlash2 target forward. It captures the draft's residual
/// taps and, for a verify block, the GDN tape needed to keep only accepted
/// rows. The Metal pool path has its own fused implementation.
pub fn forward_dflash2_eager_with_taps(
    inner: &mut Qwen35Inner,
    input_ids: &MxArray,
    tap_layers: &[usize],
    record_tape: bool,
    logits_span: DFlash2LogitsSpan,
) -> Result<(
    MxArray,
    Vec<MxArray>,
    Vec<Option<super::super::gated_delta_net::GdnLayerTape>>,
)> {
    forward_dflash2_eager_with_taps_deferred(
        inner,
        input_ids,
        tap_layers,
        record_tape,
        logits_span,
        None,
    )
}

/// [`forward_dflash2_eager_with_taps`] with optional per-layer CUDA deferred
/// GDN fold (`cuda_pending`). When `Some`, each linear layer folds
/// `pending[index]` into `cache[index][1]` during its verify step and clears
/// `pending[index]` immediately afterward so `cache[i][1] + pending[i]` stays
/// exact at every layer boundary. Uses cross-layer `AddRMSNorm` fusion across
/// all decoder layers and into `inner.final_norm`.
pub fn forward_dflash2_eager_with_taps_deferred(
    inner: &mut Qwen35Inner,
    input_ids: &MxArray,
    tap_layers: &[usize],
    record_tape: bool,
    logits_span: DFlash2LogitsSpan,
    cuda_pending: Option<&mut [Option<super::super::layer_cache::CudaPendingGdn>]>,
) -> Result<(
    MxArray,
    Vec<MxArray>,
    Vec<Option<super::super::gated_delta_net::GdnLayerTape>>,
)> {
    forward_dflash2_eager_with_taps_deferred_tree(
        inner,
        input_ids,
        tap_layers,
        record_tape,
        logits_span,
        cuda_pending,
        None,
    )
}

/// Tree-verification variant of [`forward_dflash2_eager_with_taps_deferred`].
/// When `tree` is `Some`, routes FullAttention through tree-depth RoPE +
/// `sdpa_tree_few` and GDN layers through `prepare_tree` + `tree_step_deferred`
/// while preserving cross-layer `AddRMSNorm` fusion (`tree_len <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn forward_dflash2_eager_with_taps_deferred_tree(
    inner: &mut Qwen35Inner,
    input_ids: &MxArray,
    tap_layers: &[usize],
    record_tape: bool,
    logits_span: DFlash2LogitsSpan,
    mut cuda_pending: Option<&mut [Option<super::super::layer_cache::CudaPendingGdn>]>,
    tree: Option<&super::super::verify_tree::TreeDeviceViews>,
) -> Result<(
    MxArray,
    Vec<MxArray>,
    Vec<Option<super::super::gated_delta_net::GdnLayerTape>>,
)> {
    use super::super::decoder_layer::LayerResidual;

    if tap_layers.is_empty() || tap_layers.iter().any(|&layer| layer >= inner.layers.len()) {
        return Err(Error::from_reason(format!(
            "DFlash2 target tap layers are invalid: {tap_layers:?} for {} layers",
            inner.layers.len()
        )));
    }
    if input_ids.shape_at(1)? == 0 {
        return Err(Error::from_reason(
            "DFlash2 target forward needs at least one token",
        ));
    }
    if let Some(pending) = cuda_pending.as_deref()
        && pending.len() != inner.layers.len()
    {
        return Err(Error::from_reason(format!(
            "DFlash2 deferred GDN pending length {} != layer count {}",
            pending.len(),
            inner.layers.len()
        )));
    }
    let seq_len = input_ids.shape_at(1)?;
    if let Some(tv) = tree
        && seq_len as usize != tv.tree_len
    {
        return Err(Error::from_reason(format!(
            "DFlash2 tree target forward seq_len {seq_len} != tree_len {}",
            tv.tree_len
        )));
    }
    // Fuse cross-layer MLP residual add into the next layer's input_layernorm
    // for decode/verify steps (seq_len <= 16, including verify trees). Prefill
    // keeps eager residual materialization so an extra [chunk_rows, hidden]
    // tensor is not held live across layer boundaries (+30 MB peak RAM on 6k chunks).
    let use_cross_norm = seq_len <= 16;
    let mut state = LayerResidual::Hidden(inner.embedding.forward(input_ids)?);
    let mut taps = vec![None; tap_layers.len()];
    let mut tape = (0..inner.layers.len()).map(|_| None).collect::<Vec<_>>();
    let last_layer_idx = inner.layers.len().saturating_sub(1);
    let can_prune_final_layer = !record_tape
        && cuda_pending.is_none()
        && tree.is_none()
        && logits_span != DFlash2LogitsSpan::All
        && !tap_layers.contains(&last_layer_idx);
    let capture_tap = |taps: &mut [Option<MxArray>], layer_idx: usize, hidden: &MxArray| {
        for (slot, &tap_layer) in tap_layers.iter().enumerate() {
            if tap_layer == layer_idx {
                taps[slot] = Some(hidden.clone());
            }
        }
    };
    for index in 0..inner.layers.len() {
        let mut cache = inner.caches.as_mut().map(|caches| &mut caches[index]);
        if can_prune_final_layer
            && index == last_layer_idx
            && let Some((prev_completed, next_state)) = inner.layers[index]
                .forward_final_prefill_pruned_pending(
                    &state,
                    cache.as_deref_mut(),
                    logits_span == DFlash2LogitsSpan::LastRow,
                )?
        {
            if index > 0 && matches!(state, LayerResidual::Pending { .. }) {
                capture_tap(&mut taps, index - 1, &prev_completed);
            }
            state = next_state;
            continue;
        }
        let layer_deferred = cuda_pending
            .as_deref()
            .map(|pending| pending[index].as_ref());
        let was_pending = matches!(state, LayerResidual::Pending { .. });
        let (prev_completed, next_state) = if record_tape {
            let mut slot = None;
            let res = inner.layers[index].forward_inner_with_tape_pending_tree(
                state,
                None,
                cache,
                None,
                true,
                Some(&mut slot),
                layer_deferred,
                tree,
            )?;
            tape[index] = slot;
            res
        } else {
            inner.layers[index].forward_inner_with_tape_pending_tree(
                state,
                None,
                cache,
                None,
                true,
                None,
                layer_deferred,
                tree,
            )?
        };
        if let Some(pending) = cuda_pending.as_deref_mut() {
            pending[index] = None;
        }
        if index > 0 && was_pending {
            capture_tap(&mut taps, index - 1, &prev_completed);
        }
        if use_cross_norm {
            state = next_state;
        } else {
            let completed = next_state.into_hidden()?;
            capture_tap(&mut taps, index, &completed);
            state = LayerResidual::Hidden(completed);
        }
    }
    enum FinalOutput {
        Hidden(MxArray),
        Normed(MxArray),
    }
    let last_layer_tapped = tap_layers.contains(&last_layer_idx);
    let final_out = match logits_span {
        DFlash2LogitsSpan::None => {
            let hidden = state.into_hidden()?;
            if last_layer_tapped {
                capture_tap(&mut taps, last_layer_idx, &hidden);
            }
            FinalOutput::Hidden(hidden)
        }
        DFlash2LogitsSpan::All => match state {
            LayerResidual::Hidden(hidden) => {
                if last_layer_tapped {
                    capture_tap(&mut taps, last_layer_idx, &hidden);
                }
                FinalOutput::Normed(inner.final_norm.forward(&hidden)?)
            }
            LayerResidual::Pending { h, delta } => {
                let (hidden, normalized) =
                    DecoderLayer::add_residual_norm(&inner.final_norm, &h, &delta)?;
                if last_layer_tapped {
                    capture_tap(&mut taps, last_layer_idx, &hidden);
                }
                FinalOutput::Normed(normalized)
            }
        },
        DFlash2LogitsSpan::LastRow => {
            if last_layer_tapped {
                let hidden = state.into_hidden()?;
                capture_tap(&mut taps, last_layer_idx, &hidden);
                let rows = hidden.shape_at(1)?;
                let last = if rows == 1 {
                    hidden
                } else {
                    hidden.slice_axis(1, rows - 1, rows)?
                };
                FinalOutput::Normed(inner.final_norm.forward(&last)?)
            } else {
                let normalized = match state {
                    LayerResidual::Hidden(hidden) => {
                        let rows = hidden.shape_at(1)?;
                        let last = if rows == 1 {
                            hidden
                        } else {
                            hidden.slice_axis(1, rows - 1, rows)?
                        };
                        inner.final_norm.forward(&last)?
                    }
                    LayerResidual::Pending { h, delta } => {
                        let rows = h.shape_at(1)?;
                        let (h_last, delta_last) = if rows == 1 {
                            (h, delta)
                        } else {
                            (
                                h.slice_axis(1, rows - 1, rows)?,
                                delta.slice_axis(1, rows - 1, rows)?,
                            )
                        };
                        DecoderLayer::add_residual_norm(&inner.final_norm, &h_last, &delta_last)?.1
                    }
                };
                FinalOutput::Normed(normalized)
            }
        }
    };
    let taps = taps
        .into_iter()
        .enumerate()
        .map(|(slot, tap)| {
            tap.ok_or_else(|| {
                Error::from_reason(format!(
                    "DFlash2 target tap {} at layer {} was not captured",
                    slot, tap_layers[slot]
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    match final_out {
        FinalOutput::Hidden(hidden) => Ok((hidden, taps, tape)),
        FinalOutput::Normed(normalized) => {
            let logits = project_logits_from_hidden(&normalized, &inner.lm_head, &inner.embedding)?;
            Ok((logits, taps, tape))
        }
    }
}

pub fn project_logits_from_hidden(
    hidden: &MxArray,
    lm_head: &Option<LinearProj>,
    embedding: &Embedding,
) -> Result<MxArray> {
    fwd::project_logits(hidden, lm_head.as_ref(), embedding)
}

fn project_last_logits_from_pre_norm_hidden(
    hidden: &MxArray,
    final_norm: &RMSNorm,
    lm_head: &Option<LinearProj>,
    embedding: &Embedding,
) -> Result<MxArray> {
    fwd::project_last_hidden_logits(hidden, final_norm, |h| {
        fwd::project_logits(h, lm_head.as_ref(), embedding)
    })
}

/// Partition `total` committed tokens into chunk sizes all within the
/// commit graph's `M in [1, 7]` window.
///
/// Strategy: greedily take size-6 chunks. The final remainder `r` is
/// `total % 6`:
///   - `r == 0`           → all chunks are size 6.
///   - `r >= 2`           → append one chunk of size `r`.
///   - `r == 1`           -> append one chunk of size 1.
///
/// Precondition: `total >= 1`. For `total in {1..7}` the single chunk is
/// `total` itself.
///
/// `pub`: also used by `MoeMtpStepper::begin_mtp_decode`'s
/// committed-history v2 prompt-prefix seed
/// (`crate::models::qwen3_5_moe::model`), which mirrors this dense chunking.
pub fn partition_prefill_chunks(total: usize) -> Vec<usize> {
    debug_assert!(total >= 1, "partition_prefill_chunks: total must be >= 1");
    const CHUNK: usize = 6;
    if total == 1 {
        return vec![1];
    }
    if total <= 7 {
        // A single chunk in [1, 7] covers it directly.
        return vec![total];
    }
    let mut chunks: Vec<usize> = Vec::new();
    let mut remaining = total;
    while remaining > 7 {
        chunks.push(CHUNK);
        remaining -= CHUNK;
    }
    // `remaining` is now in [1, 7]. Push it directly.
    debug_assert!(
        (1..=7).contains(&remaining),
        "partition_prefill_chunks: remainder {remaining} out of [1, 7]"
    );
    chunks.push(remaining);
    chunks
}

impl Qwen35Inner {
    /// Compiled decide backbone: embedding -> all layers -> `final_norm` as
    /// ONE traced graph replayed per call. Graph inputs are `[ids, zero
    /// conv-history, zero recurrent-state]` — each linear layer seeds a
    /// detached `ArraysCache` with the two zeros, so the per-layer zero-fills
    /// stay outside the tape, and full-attention layers run `cache = None`
    /// (value-identical to the fresh KVCache the eager path allocates per
    /// decide). `shapeless = false`: the prompt length keys the inner
    /// compile cache, so each distinct T traces once (~5-15 ms) and replays
    /// thereafter.
    ///
    /// Returns `Ok(None)` when the compiled path is latched off (a previous
    /// trace/replay failed), this prompt length exceeds the tape cap, or the
    /// FFI invoke declines — the caller falls back to the eager layer loop.
    /// Builder errors also latch the model off: a trace failure is
    /// structural and the failed trace keeps its registry entry.
    fn decide_backbone_compiled(&mut self, ids: &MxArray) -> Result<Option<MxArray>> {
        if self.clef_compiled_decide_disabled
            || std::env::var_os("MLX_CLEF_NO_COMPILED").is_some()
            || (crate::accelerator::cuda_ops_available()
                && std::env::var_os("MLX_CLEF_FORCE_COMPILED").is_none())
        {
            return Ok(None);
        }
        let prompt_len = ids.shape_at(1)?;
        if self.clef_compiled_decide_shapes.len() >= CLEF_COMPILED_DECIDE_MAX_TAPES
            && !self.clef_compiled_decide_shapes.contains(&prompt_len)
        {
            return Ok(None);
        }
        self.clef_compiled_decide_shapes.insert(prompt_len);
        let model_id = self.model_id;
        let conv_zero = MxArray::zeros(
            &[
                1,
                (self.config.linear_conv_kernel_dim - 1) as i64,
                self.config.linear_conv_dim() as i64,
            ],
            Some(crate::array::DType::BFloat16),
        )?;
        let state_zero = MxArray::zeros(
            &[
                1,
                self.config.linear_num_value_heads as i64,
                self.config.linear_value_head_dim as i64,
                self.config.linear_key_head_dim as i64,
            ],
            Some(crate::array::DType::Float32),
        )?;
        MxArray::eval_arrays(&[&conv_zero, &state_zero])?;

        // The embedding lookup runs OUTSIDE the tape: on packed (GGUF)
        // checkpoints its gather+dequantize chain replays badly inside the
        // compiled graph (measured +45ms/replay on the affine Q8_0 table),
        // while eagerly it is sub-ms. The hidden row block becomes a graph
        // input instead of the token ids.
        let mut hidden_in = self.embedding.forward(ids)?;
        if hidden_in.dtype()? != crate::array::DType::BFloat16 {
            hidden_in = hidden_in.astype(crate::array::DType::BFloat16)?;
        }

        let layers = &mut self.layers;
        let final_norm = &self.final_norm;
        let mut builder = move |graph_inputs: &[MxArray]| -> Result<Vec<MxArray>> {
            let mut hidden = graph_inputs[0].clone();
            for layer in layers.iter_mut() {
                let mut cache_slot = if layer.is_linear() {
                    let mut detached = crate::models::qwen3_5::arrays_cache::ArraysCache::new(2);
                    detached.set(0, graph_inputs[1].clone())?;
                    detached.set(1, graph_inputs[2].clone())?;
                    Some(Qwen3_5LayerCache::Linear(detached))
                } else {
                    None
                };
                hidden = layer.forward(&hidden, None, cache_slot.as_mut(), None, true)?;
            }
            Ok(vec![final_norm.forward(&hidden)?])
        };

        let fn_id = COMPILED_DECIDE_TAG | ((model_id & 0x00FF_FFFF) << 8);
        match crate::compiled_graph::invoke_compiled_graph(
            fn_id,
            &[&hidden_in, &conv_zero, &state_zero],
            1,
            false,
            &mut builder,
        ) {
            Ok(Some(mut outputs)) => Ok(Some(outputs.remove(0))),
            Ok(None) => Ok(None),
            Err(e) => {
                eprintln!("[clef] compiled backbone failed, latching eager: {e}");
                self.clef_compiled_decide_disabled = true;
                Ok(None)
            }
        }
    }

    /// Return (creating and evaluating once) the detached zero `(conv_state,
    /// recurrent_state)` pair for stateless CLEF GDN layers on CUDA.
    ///
    /// Safe to share across layers and across `decide_clef` calls: every GDN
    /// kernel treats `conv_state` and `recurrent_state` as read-only when no
    /// slot-2 `state_dst` is provided (`ArraysCache::new(2)`), and keeping a
    /// live reference on `self` prevents MLX buffer donation.
    fn cached_clef_cuda_gdn_zeros(
        &mut self,
        conv_dtype: crate::array::DType,
    ) -> Result<(MxArray, MxArray)> {
        if let Some((cached_dtype, conv_zero, state_zero)) = &self.clef_cuda_gdn_zeros
            && *cached_dtype == conv_dtype
        {
            return Ok((conv_zero.clone(), state_zero.clone()));
        }
        let conv_zero = MxArray::zeros(
            &[
                1,
                (self.config.linear_conv_kernel_dim - 1) as i64,
                self.config.linear_conv_dim() as i64,
            ],
            Some(conv_dtype),
        )?;
        let state_zero = MxArray::zeros(
            &[
                1,
                self.config.linear_num_value_heads as i64,
                self.config.linear_value_head_dim as i64,
                self.config.linear_key_head_dim as i64,
            ],
            Some(crate::array::DType::Float32),
        )?;
        MxArray::eval_arrays(&[&conv_zero, &state_zero])?;
        self.clef_cuda_gdn_zeros = Some((conv_dtype, conv_zero.clone(), state_zero.clone()));
        Ok((conv_zero, state_zero))
    }

    pub(crate) fn decide_clef(
        &mut self,
        request: &crate::models::clef::encoding::Request,
        cancelled: &AtomicBool,
    ) -> Result<String> {
        use crate::models::clef::{check_cancel, encoding};
        let timing = std::env::var_os("CLEF_DEBUG_TIMING").is_some();
        let phase_start = std::time::Instant::now();
        check_cancel(cancelled)?;
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::from_reason("CLEF tokenizer is missing"))?;
        let record = encoding::encode(
            request,
            |frags| tokenizer.encode_batch_sync(frags, Some(false)),
            16384.min(self.config.max_position_embeddings as usize),
        )?;
        if timing {
            eprintln!(
                "[clef] encode: {:?} ({} tokens)",
                phase_start.elapsed(),
                record.input_ids.len()
            );
        }
        // One unpadded sequence; all recurrent and attention state belongs to
        // this request. Nothing can be reused by the next decision, even on error.
        let ids = MxArray::from_uint32(&record.input_ids, &[1, record.input_ids.len() as i64])?;
        // Inference stream, matching the chat prefill's StreamContext. The
        // compiled graph keys on the default stream — it must be active
        // before the first invoke traces.
        let _stream_ctx = crate::stream::StreamContext::new(crate::stream::Stream::generation());
        let _graphs_guard = crate::accelerator::CudaGraphsGuard::disable_for_prefill();
        // The compiled replay cannot check the flag between layers (the
        // whole backbone is one tape), so gate the one point we still
        // control before entering it.
        check_cancel(cancelled)?;
        let mut compiled_backbone = false;
        let hidden = match self.decide_backbone_compiled(&ids)? {
            Some(hidden) => {
                compiled_backbone = true;
                hidden
            }
            None => {
                let is_cuda = crate::accelerator::cuda_ops_available();
                let mut hidden = self.embedding.forward(&ids)?;
                // A packed affine (GGUF) embedding dequantizes to f16; the
                // first bf16 norm would promote the whole residual stream to
                // f32 and route every affine QMM to its tf32-rate kernel.
                // Pin the bf16 activation contract the dense checkpoint
                // computes in; the clef affine sidecars are also loaded bf16
                // (persistence) so the bf16 nax kernels serve the prefill.
                if hidden.dtype()? != crate::array::DType::BFloat16 {
                    hidden = hidden.astype(crate::array::DType::BFloat16)?;
                }
                // eval() drains the GPU pipeline synchronously, so chunked
                // evals serialize each 4-layer block behind a full drain
                // plus the next block's CPU graph build while the GPU idles
                // — measured ~x1.4-1.8 slower than a single eval at decide
                // sizes. Sync every four layers only for long prompts, where
                // an unevaluated whole-backbone graph would hold tens of GB
                // of lazy intermediates; the final sync happens once below
                // after `final_norm`.
                let layer_count = self.layers.len();
                let long_prompt = ids.shape_at(1)? > 4096;
                if is_cuda {
                    use super::super::decoder_layer::LayerResidual;
                    let compute_dtype = hidden.dtype()?;
                    let cuda_gdn_zeros = if self.layers.iter().any(DecoderLayer::is_linear) {
                        Some(self.cached_clef_cuda_gdn_zeros(compute_dtype)?)
                    } else {
                        None
                    };
                    let mut state = LayerResidual::Hidden(hidden);
                    for (i, layer) in self.layers.iter_mut().enumerate() {
                        check_cancel(cancelled)?;
                        let layer_start = timing.then(std::time::Instant::now);
                        let mut cuda_cache_slot = if layer.is_linear()
                            && let Some((conv_zero, state_zero)) = &cuda_gdn_zeros
                        {
                            let mut detached =
                                crate::models::qwen3_5::arrays_cache::ArraysCache::new(2);
                            detached.set(0, conv_zero.clone())?;
                            detached.set(1, state_zero.clone())?;
                            Some(Qwen3_5LayerCache::Linear(detached))
                        } else {
                            None
                        };
                        // Fuse previous layer's MLP residual add into this layer's
                        // `input_layernorm` via `FusedAddRmsNormCuda`, deferring
                        // this layer's MLP residual add to the next layer (or
                        // `final_norm`).
                        let (_, next_state) = layer.forward_inner_with_tape_pending(
                            state,
                            None,
                            cuda_cache_slot.as_mut(),
                            None,
                            true,
                            None,
                            None,
                        )?;
                        state = next_state;
                        if long_prompt && (i + 1) % 4 == 0 && i + 1 < layer_count {
                            match &state {
                                LayerResidual::Hidden(h) => MxArray::eval_arrays(&[h])?,
                                LayerResidual::Pending { h, delta } => {
                                    MxArray::eval_arrays(&[h, delta])?;
                                }
                            }
                        }
                        if let Some(t) = layer_start {
                            eprintln!(
                                "[clef] layer {i} ({}) build+eval: {:?}",
                                if layer.is_linear() { "gdn" } else { "full" },
                                t.elapsed()
                            );
                        }
                    }
                    match state {
                        LayerResidual::Hidden(h) => self.final_norm.forward(&h)?,
                        LayerResidual::Pending { h, delta } => {
                            DecoderLayer::add_residual_norm(&self.final_norm, &h, &delta)?.1
                        }
                    }
                } else {
                    let mut caches = fresh_dense_layer_caches(&self.config);
                    for (i, layer) in self.layers.iter_mut().enumerate() {
                        check_cancel(cancelled)?;
                        let layer_start = timing.then(std::time::Instant::now);
                        hidden = layer.forward(&hidden, None, Some(&mut caches[i]), None, true)?;
                        if long_prompt && (i + 1) % 4 == 0 && i + 1 < layer_count {
                            MxArray::eval_arrays(&[&hidden])?;
                        }
                        if let Some(t) = layer_start {
                            eprintln!(
                                "[clef] layer {i} ({}) build+eval: {:?}",
                                if layer.is_linear() { "gdn" } else { "full" },
                                t.elapsed()
                            );
                        }
                    }
                    self.final_norm.forward(&hidden)?
                }
            }
        };
        check_cancel(cancelled)?;
        MxArray::eval_arrays(&[&hidden])?;
        if timing {
            eprintln!(
                "[clef] backbone: {:?} total ({})",
                phase_start.elapsed(),
                if compiled_backbone {
                    "compiled"
                } else {
                    "eager"
                }
            );
        }
        // The joint head gathers only option-token rows of the output table;
        // on a packed (GGUF-imported) lm_head `take_dequantized_rows`
        // dequantizes just those rows instead of the whole `[vocab, hidden]`
        // table per request. Fetched after the backbone: the compiled path
        // needs &mut self, so these borrows cannot outlive it.
        let head = self
            .clef_head
            .as_ref()
            .ok_or_else(|| Error::from_reason("CLEF head is not loaded"))?;
        let output = self
            .lm_head
            .as_ref()
            .ok_or_else(|| Error::from_reason("CLEF output embeddings are missing"))?;
        let head_start = std::time::Instant::now();
        let probabilities = head.forward(&hidden, &record, output)?;
        if timing {
            eprintln!("[clef] head: {:?}", head_start.elapsed());
        }
        // Per-decide clear_cache was a 4-6ms GPU sync + pool drain that only
        // released freed transients: layer caches are already rebuilt per
        // decide and clef registers a CacheLimitCoordinator cap that
        // auto-evicts the Metal pool. Keep a size gate for hosts where the
        // coordinator cap is loose.
        let cc_start = std::time::Instant::now();
        if crate::accelerator::cuda_ops_available() {
            let cache_bytes = crate::array::get_cache_memory();
            let caps = crate::accelerator::caps();
            let should_clear = if caps.is_unified_memory && caps.total_device_bytes > 0 {
                let active_plus_cache = crate::array::get_active_memory() + cache_bytes;
                let threshold = (caps.total_device_bytes.saturating_mul(3) / 4) as f64;
                active_plus_cache > threshold
            } else {
                cache_bytes > CLEF_CLEAR_CACHE_THRESHOLD_BYTES as f64
            };
            if should_clear {
                crate::array::clear_cache();
                if timing {
                    eprintln!(
                        "[clef] clear_cache: {:?} (pool {cache_bytes:.0}B > threshold)",
                        cc_start.elapsed()
                    );
                }
            }
        } else {
            let cache_bytes = timing.then(crate::array::get_cache_memory);
            let freed = crate::array::trim_cache_if_above(
                CLEF_CLEAR_CACHE_THRESHOLD_BYTES,
                CLEF_CLEAR_CACHE_THRESHOLD_BYTES / 2,
            );
            if freed > 0
                && let Some(cache_bytes) = cache_bytes
            {
                eprintln!(
                    "[clef] trim_cache: {:?} (freed {freed}B, pool {cache_bytes:.0}B > threshold)",
                    cc_start.elapsed()
                );
            }
        }
        check_cancel(cancelled)?;
        encoding::response(&record, probabilities)
    }

    /// Flat forward from pre-computed `inputs_embeds` `[B, T, hidden]` through
    /// all decoder layers and `final_norm`, updating `caches` in place, with
    /// cross-layer `AddRMSNorm` fusion across all layers and into `final_norm`.
    ///
    /// Returns post-`final_norm` hidden states `[B, T, hidden]` so callers like
    /// `fish_atd` (8-token tied-embedding projection) or `fish_omni` can avoid
    /// projecting unused vocab logits.
    pub(crate) fn forward_embeds_hidden_flat(
        &mut self,
        inputs_embeds: &MxArray,
        caches: &mut [Qwen3_5LayerCache],
        mask: Option<&MxArray>,
        position_ids: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_embeds_hidden_flat_ex(inputs_embeds, caches, mask, position_ids, true, false)
    }

    /// Extended flat forward from pre-computed `inputs_embeds` `[B, T, hidden]`
    /// with cross-layer `AddRMSNorm` fusion, optional `final_norm` skip for
    /// non-final prefill chunks, and final-`FullAttention`-layer pruning when
    /// `last_token_only` or `!apply_final_norm`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_embeds_hidden_flat_ex(
        &mut self,
        inputs_embeds: &MxArray,
        caches: &mut [Qwen3_5LayerCache],
        mask: Option<&MxArray>,
        position_ids: Option<&MxArray>,
        apply_final_norm: bool,
        last_token_only: bool,
    ) -> Result<MxArray> {
        self.forward_embeds_hidden_flat_core(
            inputs_embeds,
            caches,
            mask,
            position_ids,
            apply_final_norm,
            last_token_only,
            None,
            None,
        )
    }

    /// Whether this model's caches and linear-attention layers satisfy
    /// `mlx_gdn_fused_step_deferred_cuda`'s contract for flat verify windows
    /// up to `max_verify_rows` tokens (`1..=16`).
    pub(crate) fn is_cuda_deferred_gdn_eligible(&self, max_verify_rows: usize) -> bool {
        crate::accelerator::cuda_ops_available()
            && (1..=16).contains(&max_verify_rows)
            && self.config.linear_key_head_dim == 128
            && self.config.linear_value_head_dim == 128
            && self.config.linear_num_key_heads > 0
            && self.config.linear_num_value_heads > 0
            && self.config.linear_num_value_heads % self.config.linear_num_key_heads == 0
            && self.caches.as_deref().is_some_and(|caches| {
                caches.len() == self.layers.len()
                    && caches.iter().all(|c| match c {
                        Qwen3_5LayerCache::FullAttention(_) => true,
                        Qwen3_5LayerCache::Linear(arrays) => {
                            arrays.get(0).and_then(|a| a.dtype().ok())
                                == Some(crate::array::DType::BFloat16)
                                && arrays.get(1).and_then(|a| a.dtype().ok())
                                    == Some(crate::array::DType::Float32)
                        }
                    })
            })
            && self.layers.iter().all(|layer| match &layer.attn {
                super::super::decoder_layer::AttentionType::Full(_) => true,
                super::super::decoder_layer::AttentionType::Linear(gdn) => {
                    gdn.is_cuda_deferred_eligible()
                }
            })
    }

    /// Flat forward from pre-computed `inputs_embeds` `[B, T, hidden]` that
    /// records a per-layer `GdnLayerTape` for every linear-attention layer
    /// (used by flat inline MTP verification + rollback replay) while keeping
    /// cross-layer `AddRMSNorm` fusion intact.
    ///
    /// When `cuda_pending` is `Some`, each linear layer folds `pending[index]`
    /// into `caches[index][1]` in registers via `mlx_gdn_fused_step_deferred_cuda`,
    /// leaves `caches[index][1]` at `S_folded`, and clears `pending[index]`
    /// immediately afterward so `caches[i][1] + pending[i]` stays exact at
    /// every layer boundary.
    pub(crate) fn forward_embeds_hidden_flat_with_tape(
        &mut self,
        inputs_embeds: &MxArray,
        caches: &mut [Qwen3_5LayerCache],
        tape_out: &mut Vec<Option<super::super::gated_delta_net::GdnLayerTape>>,
        cuda_pending: Option<&mut [Option<super::super::layer_cache::CudaPendingGdn>]>,
    ) -> Result<MxArray> {
        self.forward_embeds_hidden_flat_core(
            inputs_embeds,
            caches,
            None,
            None,
            true,
            false,
            Some(tape_out),
            cuda_pending,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_hidden_flat_core(
        &mut self,
        inputs_embeds: &MxArray,
        caches: &mut [Qwen3_5LayerCache],
        mask: Option<&MxArray>,
        position_ids: Option<&MxArray>,
        apply_final_norm: bool,
        last_token_only: bool,
        mut tape_out: Option<&mut Vec<Option<super::super::gated_delta_net::GdnLayerTape>>>,
        mut cuda_pending: Option<&mut [Option<super::super::layer_cache::CudaPendingGdn>]>,
    ) -> Result<MxArray> {
        use super::super::decoder_layer::LayerResidual;

        if caches.len() != self.layers.len() {
            return Err(Error::from_reason(format!(
                "forward_embeds_hidden_flat: caches len {} != layers len {}",
                caches.len(),
                self.layers.len(),
            )));
        }
        if let Some(pending) = cuda_pending.as_deref()
            && pending.len() != self.layers.len()
        {
            return Err(Error::from_reason(format!(
                "forward_embeds_hidden_flat: cuda_pending len {} != layers len {}",
                pending.len(),
                self.layers.len(),
            )));
        }
        let seq_len = inputs_embeds.shape_at(1)?;
        if seq_len <= 0 {
            return Err(Error::from_reason(
                "forward_embeds_hidden_flat: inputs_embeds requires seq_len >= 1",
            ));
        }

        let num_layers = self.layers.len();
        let last_layer_idx = num_layers.saturating_sub(1);
        let can_prune_final_layer = tape_out.is_none()
            && cuda_pending.is_none()
            && mask.is_none()
            && position_ids.is_none()
            && (!apply_final_norm || last_token_only)
            && seq_len > 1;

        if let Some(tape) = tape_out.as_deref_mut() {
            tape.clear();
            tape.resize_with(num_layers, || None);
        }

        let mut state = LayerResidual::Hidden(inputs_embeds.clone());
        for index in 0..num_layers {
            if can_prune_final_layer
                && index == last_layer_idx
                && let Some((_, next_state)) = self.layers[index]
                    .forward_final_prefill_pruned_pending(
                        &state,
                        Some(&mut caches[index]),
                        last_token_only,
                    )?
            {
                state = next_state;
                continue;
            }
            let layer_deferred = cuda_pending
                .as_deref()
                .map(|pending| pending[index].as_ref());
            let (_, next_state) = if let Some(tape) = tape_out.as_deref_mut() {
                let mut slot = None;
                let res = self.layers[index].forward_inner_with_tape_pending(
                    state,
                    mask,
                    Some(&mut caches[index]),
                    position_ids,
                    true,
                    Some(&mut slot),
                    layer_deferred,
                )?;
                tape[index] = slot;
                res
            } else {
                self.layers[index].forward_inner_with_tape_pending(
                    state,
                    mask,
                    Some(&mut caches[index]),
                    position_ids,
                    true,
                    None,
                    layer_deferred,
                )?
            };
            if let Some(pending) = cuda_pending.as_deref_mut() {
                pending[index] = None;
            }
            state = next_state;
        }

        if !apply_final_norm {
            return state.into_hidden();
        }
        if last_token_only {
            match state {
                LayerResidual::Hidden(hidden) => {
                    let rows = hidden.shape_at(1)?;
                    let last = if rows == 1 {
                        hidden
                    } else {
                        hidden.slice_axis(1, rows - 1, rows)?
                    };
                    self.final_norm.forward(&last)
                }
                LayerResidual::Pending { h, delta } => {
                    let rows = h.shape_at(1)?;
                    let (h_last, delta_last) = if rows == 1 {
                        (h, delta)
                    } else {
                        (
                            h.slice_axis(1, rows - 1, rows)?,
                            delta.slice_axis(1, rows - 1, rows)?,
                        )
                    };
                    Ok(DecoderLayer::add_residual_norm(&self.final_norm, &h_last, &delta_last)?.1)
                }
            }
        } else {
            match state {
                LayerResidual::Hidden(hidden) => self.final_norm.forward(&hidden),
                LayerResidual::Pending { h, delta } => {
                    Ok(DecoderLayer::add_residual_norm(&self.final_norm, &h, &delta)?.1)
                }
            }
        }
    }

    /// Project post-`final_norm` hidden states `[B, T, hidden]` to vocab logits,
    /// honoring tied embeddings when `lm_head` is `None`.
    pub(crate) fn project_logits_flat(&self, hidden: &MxArray) -> Result<MxArray> {
        project_logits_from_hidden(hidden, &self.lm_head, &self.embedding)
    }
}
