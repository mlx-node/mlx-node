use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::cache::DFlash2ContextCache;
use super::layers::{DraftLayerOutput, DraftResidual};
use super::selector::SelectorPath;
use super::spanned_head::{
    DraftAf4G64CacheEntry, ResolvedDraftHead, SpannedDraftHeads, SpannedVocabLayout,
};
use super::{DFlash2Model, EmbeddedLmHead};
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::LinearProj;
use crate::nn::Embedding;

const COMPILED_DRAFT_TAG: u64 = 0xDFA2_0000_0000_0000;
const COMPILED_DRAFT_BATCHED_TAG: u64 = 0xDFA3_0000_0000_0000;
/// Bit 15 in non-embedded `COMPILED_DRAFT_TAG` graph IDs: distinguishes
/// attention key views that exceed Metal NAX draft attention's 2,112-row
/// contract (`mlx_dflash2_attention.cpp::supported`) from `<= 2112`-row views
/// so a pre-wrap NAX tape is never replayed on a ring exceeding the NAX cap.
const COMPILED_OVER_NAX_BIT: u64 = 1u64 << 15;
/// Erase mask covering `COMPILED_DRAFT_BATCHED_TAG` (bits 48..64) and the
/// 21-bit model id (bits 27..48), leaving bits 0..27 for `(n_lanes, nax_bitmask,
/// mask_bitmask, rows)`.
const COMPILED_DRAFT_BATCHED_ERASE_MASK: u64 = 0xffff_ffff_f800_0000;
/// Upper bound on attention key rows admitted by Metal NAX draft attention
/// (`crates/mlx-sys/src/metal/mlx_dflash2_attention.cpp::supported`).
/// Covers the production `2048 + 8 + DRAFT_RING_GUARD_SLOTS (16) = 2072` ring
/// plus 8 appended query rows (`2080`) with headroom so wrapped long-context
/// sessions stay on Metal NAX without falling back to generic SDPA.
const METAL_DRAFT_NAX_MAX_KEY_ROWS: i64 = 2112;
static NEXT_COMPILED_DRAFT: AtomicU64 = AtomicU64::new(1);

#[inline]
fn compiled_body_fn_id(model_id: u64, has_mask: bool, over_nax_limit: bool, rows: i64) -> u64 {
    const COMPILED_BODY_BITS: u64 = (1u64 << 10) | (1u64 << 8);
    COMPILED_DRAFT_TAG
        | ((model_id & 0xffff_ffff) << 16)
        | (if over_nax_limit {
            COMPILED_OVER_NAX_BIT
        } else {
            0
        })
        | COMPILED_BODY_BITS
        | ((has_mask as u64) << 9)
        | ((rows - 1) as u64 & 0xff)
}

#[inline]
fn compiled_batched_fn_id(
    model_id: u64,
    n_lanes: usize,
    mask_bitmask: u8,
    nax_bitmask: u8,
    rows: i64,
) -> u64 {
    COMPILED_DRAFT_BATCHED_TAG
        | ((model_id & 0x001f_ffff) << 27)
        | (((n_lanes - 1) as u64 & 0x7) << 24)
        | (u64::from(nax_bitmask) << 16)
        | (u64::from(mask_bitmask) << 8)
        | ((rows - 1) as u64 & 0xff)
}

pub(super) struct CompiledDraft {
    id: u64,
    pub(super) disabled: AtomicBool,
    pub(super) prepared: AtomicBool,
    pub(super) spanned_heads: Mutex<Option<Arc<SpannedDraftHeads>>>,
    pub(super) draft_af4g64: Mutex<Option<DraftAf4G64CacheEntry>>,
    /// Per-instance kill-switch disabling the optional draft-only `af4g64`
    /// `lm_head` after startup KV-budget eviction so runtime proposals keep
    /// using the exact target `lm_head` instead of reallocating ~247 MiB.
    pub(super) draft_af4g64_disabled: AtomicBool,
    /// Resident bytes of the currently accounted draft-only `af4g64` `lm_head`
    /// already folded into `DFlash2Model::weight_bytes`, preventing double-counting
    /// if `prebuild_draft_af4g64_head` is called repeatedly or after invalidation.
    pub(super) draft_af4g64_accounted_bytes: AtomicU64,
    /// Opt-in flag enabling draft-only `af4g64` / `a4g64@t64` `lm_head` and
    /// zero-RAM spanned Q8_0 fallback on Metal (used by `qwen4_exp` Flash Next;
    /// stays `false` for `qwen3_5` / `qwen3_5_moe` so their Metal path is untouched).
    pub(super) draft_af4g64_opt_in: bool,
    /// Optional spanned vocabulary layout override (e.g. Splash's
    /// `[0..148_288) U [248_000..248_320)` for `qwen4_exp` Flash Next).
    pub(super) spanned_layout_override: Option<SpannedVocabLayout>,
    /// When `true`, check Splash's 64-token sliding window (`SPANNED_VOCAB_WINDOW`)
    /// over `token_history` + `anchor` rather than permanently latching `wide_vocab`.
    pub(super) spanned_sliding_window: bool,
    #[cfg(test)]
    pub(super) traces: AtomicU64,
}

impl Default for CompiledDraft {
    fn default() -> Self {
        Self {
            id: NEXT_COMPILED_DRAFT.fetch_add(1, Ordering::Relaxed),
            disabled: AtomicBool::new(false),
            prepared: AtomicBool::new(false),
            spanned_heads: Mutex::new(None),
            draft_af4g64: Mutex::new(None),
            draft_af4g64_disabled: AtomicBool::new(false),
            draft_af4g64_accounted_bytes: AtomicU64::new(0),
            draft_af4g64_opt_in: false,
            spanned_layout_override: None,
            spanned_sliding_window: false,
            #[cfg(test)]
            traces: AtomicU64::new(0),
        }
    }
}

impl Drop for CompiledDraft {
    fn drop(&mut self) {
        crate::compiled_graph::erase_compiled_graphs_matching(
            0xffff_ffff_ffff_0000,
            COMPILED_DRAFT_TAG | ((self.id & 0xffff_ffff) << 16),
        );
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_BATCHED_ERASE_MASK,
            COMPILED_DRAFT_BATCHED_TAG | ((self.id & 0x001f_ffff) << 27),
        );
    }
}

/// Power-of-2 bucketed KV context length (`[256, 512, 1024, ..., slots]`) for
/// CUDA compiled draft graphs so linear-window KV slices and masks keep fixed
/// shapes across decode cycles (100% CUDA Graph `graph_cache_` hits instead of
/// per-cycle re-instantiation, and seamlessly matching wrapped `Ring` mode's
/// `[0, slots + rows)` shape at the top bucket).
///
/// Leaves `slots < 256` unbucketed so small synthetic unit tests
/// (`sliding_window = 8 / 64`) remain bit-identical to eager.
fn bucketed_ctx_len_for_cuda(
    start: i64,
    end: i64,
    slots: i64,
    rows: i64,
    capacity: i64,
) -> Option<i64> {
    if slots < 256 || start < 0 || end <= start || end > slots {
        return None;
    }
    let mut bucket = 256i64;
    while bucket < end && bucket < slots {
        bucket = bucket.saturating_mul(2);
    }
    let bucket = bucket.min(slots);
    (bucket + rows <= capacity).then_some(bucket)
}

fn cuda_bucketed_ctx_len(
    start: i64,
    end: i64,
    slots: i64,
    rows: i64,
    capacity: i64,
) -> Option<i64> {
    if !crate::accelerator::cuda_ops_available() {
        return None;
    }
    bucketed_ctx_len_for_cuda(start, end, slots, rows, capacity)
}

/// Build the `[1, 1, rows, bucket_ctx + rows]` boolean attention mask for an
/// unwrapped linear draft window bucketed to `[0, bucket_ctx + rows)`:
/// - Context slots `[0, bucket_ctx)`: live rows `[start, end)` sit at physical
///   slots `start..end` (since `!wrapped() => end <= slots => p % slots == p`),
///   visible iff `query - k < window`; evicted `[0, start)` and unused gap
///   `[end, bucket_ctx)` are masked out (`false`).
/// - Tail proposal slots `[bucket_ctx, bucket_ctx + rows)`: written in place
///   by `store_window_tail`, at logical positions `end + j`, visible iff
///   `query - (end + j) < window`.
fn build_bucketed_linear_mask(
    query_base: i64,
    rows: i64,
    start: i64,
    end: i64,
    bucket_ctx: i64,
    window: i64,
    is_causal: bool,
) -> Result<MxArray> {
    let key_len = bucket_ctx + rows;
    let mut visible = vec![false; (rows * key_len) as usize];
    for r in 0..rows {
        let query = query_base + r;
        let row_off = (r * key_len) as usize;
        let hi = if is_causal {
            end.min(query + 1).max(0)
        } else {
            end
        };
        let lo = start.max(query - window + 1).clamp(0, hi);
        if lo < hi {
            visible[row_off + lo as usize..row_off + hi as usize].fill(true);
        }
        let t_lo = (query - end - window + 1).clamp(0, rows);
        let t_hi = if is_causal {
            (query - end + 1).clamp(0, rows)
        } else {
            rows
        };
        if t_lo < t_hi {
            visible[row_off + (bucket_ctx + t_lo) as usize..row_off + (bucket_ctx + t_hi) as usize]
                .fill(true);
        }
    }
    MxArray::from_bool(&visible, &[1, 1, rows, key_len])
}

impl DFlash2Model {
    /// Target weight replacement must also release draft tapes, which capture
    /// that target's embedding and output head as immutable constants.
    pub(crate) fn invalidate_compiled(&self) {
        crate::compiled_graph::erase_compiled_graphs_matching(
            0xffff_ffff_ffff_0000,
            COMPILED_DRAFT_TAG | ((self.compiled.id & 0xffff_ffff) << 16),
        );
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_BATCHED_ERASE_MASK,
            COMPILED_DRAFT_BATCHED_TAG | ((self.compiled.id & 0x001f_ffff) << 27),
        );
        self.compiled.prepared.store(false, Ordering::Relaxed);
        if let Ok(mut guard) = self.compiled.spanned_heads.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.compiled.draft_af4g64.lock() {
            *guard = None;
        }
    }

    /// True when every transformer body weight captured by
    /// [`Self::forward_embedded_compiled_batched`] is already materialized
    /// (O(1) host metadata checks, zero GPU evals or syncs).
    pub(super) fn body_weights_materialized(&self) -> bool {
        fn arr_ready(arr: &MxArray) -> bool {
            unsafe { sys::mlx_array_is_available(arr.as_raw_ptr()) }
        }
        fn proj_ready(proj: &LinearProj) -> bool {
            match proj {
                LinearProj::Quantized(q) => {
                    arr_ready(q.get_weight())
                        && arr_ready(q.get_scales())
                        && q.get_biases().is_none_or(arr_ready)
                }
                LinearProj::Standard(lin) => {
                    arr_ready(&lin.get_weight()) && lin.get_bias().as_ref().is_none_or(arr_ready)
                }
            }
        }
        if !arr_ready(self.norm.weight()) {
            return false;
        }
        for layer in &self.layers {
            let attn = &layer.attention;
            let attn_projs_ready = match attn.qkv_proj.as_ref() {
                Some(qkv) => proj_ready(qkv),
                None => {
                    proj_ready(&attn.q_proj) && proj_ready(&attn.k_proj) && proj_ready(&attn.v_proj)
                }
            };
            let mlp_projs_ready = match layer.mlp.gate_up.as_ref() {
                Some((gu, _)) => proj_ready(gu),
                None => proj_ready(&layer.mlp.gate_proj) && proj_ready(&layer.mlp.up_proj),
            };
            if !arr_ready(layer.input_norm.weight())
                || !arr_ready(layer.post_attention_norm.weight())
                || !arr_ready(&layer.attention_conv.base_kernel)
                || !proj_ready(&layer.attention_conv.kernel_projection)
                || !arr_ready(&layer.mlp_conv.base_kernel)
                || !proj_ready(&layer.mlp_conv.kernel_projection)
                || !attn_projs_ready
                || !arr_ready(attn.q_norm.weight())
                || !arr_ready(attn.k_norm.weight())
                || !proj_ready(&attn.o_proj)
                || !mlp_projs_ready
                || !proj_ready(&layer.mlp.down_proj)
            {
                return false;
            }
        }
        true
    }

    /// Append optional `(mask, broadcast_mask)` and per-layer
    /// `[keys, values, keys_view, values_view]` inputs for a compiled draft call.
    /// Returns `Ok(Some((has_mask, over_nax_limit, windows_at)))` or `Ok(None)`
    /// when the context must fall back to the eager path.
    fn prepare_compiled_window_inputs(
        &self,
        context: &mut DFlash2ContextCache,
        rows: i64,
        inputs: &mut Vec<MxArray>,
    ) -> Result<Option<(bool, bool, usize)>> {
        let (start, end, ring_slots) = (
            context.layers[0].start,
            context.layers[0].end,
            context.layers[0].slots(),
        );
        // An empty window has no full buffer owner; keep the eager path.
        if start == end
            || context
                .layers
                .iter()
                .any(|w| (w.start, w.end, w.slots()) != (start, end, ring_slots))
        {
            return Ok(None);
        }
        let window_size = self.config.sliding_window as i64;
        let mut min_cap = i64::MAX;
        for window in &context.layers {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Ok(None);
            };
            if keys.dtype()? != DType::BFloat16
                || values.dtype()? != DType::BFloat16
                || keys.shape_at(0)? != 1
            {
                return Ok(None);
            }
            let k_cap = keys.shape_at(2)?;
            if values.shape_at(2)? != k_cap {
                return Ok(None);
            }
            min_cap = min_cap.min(k_cap);
        }

        let bucket_ctx = if !context.layers[0].wrapped() {
            cuda_bucketed_ctx_len(start, end, ring_slots, rows, min_cap)
        } else {
            None
        };

        let mask = if let Some(bctx) = bucket_ctx {
            Some(build_bucketed_linear_mask(
                i64::from(context.logical_len),
                rows,
                start,
                end,
                bctx,
                window_size,
                self.config.is_causal,
            )?)
        } else {
            context.layers[0].block_mask(
                &mut context.mask_memo,
                context.logical_len,
                rows,
                window_size,
                self.config.is_causal,
            )?
        };
        let has_mask = mask.is_some();
        if let Some(mask) = mask {
            let heads = self.layers[0].attention.num_heads;
            if self
                .layers
                .iter()
                .any(|layer| layer.attention.num_heads != heads)
            {
                return Ok(None);
            }
            let broadcast_mask = mask.broadcast_to(&[1, heads, rows, mask.shape_at(3)?])?;
            inputs.extend([mask, broadcast_mask]);
        }
        let windows_at = inputs.len();
        let mut over_nax_limit = false;
        for window in &context.layers {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Ok(None);
            };
            let (from, to) = if let Some(bctx) = bucket_ctx {
                (0, bctx + rows)
            } else {
                let Some(range) = window.block_range(rows)? else {
                    return Ok(None);
                };
                range
            };
            over_nax_limit |= (to - from) > METAL_DRAFT_NAX_MAX_KEY_ROWS;
            inputs.extend([
                keys.clone(),
                values.clone(),
                keys.slice_axis(2, from, to)?,
                values.slice_axis(2, from, to)?,
            ]);
        }
        Ok(Some((has_mask, over_nax_limit, windows_at)))
    }

    /// Compile the complete greedy proposal, including the target head and
    /// selector. Position, anchor, mask, window views and their full owners
    /// are inputs. The only host-dependent branches are model constants and
    /// proposal width/mask/confidence modes encoded in the function id.
    pub(super) fn propose_compiled(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        draft_head: Option<&ResolvedDraftHead>,
        context: &mut DFlash2ContextCache,
        block: &MxArray,
        with_confidence: bool,
    ) -> Result<Option<(MxArray, Option<MxArray>)>> {
        if self.compiled.disabled.load(Ordering::Relaxed)
            || unsafe { sys::mlx_default_device() } != 1
            || self.selector.top_k > 64
            || self.layers.is_empty()
            || context.layers.len() != self.layers.len()
        {
            return Ok(None);
        }
        let rows = block.shape_at(1)?;
        if !(2..=256).contains(&rows) || block.shape_at(0)? != 1 {
            return Ok(None);
        }
        let mut inputs = vec![
            block.clone(),
            MxArray::from_int32(&[context.logical_len], &[1])?,
        ];
        let Some((has_mask, over_nax_limit, windows_at)) =
            self.prepare_compiled_window_inputs(context, rows, &mut inputs)?
        else {
            return Ok(None);
        };
        let spanned_layout = draft_head.and_then(ResolvedDraftHead::spanned_layout);
        let is_spanned = spanned_layout.is_some();
        let fn_id = COMPILED_DRAFT_TAG
            | ((self.compiled.id & 0xffff_ffff) << 16)
            | (if over_nax_limit {
                COMPILED_OVER_NAX_BIT
            } else {
                0
            })
            | ((is_spanned as u64) << 11)
            | ((has_mask as u64) << 9)
            | ((with_confidence as u64) << 8)
            | (rows - 1) as u64;
        let cache_output_at = 1 + usize::from(with_confidence);
        let mut builder =
            |args: &[MxArray]| -> Result<Vec<MxArray>> {
                #[cfg(test)]
                self.compiled.traces.fetch_add(1, Ordering::Relaxed);
                let embedded = self.apply_mask_embedding(target_embedding.forward(&args[0])?)?;
                let mut pending: Option<DraftLayerOutput> = None;
                let mut buffers = Vec::with_capacity(self.layers.len() * 2);
                for (i, layer) in self.layers.iter().enumerate() {
                    let input = match &pending {
                        Some(output) => output.as_input(),
                        None => DraftResidual::Hidden(&embedded),
                    };
                    let at = windows_at + i * 4;
                    let (output, keys, values) = layer.forward_compiled(
                        input,
                        &args[at..at + 4],
                        &args[1],
                        has_mask.then(|| &args[2]),
                        has_mask.then(|| &args[3]),
                        self.merged_rows(),
                    )?;
                    pending = Some(output);
                    buffers.extend([keys, values]);
                }
                let output =
                    pending.ok_or_else(|| Error::from_reason("compiled draft has no layers"))?;
                let hidden = output.hidden_and_normalized(&self.norm)?.1;
                let draft_hidden = hidden.slice_axis(1, 1, rows)?;
                let logits = if let Some(head) = draft_head {
                    head.forward_logits(&draft_hidden)?
                } else if crate::accelerator::cuda_ops_available() {
                    // On CUDA, project only the proposal rows (skipping anchor row 0).
                    match target_lm_head {
                        Some(head) => head.forward_logits(&draft_hidden)?,
                        None => target_embedding.as_linear(&draft_hidden)?,
                    }
                } else {
                    // Match `propose_with`: run the full-vocab head on the whole
                    // block (anchor + proposals, 8 rows) so Metal keeps its
                    // K-quant M = 8 NAX route and eager/compiled stay bit-identical.
                    let full_logits = match target_lm_head {
                        Some(head) => head.forward_logits(&hidden)?,
                        None => target_embedding.as_linear(&hidden)?,
                    };
                    full_logits.slice_axis(1, 1, rows)?
                };
                let mut confidence = None;
                let anchor = args[0].slice_axis(1, 0, 1)?.reshape(&[1])?;
                let (path, _) = self.selector.select_with_anchor(
                    &draft_hidden,
                    &logits,
                    &anchor,
                    0.0,
                    true,
                    spanned_layout,
                    with_confidence.then_some(&mut confidence),
                    &mut rand::rng(),
                )?;
                let SelectorPath::Device(path) = path else {
                    return Err(Error::from_reason(
                        "compiled greedy draft returned a host path",
                    ));
                };
                let mut outputs = vec![path];
                if with_confidence {
                    outputs.push(confidence.ok_or_else(|| {
                        Error::from_reason("compiled draft confidence unavailable")
                    })?);
                }
                outputs.extend(buffers);
                Ok(outputs)
            };
        // Once invoked, a failure must reset the turn: an in-place primitive
        // may already have recorded writes. Never retry the same prefix eager.
        let outputs = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs.iter().collect::<Vec<_>>(),
            cache_output_at + self.layers.len() * 2,
            true,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        .ok_or_else(|| Error::from_reason("compiled draft invocation failed"))?;
        for (window, pair) in context
            .layers
            .iter()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Err(Error::from_reason(
                    "compiled draft returned incompatible cache buffers",
                ));
            };
            if pair[0].shape()?.as_ref() != keys.shape()?.as_ref()
                || pair[1].shape()?.as_ref() != values.shape()?.as_ref()
                || pair[0].dtype()? != DType::BFloat16
                || pair[1].dtype()? != DType::BFloat16
            {
                return Err(Error::from_reason(
                    "compiled draft returned incompatible cache buffers",
                ));
            }
        }
        for (window, pair) in context
            .layers
            .iter_mut()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            window.keys = Some(pair[0].clone());
            window.values = Some(pair[1].clone());
        }
        Ok(Some((
            outputs[0].clone(),
            with_confidence.then(|| outputs[1].clone()),
        )))
    }

    /// Compiled greedy proposal taking pre-embedded `[1, rows, hidden]` BF16
    /// input (for targets whose token table lives outside an `Embedding`
    /// struct, such as `qwen4_exp` or `inkling2`), capturing the resident
    /// target `lm_head` (`LinearProj::Quantized` or `LinearProj::Standard`, or
    /// its spanned view) as a graph constant.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_compiled_embedded(
        &self,
        embedded: &MxArray,
        anchor: u32,
        target_lm_head: EmbeddedLmHead<'_>,
        draft_head: Option<&ResolvedDraftHead>,
        context: &mut DFlash2ContextCache,
        head_rows: i64,
        with_confidence: bool,
    ) -> Result<Option<(MxArray, Option<MxArray>)>> {
        if self.compiled.disabled.load(Ordering::Relaxed)
            || unsafe { sys::mlx_default_device() } != 1
            || self.selector.top_k > 64
            || self.layers.is_empty()
            || context.layers.len() != self.layers.len()
            || embedded.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = embedded.shape_at(1)?;
        if !(2..=256).contains(&rows)
            || embedded.shape_at(0)? != 1
            || head_rows < 1
            || head_rows >= rows
            || (head_rows != rows - 1 && head_rows > 7)
        {
            return Ok(None);
        }
        let mut inputs = vec![
            embedded.clone(),
            MxArray::from_int32(&[context.logical_len], &[1])?,
            MxArray::from_int32(&[anchor as i32], &[1])?,
        ];
        let Some((has_mask, over_nax_limit, windows_at)) =
            self.prepare_compiled_window_inputs(context, rows, &mut inputs)?
        else {
            return Ok(None);
        };
        if over_nax_limit && !crate::accelerator::cuda_ops_available() {
            return Ok(None);
        }
        const COMPILED_EMBEDDED_BIT: u64 = 1u64 << 12;
        let head_tag = if head_rows == rows - 1 {
            0u64
        } else {
            (head_rows as u64 & 0x7) << 13
        };
        let spanned_layout = draft_head.and_then(ResolvedDraftHead::spanned_layout);
        let is_spanned = spanned_layout.is_some();
        let fn_id = COMPILED_DRAFT_TAG
            | ((self.compiled.id & 0xffff_ffff) << 16)
            | head_tag
            | COMPILED_EMBEDDED_BIT
            | ((is_spanned as u64) << 11)
            | ((has_mask as u64) << 9)
            | ((with_confidence as u64) << 8)
            | (rows - 1) as u64;
        let cache_output_at = 1 + usize::from(with_confidence);
        let mut builder =
            |args: &[MxArray]| -> Result<Vec<MxArray>> {
                #[cfg(test)]
                self.compiled.traces.fetch_add(1, Ordering::Relaxed);
                let mut pending: Option<DraftLayerOutput> = None;
                let mut buffers = Vec::with_capacity(self.layers.len() * 2);
                for (i, layer) in self.layers.iter().enumerate() {
                    let input = match &pending {
                        Some(output) => output.as_input(),
                        None => DraftResidual::Hidden(&args[0]),
                    };
                    let at = windows_at + i * 4;
                    let (output, keys, values) = layer.forward_compiled(
                        input,
                        &args[at..at + 4],
                        &args[1],
                        has_mask.then(|| &args[3]),
                        has_mask.then(|| &args[4]),
                        self.merged_rows(),
                    )?;
                    pending = Some(output);
                    buffers.extend([keys, values]);
                }
                let output =
                    pending.ok_or_else(|| Error::from_reason("compiled draft has no layers"))?;
                let hidden = output.hidden_and_normalized(&self.norm)?.1;
                let draft_hidden = hidden.slice_axis(1, 1, 1 + head_rows)?;
                let logits = if let Some(head) = draft_head {
                    head.forward_logits(&draft_hidden)?
                } else if crate::accelerator::cuda_ops_available() {
                    target_lm_head.forward_logits(&draft_hidden)?
                } else {
                    // Match `propose_with` / `propose_compiled`: run the full-vocab head
                    // on the whole block (anchor + proposals, M=8) so Metal keeps its
                    // K-quant M = 8 NAX route and eager/compiled stay bit-identical.
                    target_lm_head
                        .forward_logits(&hidden)?
                        .slice_axis(1, 1, 1 + head_rows)?
                };
                let mut confidence = None;
                let (path, _) = self.selector.select_with_anchor(
                    &draft_hidden,
                    &logits,
                    &args[2],
                    0.0,
                    true,
                    spanned_layout,
                    with_confidence.then_some(&mut confidence),
                    &mut rand::rng(),
                )?;
                let SelectorPath::Device(path) = path else {
                    return Err(Error::from_reason(
                        "compiled greedy draft returned a host path",
                    ));
                };
                let mut outputs = vec![path];
                if with_confidence {
                    outputs.push(confidence.ok_or_else(|| {
                        Error::from_reason("compiled draft confidence unavailable")
                    })?);
                }
                outputs.extend(buffers);
                Ok(outputs)
            };
        let outputs = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs.iter().collect::<Vec<_>>(),
            cache_output_at + self.layers.len() * 2,
            true,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        .ok_or_else(|| Error::from_reason("compiled embedded draft invocation failed"))?;
        for (window, pair) in context
            .layers
            .iter()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Err(Error::from_reason(
                    "compiled draft returned incompatible cache buffers",
                ));
            };
            if pair[0].shape()?.as_ref() != keys.shape()?.as_ref()
                || pair[1].shape()?.as_ref() != values.shape()?.as_ref()
                || pair[0].dtype()? != DType::BFloat16
                || pair[1].dtype()? != DType::BFloat16
            {
                return Err(Error::from_reason(
                    "compiled draft returned incompatible cache buffers",
                ));
            }
        }
        for (window, pair) in context
            .layers
            .iter_mut()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            window.keys = Some(pair[0].clone());
            window.values = Some(pair[1].clone());
        }
        Ok(Some((
            outputs[0].clone(),
            with_confidence.then(|| outputs[1].clone()),
        )))
    }

    /// Compiled tree-lattice proposal returning `(candidates [1, L, K] Int32,
    /// scores [L, K, K] Float32)`. Uses free bit 10 (`1 << 10`) in `fn_id`
    /// under `COMPILED_DRAFT_TAG` so `Drop` and `invalidate_compiled` release
    /// it automatically.
    pub(super) fn propose_tree_lattice_compiled(
        &self,
        target_embedding: &Embedding,
        target_lm_head: Option<&LinearProj>,
        draft_head: Option<&ResolvedDraftHead>,
        context: &mut DFlash2ContextCache,
        block: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if self.compiled.disabled.load(Ordering::Relaxed)
            || unsafe { sys::mlx_default_device() } != 1
            || self.selector.top_k > 64
            || self.layers.is_empty()
            || context.layers.len() != self.layers.len()
        {
            return Ok(None);
        }
        let rows = block.shape_at(1)?;
        if !(2..=256).contains(&rows) || block.shape_at(0)? != 1 {
            return Ok(None);
        }
        let mut inputs = vec![
            block.clone(),
            MxArray::from_int32(&[context.logical_len], &[1])?,
        ];
        let Some((has_mask, over_nax_limit, windows_at)) =
            self.prepare_compiled_window_inputs(context, rows, &mut inputs)?
        else {
            return Ok(None);
        };
        const COMPILED_LATTICE_BIT: u64 = 1u64 << 10;
        let spanned_layout = draft_head.and_then(ResolvedDraftHead::spanned_layout);
        let is_spanned = spanned_layout.is_some();
        let fn_id = COMPILED_DRAFT_TAG
            | ((self.compiled.id & 0xffff_ffff) << 16)
            | (if over_nax_limit {
                COMPILED_OVER_NAX_BIT
            } else {
                0
            })
            | ((is_spanned as u64) << 11)
            | COMPILED_LATTICE_BIT
            | ((has_mask as u64) << 9)
            | (rows - 1) as u64;
        let cache_output_at = 2;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            #[cfg(test)]
            self.compiled.traces.fetch_add(1, Ordering::Relaxed);
            let embedded = self.apply_mask_embedding(target_embedding.forward(&args[0])?)?;
            let mut pending: Option<DraftLayerOutput> = None;
            let mut buffers = Vec::with_capacity(self.layers.len() * 2);
            for (i, layer) in self.layers.iter().enumerate() {
                let input = match &pending {
                    Some(output) => output.as_input(),
                    None => DraftResidual::Hidden(&embedded),
                };
                let at = windows_at + i * 4;
                let (output, keys, values) = layer.forward_compiled(
                    input,
                    &args[at..at + 4],
                    &args[1],
                    has_mask.then(|| &args[2]),
                    has_mask.then(|| &args[3]),
                    self.merged_rows(),
                )?;
                pending = Some(output);
                buffers.extend([keys, values]);
            }
            let output =
                pending.ok_or_else(|| Error::from_reason("compiled draft has no layers"))?;
            let hidden = output.hidden_and_normalized(&self.norm)?.1;
            let draft_hidden = hidden.slice_axis(1, 1, rows)?;
            let logits = if let Some(head) = draft_head {
                head.forward_logits(&draft_hidden)?
            } else if crate::accelerator::cuda_ops_available() {
                // On CUDA, project only the proposal rows (skipping anchor row 0).
                match target_lm_head {
                    Some(head) => head.forward_logits(&draft_hidden)?,
                    None => target_embedding.as_linear(&draft_hidden)?,
                }
            } else {
                // Match `propose_tree_lattice_arrays`: run the full-vocab head on
                // the whole block (anchor + proposals) so Metal keeps its K-quant
                // M = 8 NAX route and eager/compiled stay bit-identical.
                let full_logits = match target_lm_head {
                    Some(head) => head.forward_logits(&hidden)?,
                    None => target_embedding.as_linear(&hidden)?,
                };
                full_logits.slice_axis(1, 1, rows)?
            };
            let anchor = args[0].slice_axis(1, 0, 1)?.reshape(&[1])?;
            let (candidates, scores) = self.selector.select_lattice_arrays(
                &draft_hidden,
                &logits,
                &anchor,
                spanned_layout,
            )?;
            let mut outputs = vec![candidates, scores];
            outputs.extend(buffers);
            Ok(outputs)
        };
        // Once invoked, a failure must reset the turn: an in-place primitive
        // may already have recorded writes. Never retry the same prefix eager.
        let outputs = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs.iter().collect::<Vec<_>>(),
            cache_output_at + self.layers.len() * 2,
            true,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        .ok_or_else(|| Error::from_reason("compiled draft lattice invocation failed"))?;
        for (window, pair) in context
            .layers
            .iter()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Err(Error::from_reason(
                    "compiled draft lattice returned incompatible cache buffers",
                ));
            };
            if pair[0].shape()?.as_ref() != keys.shape()?.as_ref()
                || pair[1].shape()?.as_ref() != values.shape()?.as_ref()
                || pair[0].dtype()? != DType::BFloat16
                || pair[1].dtype()? != DType::BFloat16
            {
                return Err(Error::from_reason(
                    "compiled draft lattice returned incompatible cache buffers",
                ));
            }
        }
        for (window, pair) in context
            .layers
            .iter_mut()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            window.keys = Some(pair[0].clone());
            window.values = Some(pair[1].clone());
        }
        Ok(Some((outputs[0].clone(), outputs[1].clone())))
    }

    /// Compiled tree-lattice proposal for targets with external embeddings
    /// (`qwen4_exp`, `inkling2`), taking pre-embedded `[1, block_size + 1, hidden]`
    /// BF16 rows and a resident `lm_head` (`LinearProj::Quantized` or
    /// `LinearProj::Standard`, plus optional spanned head
    /// `[0, 98_304) U [248_032, 248_320)`).
    ///
    /// Uses `(1 << 12) | (1 << 10)` (`COMPILED_EMBEDDED_BIT | COMPILED_LATTICE_BIT`)
    /// under `COMPILED_DRAFT_TAG` so it never collides with linear compiled
    /// embedded graphs or dense `propose_tree_lattice_compiled`, and is erased
    /// automatically by `invalidate_compiled` and `Drop`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_tree_lattice_compiled_embedded(
        &self,
        embedded: &MxArray,
        anchor: u32,
        target_lm_head: EmbeddedLmHead<'_>,
        draft_head: Option<&ResolvedDraftHead>,
        context: &mut DFlash2ContextCache,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if self.compiled.disabled.load(Ordering::Relaxed)
            || unsafe { sys::mlx_default_device() } != 1
            || self.selector.top_k > 64
            || self.layers.is_empty()
            || context.layers.len() != self.layers.len()
            || embedded.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = embedded.shape_at(1)?;
        if !(2..=256).contains(&rows) || embedded.shape_at(0)? != 1 {
            return Ok(None);
        }
        let mut inputs = vec![
            embedded.clone(),
            MxArray::from_int32(&[context.logical_len], &[1])?,
            MxArray::from_int32(&[anchor as i32], &[1])?,
        ];
        let Some((has_mask, over_nax_limit, windows_at)) =
            self.prepare_compiled_window_inputs(context, rows, &mut inputs)?
        else {
            return Ok(None);
        };
        if over_nax_limit && !crate::accelerator::cuda_ops_available() {
            return Ok(None);
        }
        const COMPILED_LATTICE_BIT: u64 = 1u64 << 10;
        const COMPILED_EMBEDDED_BIT: u64 = 1u64 << 12;
        let spanned_layout = draft_head.and_then(ResolvedDraftHead::spanned_layout);
        let is_spanned = spanned_layout.is_some();
        let fn_id = COMPILED_DRAFT_TAG
            | ((self.compiled.id & 0xffff_ffff) << 16)
            | COMPILED_EMBEDDED_BIT
            | ((is_spanned as u64) << 11)
            | COMPILED_LATTICE_BIT
            | ((has_mask as u64) << 9)
            | (rows - 1) as u64;
        let cache_output_at = 2;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            #[cfg(test)]
            self.compiled.traces.fetch_add(1, Ordering::Relaxed);
            let mut pending: Option<DraftLayerOutput> = None;
            let mut buffers = Vec::with_capacity(self.layers.len() * 2);
            for (i, layer) in self.layers.iter().enumerate() {
                let input = match &pending {
                    Some(output) => output.as_input(),
                    None => DraftResidual::Hidden(&args[0]),
                };
                let at = windows_at + i * 4;
                let (output, keys, values) = layer.forward_compiled(
                    input,
                    &args[at..at + 4],
                    &args[1],
                    has_mask.then(|| &args[3]),
                    has_mask.then(|| &args[4]),
                    self.merged_rows(),
                )?;
                pending = Some(output);
                buffers.extend([keys, values]);
            }
            let output =
                pending.ok_or_else(|| Error::from_reason("compiled draft has no layers"))?;
            let hidden = output.hidden_and_normalized(&self.norm)?.1;
            let draft_hidden = hidden.slice_axis(1, 1, rows)?;
            let logits = if let Some(head) = draft_head {
                head.forward_logits(&draft_hidden)?
            } else if crate::accelerator::cuda_ops_available() {
                // On CUDA, project only the `block_size` proposal rows (M = 7,
                // skipping unused anchor row 0) so `lm_head` hits M_TILES=1
                // directly without computing or slicing row 0.
                target_lm_head.forward_logits(&draft_hidden)?
            } else {
                // Match `propose_compiled` / `propose_tree_lattice_compiled`: run the
                // full-vocab head on the whole block (anchor + proposals, M=8) so
                // Metal keeps its K-quant M = 8 NAX route and eager/compiled stay
                // bit-identical.
                target_lm_head
                    .forward_logits(&hidden)?
                    .slice_axis(1, 1, rows)?
            };
            let (candidates, scores) = self.selector.select_lattice_arrays(
                &draft_hidden,
                &logits,
                &args[2],
                spanned_layout,
            )?;
            let mut outputs = vec![candidates, scores];
            outputs.extend(buffers);
            Ok(outputs)
        };
        let outputs = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs.iter().collect::<Vec<_>>(),
            cache_output_at + self.layers.len() * 2,
            true,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        .ok_or_else(|| Error::from_reason("compiled embedded draft lattice invocation failed"))?;
        for (window, pair) in context
            .layers
            .iter()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Err(Error::from_reason(
                    "compiled embedded draft lattice returned incompatible cache buffers",
                ));
            };
            if pair[0].shape()?.as_ref() != keys.shape()?.as_ref()
                || pair[1].shape()?.as_ref() != values.shape()?.as_ref()
                || pair[0].dtype()? != DType::BFloat16
                || pair[1].dtype()? != DType::BFloat16
            {
                return Err(Error::from_reason(
                    "compiled embedded draft lattice returned incompatible cache buffers",
                ));
            }
        }
        for (window, pair) in context
            .layers
            .iter_mut()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            window.keys = Some(pair[0].clone());
            window.values = Some(pair[1].clone());
        }
        Ok(Some((outputs[0].clone(), outputs[1].clone())))
    }

    /// Compiled draft transformer body taking pre-embedded `[1, rows, hidden]`
    /// BF16 rows and returning final-normed `[1, rows, hidden]` BF16 rows while
    /// updating every layer's KV window tail.
    ///
    /// Used on Metal for targets whose `embed()` and `lm_head` run outside
    /// `mlx::compile` (e.g. Inkling-2-Mini with `embed_norm` + custom Metal
    /// Sym-Q8_0 / BF16 `lm_head`). Uses `(1 << 10) | (1 << 8)` under
    /// `COMPILED_DRAFT_TAG`, which is disjoint from all existing compiled
    /// draft graph IDs and automatically erased by `invalidate_compiled`/`Drop`.
    pub(super) fn forward_embedded_compiled(
        &self,
        embedded: &MxArray,
        context: &mut DFlash2ContextCache,
    ) -> Result<Option<MxArray>> {
        if self.compiled.disabled.load(Ordering::Relaxed)
            || unsafe { sys::mlx_default_device() } != 1
            || self.layers.is_empty()
            || context.layers.len() != self.layers.len()
            || embedded.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = embedded.shape_at(1)?;
        if !(2..=256).contains(&rows) || embedded.shape_at(0)? != 1 {
            return Ok(None);
        }
        let mut inputs = vec![
            embedded.clone(),
            MxArray::from_int32(&[context.logical_len], &[1])?,
        ];
        let Some((has_mask, over_nax_limit, windows_at)) =
            self.prepare_compiled_window_inputs(context, rows, &mut inputs)?
        else {
            return Ok(None);
        };
        let fn_id = compiled_body_fn_id(self.compiled.id, has_mask, over_nax_limit, rows);
        let cache_output_at = 1;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            #[cfg(test)]
            self.compiled.traces.fetch_add(1, Ordering::Relaxed);
            let mut pending: Option<DraftLayerOutput> = None;
            let mut buffers = Vec::with_capacity(self.layers.len() * 2);
            for (i, layer) in self.layers.iter().enumerate() {
                let input = match &pending {
                    Some(output) => output.as_input(),
                    None => DraftResidual::Hidden(&args[0]),
                };
                let at = windows_at + i * 4;
                let (output, keys, values) = layer.forward_compiled(
                    input,
                    &args[at..at + 4],
                    &args[1],
                    has_mask.then(|| &args[2]),
                    has_mask.then(|| &args[3]),
                    self.merged_rows(),
                )?;
                pending = Some(output);
                buffers.extend([keys, values]);
            }
            let output =
                pending.ok_or_else(|| Error::from_reason("compiled draft body has no layers"))?;
            let hidden = output.hidden_and_normalized(&self.norm)?.1;
            let mut outputs = vec![hidden];
            outputs.extend(buffers);
            Ok(outputs)
        };
        let outputs = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs.iter().collect::<Vec<_>>(),
            cache_output_at + self.layers.len() * 2,
            true,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        .ok_or_else(|| Error::from_reason("compiled draft body invocation failed"))?;
        for (window, pair) in context
            .layers
            .iter()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                return Err(Error::from_reason(
                    "compiled draft body returned incompatible cache buffers",
                ));
            };
            if pair[0].shape()?.as_ref() != keys.shape()?.as_ref()
                || pair[1].shape()?.as_ref() != values.shape()?.as_ref()
                || pair[0].dtype()? != DType::BFloat16
                || pair[1].dtype()? != DType::BFloat16
            {
                return Err(Error::from_reason(
                    "compiled draft body returned incompatible cache buffers",
                ));
            }
        }
        for (window, pair) in context
            .layers
            .iter_mut()
            .zip(outputs[cache_output_at..].as_chunks::<2>().0)
        {
            window.keys = Some(pair[0].clone());
            window.values = Some(pair[1].clone());
        }
        Ok(Some(outputs[0].clone()))
    }

    /// Compiled multi-lane draft transformer body taking pre-embedded
    /// `[N, rows, hidden]` BF16 blocks (`N in 2..=8`) and independent per-lane
    /// [`DFlash2ContextCache`]s, returning final-normed `[N, rows, hidden]` BF16
    /// rows while updating every layer and lane's KV window tail in ONE
    /// `mlx::core::compile(..., shapeless = true)` invocation.
    ///
    /// Cache key `(n_lanes, mask_bitmask, nax_bitmask, rows)` under
    /// `COMPILED_DRAFT_BATCHED_TAG` allows varying per-lane context lengths
    /// `end_i` to reuse the exact same compiled graph with zero recompilation
    /// and zero extra `eval` barriers while separating lanes `<= 2112` key rows
    /// (Metal NAX draft attention) from `> 2112` key rows (generic SDPA).
    pub(super) fn forward_embedded_compiled_batched(
        &self,
        embedded: &MxArray,
        contexts: &mut [&mut DFlash2ContextCache],
    ) -> Result<Option<MxArray>> {
        let n = contexts.len();
        if self.compiled.disabled.load(Ordering::Relaxed)
            || unsafe { sys::mlx_default_device() } != 1
            || self.layers.is_empty()
            || !(2..=8).contains(&n)
            || embedded.dtype()? != DType::BFloat16
            || embedded.shape_at(0)? as usize != n
        {
            return Ok(None);
        }
        let rows = embedded.shape_at(1)?;
        if !(2..=256).contains(&rows) {
            return Ok(None);
        }
        let num_layers = self.layers.len();
        let window_size = self.config.sliding_window as i64;
        let heads = self.layers[0].attention.num_heads;
        let uniform_heads = self
            .layers
            .iter()
            .all(|layer| layer.attention.num_heads == heads);

        let mut query_bases = Vec::with_capacity(n);
        let mut lane_masks: Vec<Option<MxArray>> = Vec::with_capacity(n);
        let mut lane_ranges: Vec<Vec<(i64, i64)>> = Vec::with_capacity(n);
        let mut mask_bitmask: u8 = 0;
        let mut nax_bitmask: u8 = 0;

        for (lane_idx, ctx) in contexts.iter_mut().enumerate() {
            if ctx.layers.len() != num_layers {
                return Ok(None);
            }
            let (start, end, ring_slots) = (
                ctx.layers[0].start,
                ctx.layers[0].end,
                ctx.layers[0].slots(),
            );
            if start == end
                || ctx
                    .layers
                    .iter()
                    .any(|w| (w.start, w.end, w.slots()) != (start, end, ring_slots))
            {
                return Ok(None);
            }
            let mut min_cap = i64::MAX;
            for window in &ctx.layers {
                let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                    return Ok(None);
                };
                if keys.dtype()? != DType::BFloat16
                    || values.dtype()? != DType::BFloat16
                    || keys.shape_at(0)? != 1
                {
                    return Ok(None);
                }
                let k_cap = keys.shape_at(2)?;
                if values.shape_at(2)? != k_cap {
                    return Ok(None);
                }
                min_cap = min_cap.min(k_cap);
            }
            let bucket_ctx = if !ctx.layers[0].wrapped() {
                cuda_bucketed_ctx_len(start, end, ring_slots, rows, min_cap)
            } else {
                None
            };
            let mask = if let Some(bctx) = bucket_ctx {
                Some(build_bucketed_linear_mask(
                    i64::from(ctx.logical_len),
                    rows,
                    start,
                    end,
                    bctx,
                    window_size,
                    self.config.is_causal,
                )?)
            } else {
                ctx.layers[0].block_mask(
                    &mut ctx.mask_memo,
                    ctx.logical_len,
                    rows,
                    window_size,
                    self.config.is_causal,
                )?
            };
            if mask.is_some() {
                if !uniform_heads {
                    return Ok(None);
                }
                mask_bitmask |= 1u8 << lane_idx;
            }
            let mut ranges = Vec::with_capacity(num_layers);
            let mut within_nax_limit = true;
            for window in &ctx.layers {
                let range = if let Some(bctx) = bucket_ctx {
                    (0, bctx + rows)
                } else {
                    let Some(range) = window.block_range(rows)? else {
                        return Ok(None);
                    };
                    range
                };
                within_nax_limit &= (range.1 - range.0) <= METAL_DRAFT_NAX_MAX_KEY_ROWS;
                ranges.push(range);
            }
            if within_nax_limit {
                nax_bitmask |= 1u8 << lane_idx;
            }
            query_bases.push(ctx.logical_len);
            lane_masks.push(mask);
            lane_ranges.push(ranges);
        }

        let offsets = MxArray::from_int32(&query_bases, &[n as i64])?;
        let mut inputs = Vec::with_capacity(2 + n * 2 + num_layers * n * 4);
        inputs.push(embedded.clone());
        inputs.push(offsets);
        let mut mask_slots: Vec<Option<usize>> = Vec::with_capacity(n);
        for mask in lane_masks {
            if let Some(mask) = mask {
                let slot = inputs.len();
                let broadcast_mask = mask.broadcast_to(&[1, heads, rows, mask.shape_at(3)?])?;
                inputs.push(mask);
                inputs.push(broadcast_mask);
                mask_slots.push(Some(slot));
            } else {
                mask_slots.push(None);
            }
        }
        let windows_at = inputs.len();
        for layer_idx in 0..num_layers {
            for lane_idx in 0..n {
                let window = &contexts[lane_idx].layers[layer_idx];
                let (Some(keys), Some(values)) = (&window.keys, &window.values) else {
                    return Ok(None);
                };
                let (from, to) = lane_ranges[lane_idx][layer_idx];
                inputs.extend([
                    keys.clone(),
                    values.clone(),
                    keys.slice_axis(2, from, to)?,
                    values.slice_axis(2, from, to)?,
                ]);
            }
        }

        let fn_id = compiled_batched_fn_id(self.compiled.id, n, mask_bitmask, nax_bitmask, rows);
        let cache_output_at = 1;
        let total_outputs = cache_output_at + num_layers * n * 2;

        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            #[cfg(test)]
            self.compiled.traces.fetch_add(1, Ordering::Relaxed);
            let layer_masks: Vec<(Option<&MxArray>, Option<&MxArray>)> = mask_slots
                .iter()
                .map(|slot| slot.map_or((None, None), |s| (Some(&args[s]), Some(&args[s + 1]))))
                .collect();
            let mut pending: Option<DraftLayerOutput> = None;
            let mut buffers = Vec::with_capacity(num_layers * n * 2);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let input = match &pending {
                    Some(output) => output.as_input(),
                    None => DraftResidual::Hidden(&args[0]),
                };
                let at = windows_at + layer_idx * n * 4;
                let (output, layer_bufs) = layer.forward_compiled_batched(
                    input,
                    &args[at..at + n * 4],
                    &args[1],
                    &layer_masks,
                    self.merged_rows(),
                )?;
                pending = Some(output);
                buffers.extend(layer_bufs);
            }
            let output = pending
                .ok_or_else(|| Error::from_reason("compiled batched draft body has no layers"))?;
            let hidden = output.hidden_and_normalized(&self.norm)?.1;
            let mut outputs = Vec::with_capacity(total_outputs);
            outputs.push(hidden);
            outputs.extend(buffers);
            Ok(outputs)
        };

        let outputs = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs.iter().collect::<Vec<_>>(),
            total_outputs,
            true,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        .ok_or_else(|| Error::from_reason("compiled batched draft body invocation failed"))?;

        for layer_idx in 0..num_layers {
            for (lane_idx, ctx) in contexts.iter().enumerate() {
                let base = cache_output_at + (layer_idx * n + lane_idx) * 2;
                let (Some(keys), Some(values)) =
                    (&ctx.layers[layer_idx].keys, &ctx.layers[layer_idx].values)
                else {
                    return Err(Error::from_reason(
                        "compiled batched draft body returned incompatible cache buffers",
                    ));
                };
                if outputs[base].shape()?.as_ref() != keys.shape()?.as_ref()
                    || outputs[base + 1].shape()?.as_ref() != values.shape()?.as_ref()
                    || outputs[base].dtype()? != DType::BFloat16
                    || outputs[base + 1].dtype()? != DType::BFloat16
                {
                    return Err(Error::from_reason(
                        "compiled batched draft body returned incompatible cache buffers",
                    ));
                }
            }
        }
        for layer_idx in 0..num_layers {
            for (lane_idx, ctx) in contexts.iter_mut().enumerate() {
                let base = cache_output_at + (layer_idx * n + lane_idx) * 2;
                ctx.layers[layer_idx].keys = Some(outputs[base].clone());
                ctx.layers[layer_idx].values = Some(outputs[base + 1].clone());
            }
        }
        Ok(Some(outputs[0].clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_bucketed_ctx_len_covers_pow2_buckets_and_preserves_small_windows() {
        // Small synthetic windows (< 256) stay unbucketed for exact eager parity tests.
        assert_eq!(bucketed_ctx_len_for_cuda(0, 3, 8, 3, 16), None);
        assert_eq!(bucketed_ctx_len_for_cuda(0, 16, 64, 8, 72), None);

        // Production 2048-slot ring (capacity = 2056, rows = 8): 4 fixed buckets.
        assert_eq!(bucketed_ctx_len_for_cuda(0, 1, 2048, 8, 2056), Some(256));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 256, 2048, 8, 2056), Some(256));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 257, 2048, 8, 2056), Some(512));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 512, 2048, 8, 2056), Some(512));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 513, 2048, 8, 2056), Some(1024));
        assert_eq!(
            bucketed_ctx_len_for_cuda(0, 1024, 2048, 8, 2056),
            Some(1024)
        );
        assert_eq!(
            bucketed_ctx_len_for_cuda(0, 1025, 2048, 8, 2056),
            Some(2048)
        );
        assert_eq!(
            bucketed_ctx_len_for_cuda(1, 2048, 2048, 8, 2056),
            Some(2048)
        );

        // Wrapped (end > slots), empty, or insufficient capacity returns None.
        assert_eq!(bucketed_ctx_len_for_cuda(2, 2049, 2048, 8, 2056), None);
        assert_eq!(bucketed_ctx_len_for_cuda(0, 0, 2048, 8, 2056), None);
        assert_eq!(bucketed_ctx_len_for_cuda(0, 200, 2048, 8, 260), None);
    }

    #[test]
    fn bucketed_linear_mask_matches_exact_visibility_and_masks_gap() {
        // Unwrapped window near sliding boundary: start=1, end=2048, bucket=2048, rows=8.
        let mask = build_bucketed_linear_mask(2048, 8, 1, 2048, 2048, 2048, false).unwrap();
        assert_eq!(mask.shape().unwrap().as_ref(), [1, 1, 8, 2056]);
        let vals = mask.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..8usize {
            let query = 2048 + r as i64;
            let row = &vals[r * 2056..(r + 1) * 2056];
            for (k, &val) in row.iter().enumerate().take(2048usize) {
                let expected = i32::from(k >= 1 && (query - k as i64) < 2048);
                assert_eq!(val, expected, "r={r} k={k}");
            }
            for j in 0..8usize {
                assert_eq!(row[2048 + j], 1, "r={r} tail j={j}");
            }
        }

        // Causal mode on the same boundary: tail columns are strictly lower-triangular.
        let causal_mask = build_bucketed_linear_mask(2048, 8, 1, 2048, 2048, 2048, true).unwrap();
        assert_eq!(causal_mask.shape().unwrap().as_ref(), [1, 1, 8, 2056]);
        let cvals = causal_mask
            .astype(DType::Int32)
            .unwrap()
            .to_int32()
            .unwrap();
        for r in 0..8usize {
            let query = 2048 + r as i64;
            let row = &cvals[r * 2056..(r + 1) * 2056];
            for (k, &val) in row.iter().enumerate().take(2048usize) {
                let expected = i32::from(k >= 1 && (query - k as i64) < 2048);
                assert_eq!(val, expected, "causal r={r} k={k}");
            }
            for j in 0..8usize {
                let expected = i32::from(j <= r);
                assert_eq!(row[2048 + j], expected, "causal r={r} tail j={j}");
            }
        }

        // Smaller bucket with gap slots [100..256) masked out, both non-causal and causal.
        for is_causal in [false, true] {
            let mask2 = build_bucketed_linear_mask(100, 8, 0, 100, 256, 2048, is_causal).unwrap();
            assert_eq!(mask2.shape().unwrap().as_ref(), [1, 1, 8, 264]);
            let vals2 = mask2.astype(DType::Int32).unwrap().to_int32().unwrap();
            for r in 0..8usize {
                let row = &vals2[r * 264..(r + 1) * 264];
                assert!(row[..100].iter().all(|&v| v == 1));
                assert!(row[100..256].iter().all(|&v| v == 0));
                for j in 0..8usize {
                    let expected = i32::from(!is_causal || j <= r);
                    assert_eq!(
                        row[256 + j],
                        expected,
                        "causal={is_causal} r={r} tail j={j}"
                    );
                }
            }
        }

        // Negative gap in causal mode (`query_base < end`): future context rows are also masked.
        let neg_gap = build_bucketed_linear_mask(98, 8, 0, 100, 256, 2048, true).unwrap();
        let nvals = neg_gap.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..8usize {
            let query = 98 + r as i64;
            let row = &nvals[r * 264..(r + 1) * 264];
            for (k, &val) in row[..256].iter().enumerate() {
                let expected = i32::from(k < 100 && (k as i64) <= query);
                assert_eq!(val, expected, "neg_gap r={r} k={k}");
            }
            for j in 0..8usize {
                let expected = i32::from(100 + j as i64 <= query);
                assert_eq!(row[256 + j], expected, "neg_gap r={r} tail j={j}");
            }
        }
    }

    #[test]
    fn compiled_fn_ids_separate_metal_nax_admission_tier_and_match_erase_masks() {
        let model_id = 0x1_2345u64;
        // Solo body IDs separate `<= 2112` vs `> 2112` key rows and remain under
        // `COMPILED_DRAFT_TAG` erase mask `0xffff_ffff_ffff_0000`.
        let solo_nax = compiled_body_fn_id(model_id, true, false, 8);
        let solo_sdpa = compiled_body_fn_id(model_id, true, true, 8);
        assert_ne!(solo_nax, solo_sdpa);
        let solo_erase_val = COMPILED_DRAFT_TAG | ((model_id & 0xffff_ffff) << 16);
        assert_eq!(solo_nax & 0xffff_ffff_ffff_0000, solo_erase_val);
        assert_eq!(solo_sdpa & 0xffff_ffff_ffff_0000, solo_erase_val);
        // Must never collide with embedded graphs (bit 12 is always 0 for body).
        assert_eq!(solo_sdpa & (1u64 << 12), 0);

        // Batched body IDs encode `(n_lanes, mask_bitmask, nax_bitmask, rows)`
        // disjointly without overlapping the erase mask `COMPILED_DRAFT_BATCHED_ERASE_MASK`.
        let batch_erase_val = COMPILED_DRAFT_BATCHED_TAG | ((model_id & 0x001f_ffff) << 27);
        let mut seen = std::collections::HashSet::new();
        for n in [2usize, 4, 8] {
            for mask_bits in [0x00u8, 0x03, 0x0f, 0xff] {
                for nax_bits in [0x00u8, 0x01, 0x0e, 0xff] {
                    for rows in [2i64, 8, 256] {
                        let id = compiled_batched_fn_id(model_id, n, mask_bits, nax_bits, rows);
                        assert_eq!(id & COMPILED_DRAFT_BATCHED_ERASE_MASK, batch_erase_val);
                        assert!(
                            seen.insert(id),
                            "batched fn_id collision for n={n} mask={mask_bits:#x} nax={nax_bits:#x} rows={rows}"
                        );
                    }
                }
            }
        }
    }
}
