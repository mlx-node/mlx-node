use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::cache::DFlash2ContextCache;
use super::layers::{DraftLayerOutput, DraftResidual};
use super::selector::{SelectorPath, apply_post_edge_softcap};
use super::spanned_head::{
    DraftAf4G64CacheEntry, ResolvedDraftHead, SpannedDraftHeads, SpannedVocabLayout,
    remap_spanned_candidate_ids,
};
use super::{DFlash2Model, EmbeddedLmHead};
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{LinearProj, QuantizedLinear};
use crate::nn::{Embedding, EmbeddingRawView};

pub const COMPILED_DRAFT_TAG: u64 = 0xDFA2_0000_0000_0000;
pub const COMPILED_DRAFT_BATCHED_TAG: u64 = 0xDFA3_0000_0000_0000;
/// Disjoint tag for compiled Metal DFlash2 context fusion + K/V projection
/// graphs (solo `fuse + project + RoPE`, solo `project + RoPE`, and batched
/// multi-lane `fuse_batched + project + per-token RoPE`).
pub const COMPILED_DRAFT_CONTEXT_TAG: u64 = 0xDFA4_0000_0000_0000;
pub const COMPILED_DRAFT_CONTEXT_ERASE_MASK: u64 = 0xffff_ffff_ffff_0000;
/// Disjoint tag for compiled batched multi-lane tree-lattice head + `TopK16`
/// + spanned remap + `hidden_projection` + per-lane `selector_edges` graphs.
pub const COMPILED_DRAFT_BATCHED_LATTICE_TAG: u64 = 0xDFA5_0000_0000_0000;
pub const COMPILED_DRAFT_BATCHED_LATTICE_ERASE_MASK: u64 = 0xffff_ffff_ffff_0000;
/// Bit 15 in non-embedded `COMPILED_DRAFT_TAG` graph IDs: distinguishes
/// attention key views that exceed Metal NAX draft attention's 2,112-row
/// contract (`mlx_dflash2_attention.cpp::supported`) from `<= 2112`-row views
/// so a pre-wrap NAX tape is never replayed on a ring exceeding the NAX cap.
const COMPILED_OVER_NAX_BIT: u64 = 1u64 << 15;
/// Erase mask covering `COMPILED_DRAFT_BATCHED_TAG` (bits 48..64) and the
/// 21-bit model id (bits 27..48), leaving bits 0..27 for `(n_lanes, nax_bitmask,
/// mask_bitmask, rows)`.
pub const COMPILED_DRAFT_BATCHED_ERASE_MASK: u64 = 0xffff_ffff_f800_0000;
/// Upper bound on attention key rows admitted by Metal NAX draft attention
/// (`crates/mlx-sys/src/metal/mlx_dflash2_attention.cpp::supported`).
/// Covers the production `2048 + 8 + DRAFT_RING_GUARD_SLOTS (16) = 2072` ring
/// plus 8 appended query rows (`2080`) with headroom so wrapped long-context
/// sessions stay on Metal NAX without falling back to generic SDPA.
const METAL_DRAFT_NAX_MAX_KEY_ROWS: i64 = 2112;
static NEXT_COMPILED_DRAFT: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn compiled_body_fn_id(model_id: u64, has_mask: bool, over_nax_limit: bool, rows: i64) -> u64 {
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
pub fn compiled_batched_fn_id(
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

#[inline]
pub fn compiled_context_fn_id(
    model_id: u64,
    with_taps: bool,
    with_rope: bool,
    use_merged_kv: bool,
    shapeless: bool,
    n_lanes: usize,
    num_taps: usize,
) -> u64 {
    COMPILED_DRAFT_CONTEXT_TAG
        | ((model_id & 0xffff_ffff) << 16)
        | ((with_taps as u64) << 15)
        | ((with_rope as u64) << 14)
        | ((use_merged_kv as u64) << 13)
        | ((shapeless as u64) << 12)
        | (((n_lanes.saturating_sub(1)) as u64 & 0xf) << 8)
        | (num_taps as u64 & 0xff)
}

#[inline]
pub fn compiled_batched_lattice_head_fn_id(
    model_id: u64,
    n_lanes: usize,
    is_spanned: bool,
    has_draft_head: bool,
    proposals_only: bool,
    rows: i64,
) -> u64 {
    COMPILED_DRAFT_BATCHED_LATTICE_TAG
        | ((model_id & 0xffff_ffff) << 16)
        | (((n_lanes - 1) as u64 & 0x7) << 12)
        | ((is_spanned as u64) << 11)
        | ((has_draft_head as u64) << 10)
        | ((proposals_only as u64) << 9)
        | ((rows - 1) as u64 & 0xff)
}

#[inline]
fn arr_ready(arr: &MxArray) -> bool {
    unsafe { sys::mlx_array_is_available(arr.as_raw_ptr()) }
}

#[inline]
fn qlinear_ready(q: &QuantizedLinear) -> bool {
    arr_ready(q.get_weight())
        && arr_ready(q.get_scales())
        && q.get_biases().is_none_or(arr_ready)
        && q.get_bias().is_none_or(arr_ready)
        && q.outer_scale().is_none_or(arr_ready)
}

#[inline]
fn proj_ready(proj: &LinearProj) -> bool {
    match proj {
        LinearProj::Quantized(q) => qlinear_ready(q),
        LinearProj::Standard(lin) => {
            arr_ready(&lin.get_weight()) && lin.get_bias().as_ref().is_none_or(arr_ready)
        }
        LinearProj::SplashTiled64Q8(sq8) => {
            arr_ready(sq8.plane0()) && arr_ready(sq8.meta()) && sq8.bias().is_none_or(arr_ready)
        }
    }
}

#[inline]
fn embedding_ready(emb: &Embedding) -> bool {
    match emb.raw_view() {
        Some(EmbeddingRawView::Dense(w)) => arr_ready(w),
        Some(EmbeddingRawView::QuantizedPacked {
            weight,
            scales,
            biases,
            ..
        }) => arr_ready(weight) && arr_ready(scales) && biases.is_none_or(arr_ready),
        None => false,
    }
}

#[inline]
fn embedded_lm_head_ready(head: EmbeddedLmHead<'_>) -> bool {
    match head {
        EmbeddedLmHead::Proj(p) => proj_ready(p),
        EmbeddedLmHead::Quantized(q) => qlinear_ready(q),
    }
}

#[inline]
fn can_shapeless_metal_proj(proj: &LinearProj) -> bool {
    match proj {
        LinearProj::Standard(_) => true,
        LinearProj::Quantized(ql) => {
            ql.is_kquant_tiled() && ql.get_bias().is_none() && ql.outer_scale().is_none()
        }
        LinearProj::SplashTiled64Q8(_) => false,
    }
}

pub struct CompiledDraft {
    id: u64,
    pub disabled: AtomicBool,
    pub prepared: AtomicBool,
    pub spanned_heads: Mutex<Option<Arc<SpannedDraftHeads>>>,
    pub draft_af4g64: Mutex<Option<DraftAf4G64CacheEntry>>,
    /// Per-instance kill-switch disabling the optional draft-only `af4g64`
    /// `lm_head` after startup KV-budget eviction so runtime proposals keep
    /// using the exact target `lm_head` instead of reallocating ~247 MiB.
    pub draft_af4g64_disabled: AtomicBool,
    /// Resident bytes of the currently accounted draft-only `af4g64` `lm_head`
    /// already folded into `DFlash2Model::weight_bytes`, preventing double-counting
    /// if `prebuild_draft_af4g64_head` is called repeatedly or after invalidation.
    pub draft_af4g64_accounted_bytes: AtomicU64,
    /// Opt-in flag enabling draft-only `af4g64` / `a4g64@t64` `lm_head` and
    /// zero-RAM spanned Q8_0 fallback on Metal (used by `qwen4_exp` Flash Next;
    /// stays `false` for `qwen3_5` / `qwen3_5_moe` so their Metal path is untouched).
    pub draft_af4g64_opt_in: bool,
    /// Optional spanned vocabulary layout override (e.g. Splash's
    /// `[0..148_288) U [248_000..248_320)` for `qwen4_exp` Flash Next).
    pub spanned_layout_override: Option<SpannedVocabLayout>,
    /// When `true`, check Splash's 64-token sliding window (`SPANNED_VOCAB_WINDOW`)
    /// over `token_history` + `anchor` rather than permanently latching `wide_vocab`.
    pub spanned_sliding_window: bool,
    /// When `true`, compiled traced graphs (`propose_compiled` and
    /// `propose_tree_lattice_compiled`) project only the `rows - 1` proposal rows
    /// through `target_lm_head` (skipping unused anchor row 0) on Metal too,
    /// matching `DFlash2TargetView::project_proposals_only() == true` without
    /// altering Qwen3.5 / Inkling2 when `false`.
    pub project_proposals_only: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    pub traces: AtomicU64,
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
            project_proposals_only: false,
            #[cfg(any(test, feature = "test-hooks"))]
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
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_CONTEXT_ERASE_MASK,
            COMPILED_DRAFT_CONTEXT_TAG | ((self.id & 0xffff_ffff) << 16),
        );
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_BATCHED_LATTICE_ERASE_MASK,
            COMPILED_DRAFT_BATCHED_LATTICE_TAG | ((self.id & 0xffff_ffff) << 16),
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
pub fn bucketed_ctx_len_for_cuda(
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
pub fn build_bucketed_linear_mask(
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
    pub fn invalidate_compiled(&self) {
        crate::compiled_graph::erase_compiled_graphs_matching(
            0xffff_ffff_ffff_0000,
            COMPILED_DRAFT_TAG | ((self.compiled.id & 0xffff_ffff) << 16),
        );
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_BATCHED_ERASE_MASK,
            COMPILED_DRAFT_BATCHED_TAG | ((self.compiled.id & 0x001f_ffff) << 27),
        );
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_CONTEXT_ERASE_MASK,
            COMPILED_DRAFT_CONTEXT_TAG | ((self.compiled.id & 0xffff_ffff) << 16),
        );
        crate::compiled_graph::erase_compiled_graphs_matching(
            COMPILED_DRAFT_BATCHED_LATTICE_ERASE_MASK,
            COMPILED_DRAFT_BATCHED_LATTICE_TAG | ((self.compiled.id & 0xffff_ffff) << 16),
        );
        self.compiled.prepared.store(false, Ordering::Relaxed);
        if let Ok(mut guard) = self.compiled.spanned_heads.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.compiled.draft_af4g64.lock() {
            *guard = None;
        }
    }

    /// Opt compiled traced draft graphs (`propose_compiled`,
    /// `propose_tree_lattice_compiled`) into projecting only the `rows - 1`
    /// proposal rows through `target_lm_head` (skipping unused anchor row 0),
    /// matching targets whose `DFlash2TargetView::project_proposals_only()` is
    /// `true`. Invalidates cached compiled graphs when toggled.
    pub fn set_project_proposals_only(&mut self, enabled: bool) {
        if self.compiled.project_proposals_only != enabled {
            self.compiled.project_proposals_only = enabled;
            self.invalidate_compiled();
        }
    }

    /// Whether compiled traced draft graphs project only proposal rows through
    /// `target_lm_head`.
    pub fn project_proposals_only(&self) -> bool {
        self.compiled.project_proposals_only
    }

    /// True when every transformer body weight captured by
    /// [`Self::forward_embedded_compiled_batched`] is already materialized
    /// (O(1) host metadata checks, zero GPU evals or syncs).
    pub fn body_weights_materialized(&self) -> bool {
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

    fn context_weights_materialized(&self, include_fc: bool, use_merged_kv: bool) -> bool {
        if include_fc && (!arr_ready(self.hidden_norm.weight()) || !proj_ready(&self.fc)) {
            return false;
        }
        if use_merged_kv {
            if !self.context_kv.as_ref().is_some_and(proj_ready) {
                return false;
            }
        } else {
            for layer in &self.layers {
                if !proj_ready(&layer.attention.k_proj) || !proj_ready(&layer.attention.v_proj) {
                    return false;
                }
            }
        }
        self.layers
            .iter()
            .all(|layer| arr_ready(layer.attention.k_norm.weight()))
    }

    fn context_projs_shapeless_safe(&self, include_fc: bool, use_merged_kv: bool) -> bool {
        if include_fc && !can_shapeless_metal_proj(&self.fc) {
            return false;
        }
        if use_merged_kv {
            self.context_kv
                .as_ref()
                .is_some_and(can_shapeless_metal_proj)
        } else {
            self.layers.iter().all(|layer| {
                can_shapeless_metal_proj(&layer.attention.k_proj)
                    && can_shapeless_metal_proj(&layer.attention.v_proj)
            })
        }
    }

    fn selector_and_head_weights_materialized(
        &self,
        target_lm_head: Option<EmbeddedLmHead<'_>>,
        draft_head: Option<&ResolvedDraftHead>,
    ) -> bool {
        if !proj_ready(&self.selector.hidden_projection)
            || !embedding_ready(&self.selector.predecessor_codebook)
            || !embedding_ready(&self.selector.successor_codebook)
        {
            return false;
        }
        if draft_head.is_some() {
            return target_lm_head.is_none_or(embedded_lm_head_ready);
        }
        target_lm_head.is_some_and(embedded_lm_head_ready)
    }

    /// Shapeless-safe builder helper for 5L context K/V projection (`k_proj`/`v_proj`
    /// or merged `context_kv` + `k_norm` + optional `RoPE::forward_with_offsets`).
    ///
    /// Uses `reshape(&[1, -1, HK, D])` so variable row counts `T` infer dynamically
    /// under `mlx::core::compile(..., shapeless = true)`.
    ///
    /// Output layout:
    /// - When `offsets.is_some()` (solo with RoPE): `[k0, v0, ..., k_{L-1}, v_{L-1}]` (`2 * L`)
    /// - When `offsets.is_none()` and `use_merged_kv && L > 1` (batched unroped):
    ///   `[all_normed_k ([1, L*HK, T, D]), v0, ..., v_{L-1}]` (`1 + L`)
    /// - Otherwise (`offsets.is_none()`): `[normed_k_0, v0, ..., normed_k_{L-1}, v_{L-1}]` (`2 * L`)
    fn project_context_layers_for_compiled(
        &self,
        fused: &MxArray,
        offsets: Option<&MxArray>,
        use_merged_kv: bool,
    ) -> Result<Vec<MxArray>> {
        let num_layers = self.layers.len();
        if num_layers == 0 {
            return Ok(Vec::new());
        }
        if use_merged_kv && let Some(context_kv) = self.context_kv.as_ref() {
            let first = &self.layers[0];
            let kv_width = first.attention.num_kv_heads * first.attention.head_dim;
            let bounds: Vec<i64> = (1..2 * num_layers as i64).map(|i| i * kv_width).collect();
            let parts = context_kv.forward(fused)?.split_sections(&bounds, -1)?;
            let mut keys = Vec::with_capacity(num_layers);
            let mut values = Vec::with_capacity(num_layers);
            for (layer, pair) in self.layers.iter().zip(parts.as_chunks::<2>().0) {
                let attn = &layer.attention;
                let k_normed = attn
                    .k_norm
                    .forward(&pair[0].reshape(&[1, -1, attn.num_kv_heads, attn.head_dim])?)?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                keys.push(k_normed);
                let v_out = pair[1]
                    .reshape(&[1, -1, attn.num_kv_heads, attn.head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                values.push(v_out);
            }
            if let Some(offsets_arr) = offsets {
                let all_k = if num_layers == 1 {
                    keys.remove(0)
                } else {
                    MxArray::concatenate_many(keys.iter().collect(), Some(1))?
                };
                let roped = first
                    .attention
                    .rope
                    .forward_with_offsets(&all_k, offsets_arr)?;
                let roped_layers = if num_layers == 1 {
                    vec![roped]
                } else {
                    let head_bounds: Vec<i64> = (1..num_layers as i64)
                        .map(|i| i * first.attention.num_kv_heads)
                        .collect();
                    roped.split_sections(&head_bounds, 1)?
                };
                let mut out = Vec::with_capacity(num_layers * 2);
                for (k, v) in roped_layers.into_iter().zip(values) {
                    out.push(k);
                    out.push(v);
                }
                return Ok(out);
            }
            if num_layers > 1 {
                let all_normed_k = MxArray::concatenate_many(keys.iter().collect(), Some(1))?;
                let mut out = Vec::with_capacity(1 + num_layers);
                out.push(all_normed_k);
                out.extend(values);
                return Ok(out);
            }
            return Ok(vec![keys.remove(0), values.remove(0)]);
        }

        let mut out = Vec::with_capacity(num_layers * 2);
        for layer in &self.layers {
            let attn = &layer.attention;
            let k_raw = attn.k_proj.forward(fused)?;
            let k_normed = attn
                .k_norm
                .forward(&k_raw.reshape(&[1, -1, attn.num_kv_heads, attn.head_dim])?)?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_out = match offsets {
                Some(offsets_arr) => attn.rope.forward_with_offsets(&k_normed, offsets_arr)?,
                None => k_normed,
            };
            let v_raw = attn.v_proj.forward(fused)?;
            let v_out = v_raw
                .reshape(&[1, -1, attn.num_kv_heads, attn.head_dim])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            out.push(k_out);
            out.push(v_out);
        }
        Ok(out)
    }

    /// Per-token-RoPE context K/V projection over `[1, total_keep, H]` fused
    /// rows and `[total_keep]` Int32 `token_offsets` for shapeless batched
    /// multi-lane context append.
    ///
    /// Keeps `k_norm` output in row-contiguous `[1, total_keep, HK, D]` layout,
    /// concatenates all layers on axis 2 (`[1, total_keep, L*HK, D]`) when
    /// `use_merged_kv` and all layers share identical RoPE parameters, reshapes
    /// zero-copy to `[total_keep, L*HK, 1, D]`, applies ONE `RoPE` dispatch
    /// with per-token offsets `[total_keep]`, and returns `[k0, v0, ..., k_{L-1}, v_{L-1}]`
    /// where every `k_i` / `v_i` has shape `[1, HK, total_keep, D]`.
    fn project_context_layers_per_token_rope(
        &self,
        fused: &MxArray,
        token_offsets: &MxArray,
        use_merged_kv: bool,
    ) -> Result<Vec<MxArray>> {
        let num_layers = self.layers.len();
        if num_layers == 0 {
            return Ok(Vec::new());
        }
        let first = &self.layers[0];
        let uniform_rope = self.layers.iter().all(|l| {
            l.attention.rope.dims() == first.attention.rope.dims()
                && l.attention.rope.traditional() == first.attention.rope.traditional()
                && l.attention.rope.base() == first.attention.rope.base()
                && l.attention.rope.scale() == first.attention.rope.scale()
                && !l.attention.rope.has_custom_freqs()
        });
        if use_merged_kv && let Some(context_kv) = self.context_kv.as_ref() {
            let kv_width = first.attention.num_kv_heads * first.attention.head_dim;
            let bounds: Vec<i64> = (1..2 * num_layers as i64).map(|i| i * kv_width).collect();
            let parts = context_kv.forward(fused)?.split_sections(&bounds, -1)?;
            let mut keys = Vec::with_capacity(num_layers);
            let mut values = Vec::with_capacity(num_layers);
            for (layer, pair) in self.layers.iter().zip(parts.as_chunks::<2>().0) {
                let attn = &layer.attention;
                let k_normed = attn.k_norm.forward(&pair[0].reshape(&[
                    1,
                    -1,
                    attn.num_kv_heads,
                    attn.head_dim,
                ])?)?;
                keys.push(k_normed);
                let v_out = pair[1]
                    .reshape(&[1, -1, attn.num_kv_heads, attn.head_dim])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                values.push(v_out);
            }
            if num_layers == 1 {
                let k_tok = keys.remove(0).reshape(&[
                    -1,
                    first.attention.num_kv_heads,
                    1,
                    first.attention.head_dim,
                ])?;
                let k_roped = first
                    .attention
                    .rope
                    .forward_with_offsets(&k_tok, token_offsets)?
                    .transpose(Some(&[2, 1, 0, 3]))?;
                return Ok(vec![k_roped, values.remove(0)]);
            }
            if uniform_rope {
                let all_k = MxArray::concatenate_many(keys.iter().collect(), Some(2))?;
                let all_k_tok = all_k.reshape(&[
                    -1,
                    num_layers as i64 * first.attention.num_kv_heads,
                    1,
                    first.attention.head_dim,
                ])?;
                let roped = first
                    .attention
                    .rope
                    .forward_with_offsets(&all_k_tok, token_offsets)?
                    .transpose(Some(&[2, 1, 0, 3]))?;
                let head_bounds: Vec<i64> = (1..num_layers as i64)
                    .map(|i| i * first.attention.num_kv_heads)
                    .collect();
                let roped_layers = roped.split_sections(&head_bounds, 1)?;
                let mut out = Vec::with_capacity(num_layers * 2);
                for (k, v) in roped_layers.into_iter().zip(values) {
                    out.push(k);
                    out.push(v);
                }
                return Ok(out);
            }
            let mut out = Vec::with_capacity(num_layers * 2);
            for (layer, (k_normed, v_out)) in self.layers.iter().zip(keys.into_iter().zip(values)) {
                let attn = &layer.attention;
                let k_tok = k_normed.reshape(&[-1, attn.num_kv_heads, 1, attn.head_dim])?;
                let k_roped = attn
                    .rope
                    .forward_with_offsets(&k_tok, token_offsets)?
                    .transpose(Some(&[2, 1, 0, 3]))?;
                out.push(k_roped);
                out.push(v_out);
            }
            return Ok(out);
        }

        let mut out = Vec::with_capacity(num_layers * 2);
        for layer in &self.layers {
            let attn = &layer.attention;
            let k_raw = attn.k_proj.forward(fused)?;
            let k_normed = attn.k_norm.forward(&k_raw.reshape(&[
                1,
                -1,
                attn.num_kv_heads,
                attn.head_dim,
            ])?)?;
            let k_tok = k_normed.reshape(&[-1, attn.num_kv_heads, 1, attn.head_dim])?;
            let k_roped = attn
                .rope
                .forward_with_offsets(&k_tok, token_offsets)?
                .transpose(Some(&[2, 1, 0, 3]))?;
            let v_raw = attn.v_proj.forward(fused)?;
            let v_out = v_raw
                .reshape(&[1, -1, attn.num_kv_heads, attn.head_dim])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            out.push(k_roped);
            out.push(v_out);
        }
        Ok(out)
    }

    /// Compiled Metal solo context K/V projection (`project_context` for
    /// `1..=merged_rows` rows), returning `(keys, values)` per layer.
    pub(super) fn project_context_compiled_metal(
        &self,
        fused_context: &MxArray,
        base: i32,
    ) -> Result<Option<Vec<(MxArray, MxArray)>>> {
        if self.compiled.disabled.load(Ordering::Relaxed)
            || !self.execution_policy.compile_draft()
            || crate::accelerator::cuda_ops_available()
            || !unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 }
            || self.layers.is_empty()
        {
            return Ok(None);
        }
        if fused_context.ndim()? != 3 || fused_context.shape_at(0)? != 1 {
            return Ok(None);
        }
        let rows = fused_context.shape_at(1)?;
        if rows < 1 || rows > self.merged_rows() {
            return Ok(None);
        }
        let first = &self.layers[0];
        let uniform_kv = self.layers.iter().all(|l| {
            l.attention.num_kv_heads == first.attention.num_kv_heads
                && l.attention.head_dim == first.attention.head_dim
        });
        let use_merged_kv = self.context_kv.is_some() && uniform_kv;
        if !self.context_weights_materialized(false, use_merged_kv) {
            return Ok(None);
        }
        let shapeless = self.context_projs_shapeless_safe(false, use_merged_kv);
        let offsets = MxArray::from_int32(&[base], &[1])?;
        let fn_id = compiled_context_fn_id(
            self.compiled.id,
            false,
            true,
            use_merged_kv,
            shapeless,
            1,
            0,
        );
        let n_outputs = self.layers.len() * 2;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            self.project_context_layers_for_compiled(&args[0], Some(&args[1]), use_merged_kv)
        };
        let Some(outputs) = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &[fused_context, &offsets],
            n_outputs,
            shapeless,
            false,
            &mut builder,
        )?
        else {
            return Ok(None);
        };
        let mut pairs = Vec::with_capacity(self.layers.len());
        let mut iter = outputs.into_iter();
        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
            pairs.push((k, v));
        }
        Ok(Some(pairs))
    }

    /// Compiled Metal solo `fuse_context` (`concat 5 taps` + `fc` + `hidden_norm`)
    /// plus 5L context K/V projection (`k_proj`/`v_proj` or merged `context_kv` +
    /// `k_norm` + `RoPE`) in ONE shapeless compiled graph invocation (`1..=merged_rows`),
    /// returning both the per-layer `(k, v)` pairs and the already-computed
    /// `fused` (`[1, rows, H]`) tensor with zero extra compute.
    pub(super) fn fuse_and_project_context_compiled_metal(
        &self,
        taps: &[MxArray],
        base: i32,
    ) -> Result<Option<(Vec<(MxArray, MxArray)>, MxArray)>> {
        let num_taps = taps.len();
        if self.compiled.disabled.load(Ordering::Relaxed)
            || !self.execution_policy.compile_draft()
            || crate::accelerator::cuda_ops_available()
            || !unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 }
            || self.layers.is_empty()
            || num_taps == 0
            || num_taps != self.config.target_layers.len()
            || num_taps > 255
        {
            return Ok(None);
        }
        let first_tap = &taps[0];
        if first_tap.ndim()? != 3 || first_tap.shape_at(0)? != 1 {
            return Ok(None);
        }
        let rows = first_tap.shape_at(1)?;
        let width = first_tap.shape_at(2)?;
        let dtype = first_tap.dtype()?;
        if rows < 1 || rows > self.merged_rows() || width <= 0 {
            return Ok(None);
        }
        for tap in &taps[1..] {
            if tap.ndim()? != 3
                || tap.shape_at(0)? != 1
                || tap.shape_at(1)? != rows
                || tap.shape_at(2)? != width
                || tap.dtype()? != dtype
            {
                return Ok(None);
            }
        }
        let first_layer = &self.layers[0];
        let uniform_kv = self.layers.iter().all(|l| {
            l.attention.num_kv_heads == first_layer.attention.num_kv_heads
                && l.attention.head_dim == first_layer.attention.head_dim
        });
        let use_merged_kv = self.context_kv.is_some() && uniform_kv;
        if !self.context_weights_materialized(true, use_merged_kv) {
            return Ok(None);
        }
        let shapeless = self.context_projs_shapeless_safe(true, use_merged_kv);
        let offsets = MxArray::from_int32(&[base], &[1])?;
        let mut inputs: Vec<&MxArray> = Vec::with_capacity(num_taps + 1);
        inputs.extend(taps.iter());
        inputs.push(&offsets);
        let fn_id = compiled_context_fn_id(
            self.compiled.id,
            true,
            true,
            use_merged_kv,
            shapeless,
            1,
            num_taps,
        );
        let n_outputs = self.layers.len() * 2 + 1;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            let tap_refs: Vec<&MxArray> = args[..num_taps].iter().collect();
            let cat = MxArray::concatenate_many(tap_refs, Some(2))?;
            let fused = self.hidden_norm.forward(&self.fc.forward(&cat)?)?;
            let mut out = self.project_context_layers_for_compiled(
                &fused,
                Some(&args[num_taps]),
                use_merged_kv,
            )?;
            out.push(fused);
            Ok(out)
        };
        let Some(mut outputs) = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs,
            n_outputs,
            shapeless,
            false,
            &mut builder,
        )?
        else {
            return Ok(None);
        };
        let fused = outputs.pop().ok_or_else(|| {
            Error::from_reason("compiled solo context graph missing fused output")
        })?;
        let mut pairs = Vec::with_capacity(self.layers.len());
        let mut iter = outputs.into_iter();
        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
            pairs.push((k, v));
        }
        Ok(Some((pairs, fused)))
    }

    /// Compiled Metal batched `fuse_context_batched` + all-layer context K/V
    /// projection + 1-dispatch per-token `RoPE` across `N in 2..=16` lanes
    /// (`total_keep <= 32`) in ONE shapeless compiled graph invocation.
    ///
    /// Returns `Ok(Some((outputs, fused_all)))` where `outputs` holds
    /// `[k_0, v_0, ..., k_{L-1}, v_{L-1}]` (`[1, HK, total_keep, D]` each) and
    /// `fused_all` is the already-computed `[1, total_keep, H]` tensor
    /// returned directly from the compiled graph with zero extra compute.
    pub(super) fn fuse_and_project_context_compiled_batched_metal(
        &self,
        lane_taps: &[&[MxArray]],
        segments: &[(i32, usize)],
    ) -> Result<Option<(Vec<MxArray>, MxArray)>> {
        let n = lane_taps.len();
        let num_taps = self.config.target_layers.len();
        if self.compiled.disabled.load(Ordering::Relaxed)
            || !self.execution_policy.compile_draft()
            || crate::accelerator::cuda_ops_available()
            || !unsafe { sys::mlx_metal_is_available() && sys::mlx_default_device() == 1 }
            || self.layers.is_empty()
            || !(2..=16).contains(&n)
            || segments.len() != n
            || num_taps == 0
            || num_taps > 255
            || self
                .layers
                .iter()
                .any(|l| l.attention.rope.has_custom_freqs())
        {
            return Ok(None);
        }
        let mut total_keep = 0i64;
        let mut expected_width: Option<i64> = None;
        let mut expected_dtype: Option<DType> = None;
        for (taps, &(_, seg_keep)) in lane_taps.iter().zip(segments.iter()) {
            if taps.len() != num_taps {
                return Ok(None);
            }
            let first = &taps[0];
            if first.ndim()? != 3 || first.shape_at(0)? != 1 {
                return Ok(None);
            }
            let lane_rows = first.shape_at(1)?;
            let width = first.shape_at(2)?;
            let dtype = first.dtype()?;
            if lane_rows < 1 || lane_rows != seg_keep as i64 || width <= 0 {
                return Ok(None);
            }
            if let Some(w) = expected_width {
                if w != width {
                    return Ok(None);
                }
            } else {
                expected_width = Some(width);
            }
            if let Some(dt) = expected_dtype {
                if dt != dtype {
                    return Ok(None);
                }
            } else {
                expected_dtype = Some(dtype);
            }
            for tap in &taps[1..] {
                if tap.ndim()? != 3
                    || tap.shape_at(0)? != 1
                    || tap.shape_at(1)? != lane_rows
                    || tap.shape_at(2)? != width
                    || tap.dtype()? != dtype
                {
                    return Ok(None);
                }
            }
            total_keep = total_keep.saturating_add(lane_rows);
        }
        if !(2..=32).contains(&total_keep) {
            return Ok(None);
        }
        let first_layer = &self.layers[0];
        let uniform_kv = self.layers.iter().all(|l| {
            l.attention.num_kv_heads == first_layer.attention.num_kv_heads
                && l.attention.head_dim == first_layer.attention.head_dim
        });
        let use_merged_kv = self.context_kv.is_some() && uniform_kv;
        if !self.context_weights_materialized(true, use_merged_kv) {
            return Ok(None);
        }
        let shapeless = self.context_projs_shapeless_safe(true, use_merged_kv);
        // Avoid combinatorial `(keep_0, ..., keep_{N-1})` cache growth when
        // non-tiled projections cannot replay shapelessly across >1 lanes.
        if !shapeless {
            return Ok(None);
        }
        let mut token_offsets_vals = Vec::with_capacity(total_keep as usize);
        for &(base, keep) in segments {
            for t in 0..keep {
                let Some(pos) = i32::try_from(t).ok().and_then(|dt| base.checked_add(dt)) else {
                    return Ok(None);
                };
                token_offsets_vals.push(pos);
            }
        }
        let token_offsets = MxArray::from_int32(&token_offsets_vals, &[total_keep])?;
        let mut inputs: Vec<&MxArray> = Vec::with_capacity(n * num_taps + 1);
        for taps in lane_taps {
            inputs.extend(taps.iter());
        }
        inputs.push(&token_offsets);
        let n_outputs = self.layers.len() * 2 + 1;
        let fn_id = compiled_context_fn_id(
            self.compiled.id,
            true,
            true,
            use_merged_kv,
            shapeless,
            n,
            num_taps,
        );
        let offsets_arg = n * num_taps;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            let mut lane_concat = Vec::with_capacity(n);
            for lane_idx in 0..n {
                let start = lane_idx * num_taps;
                let refs: Vec<&MxArray> = args[start..start + num_taps].iter().collect();
                lane_concat.push(MxArray::concatenate_many(refs, Some(2))?);
            }
            let stacked = MxArray::concatenate_many(lane_concat.iter().collect(), Some(1))?;
            let fused = self.hidden_norm.forward(&self.fc.forward(&stacked)?)?;
            let mut out = self.project_context_layers_per_token_rope(
                &fused,
                &args[offsets_arg],
                use_merged_kv,
            )?;
            out.push(fused);
            Ok(out)
        };
        let Some(mut outputs) = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &inputs,
            n_outputs,
            shapeless,
            false,
            &mut builder,
        )?
        else {
            return Ok(None);
        };
        let fused_all = outputs.pop().ok_or_else(|| {
            Error::from_reason("compiled batched context graph missing fused output")
        })?;
        Ok(Some((outputs, fused_all)))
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
        let query_base = context.logical_len;
        let (windows, mask_memo) = context.active_windows_and_mask_memo_mut();
        let (start, end, ring_slots) = (windows[0].start, windows[0].end, windows[0].slots());
        // An empty window has no full buffer owner; keep the eager path.
        if start == end
            || windows
                .iter()
                .any(|w| (w.start, w.end, w.slots()) != (start, end, ring_slots))
        {
            return Ok(None);
        }
        let window_size = self.config.sliding_window as i64;
        let mut min_cap = i64::MAX;
        for window in windows.iter() {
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

        let bucket_ctx = if !windows[0].wrapped() {
            cuda_bucketed_ctx_len(start, end, ring_slots, rows, min_cap)
        } else {
            None
        };

        let mask = if let Some(bctx) = bucket_ctx {
            Some(build_bucketed_linear_mask(
                i64::from(query_base),
                rows,
                start,
                end,
                bctx,
                window_size,
                self.config.is_causal,
            )?)
        } else {
            windows[0].block_mask(
                mask_memo,
                query_base,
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
        for window in windows.iter() {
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
    pub fn propose_compiled(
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
                #[cfg(any(test, feature = "test-hooks"))]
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
                let mut confidence = None;
                let anchor = args[0].slice_axis(1, 0, 1)?.reshape(&[1])?;
                let logits = if let Some(head) = draft_head {
                    head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?
                } else if self.compiled.project_proposals_only
                    || crate::accelerator::cuda_ops_available()
                {
                    // Project only the proposal rows (skipping anchor row 0) when
                    // the target opts into proposal-only projection (e.g. Muse-Glimmer
                    // with Metal Q4K/Q6K M=4..8 NAX) or on CUDA.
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
            .active_windows()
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
            .active_windows_mut()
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
    pub fn propose_compiled_embedded(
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
                #[cfg(any(test, feature = "test-hooks"))]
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
                let mut confidence = None;
                let logits = if let Some(head) = draft_head {
                    head.forward_proposal_logits(&hidden, &draft_hidden, 1, 1 + head_rows)?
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
            .active_windows()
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
            .active_windows_mut()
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
    pub fn propose_tree_lattice_compiled(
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
            #[cfg(any(test, feature = "test-hooks"))]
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
            let anchor = args[0].slice_axis(1, 0, 1)?.reshape(&[1])?;
            let logits = if let Some(head) = draft_head {
                head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?
            } else if self.compiled.project_proposals_only
                || crate::accelerator::cuda_ops_available()
            {
                // Project only the proposal rows (skipping anchor row 0) when
                // the target opts into proposal-only projection or on CUDA.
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
            .active_windows()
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
            .active_windows_mut()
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
    pub fn propose_tree_lattice_compiled_embedded(
        &self,
        embedded: &MxArray,
        anchor: u32,
        target_lm_head: EmbeddedLmHead<'_>,
        draft_head: Option<&ResolvedDraftHead>,
        context: &mut DFlash2ContextCache,
    ) -> Result<Option<(MxArray, MxArray)>> {
        self.propose_tree_lattice_compiled_embedded_with_mode(
            embedded,
            anchor,
            target_lm_head,
            draft_head,
            context,
            self.compiled.project_proposals_only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_tree_lattice_compiled_embedded_with_mode(
        &self,
        embedded: &MxArray,
        anchor: u32,
        target_lm_head: EmbeddedLmHead<'_>,
        draft_head: Option<&ResolvedDraftHead>,
        context: &mut DFlash2ContextCache,
        project_proposals_only: bool,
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
        const COMPILED_LATTICE_BIT: u64 = 1u64 << 10;
        const COMPILED_EMBEDDED_BIT: u64 = 1u64 << 12;
        const COMPILED_HAS_DRAFT_HEAD_BIT: u64 = 1u64 << 13;
        const COMPILED_PROPOSALS_ONLY_BIT: u64 = 1u64 << 14;
        let spanned_layout = draft_head.and_then(ResolvedDraftHead::spanned_layout);
        let is_spanned = spanned_layout.is_some();
        let has_draft_head = draft_head.is_some();
        let proposals_only =
            !has_draft_head && (project_proposals_only || crate::accelerator::cuda_ops_available());
        let fn_id = COMPILED_DRAFT_TAG
            | ((self.compiled.id & 0xffff_ffff) << 16)
            | (if over_nax_limit {
                COMPILED_OVER_NAX_BIT
            } else {
                0
            })
            | (if proposals_only {
                COMPILED_PROPOSALS_ONLY_BIT
            } else {
                0
            })
            | (if has_draft_head {
                COMPILED_HAS_DRAFT_HEAD_BIT
            } else {
                0
            })
            | COMPILED_EMBEDDED_BIT
            | ((is_spanned as u64) << 11)
            | COMPILED_LATTICE_BIT
            | ((has_mask as u64) << 9)
            | (rows - 1) as u64;
        let cache_output_at = 2;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            #[cfg(any(test, feature = "test-hooks"))]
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
                // Use `forward_proposal_logits` so Metal NAX tiled `a4g64@t64`
                // keeps its M = 8 `qmm_m8_nax_t64` route on 7-proposal blocks,
                // staying bit-identical with eager `propose_tree_lattice_arrays_embedded`.
                head.forward_proposal_logits(&hidden, &draft_hidden, 1, rows)?
            } else if proposals_only {
                // Project only the `block_size` proposal rows (skipping unused
                // anchor row 0) when the target requests proposal-only logits
                // or on CUDA.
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
            .active_windows()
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
            .active_windows_mut()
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
    pub fn forward_embedded_compiled(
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
            #[cfg(any(test, feature = "test-hooks"))]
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
            .active_windows()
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
            .active_windows_mut()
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
    pub fn forward_embedded_compiled_batched(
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
            let query_base = ctx.logical_len;
            let (windows, mask_memo) = ctx.active_windows_and_mask_memo_mut();
            if windows.len() != num_layers {
                return Ok(None);
            }
            let (start, end, ring_slots) = (windows[0].start, windows[0].end, windows[0].slots());
            if start == end
                || windows
                    .iter()
                    .any(|w| (w.start, w.end, w.slots()) != (start, end, ring_slots))
            {
                return Ok(None);
            }
            let mut min_cap = i64::MAX;
            for window in windows.iter() {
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
            let bucket_ctx = if !windows[0].wrapped() {
                cuda_bucketed_ctx_len(start, end, ring_slots, rows, min_cap)
            } else {
                None
            };
            let mask = if let Some(bctx) = bucket_ctx {
                Some(build_bucketed_linear_mask(
                    i64::from(query_base),
                    rows,
                    start,
                    end,
                    bctx,
                    window_size,
                    self.config.is_causal,
                )?)
            } else {
                windows[0].block_mask(
                    mask_memo,
                    query_base,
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
            for window in windows.iter() {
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
            query_bases.push(query_base);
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
        #[allow(clippy::needless_range_loop)]
        for layer_idx in 0..num_layers {
            for lane_idx in 0..n {
                let window = &contexts[lane_idx].active_windows()[layer_idx];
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
            #[cfg(any(test, feature = "test-hooks"))]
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
                let win = &ctx.active_windows()[layer_idx];
                let (Some(keys), Some(values)) = (&win.keys, &win.values) else {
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
                let win = &mut ctx.active_windows_mut()[layer_idx];
                win.keys = Some(outputs[base].clone());
                win.values = Some(outputs[base + 1].clone());
            }
        }
        Ok(Some(outputs[0].clone()))
    }

    /// Tensor-anchor counterpart to [`CandidateSelector::select_lattice_arrays_batched`]
    /// for compiled multi-lane head+selector graphs: consumes `anchor_ids: [N]` Int32
    /// as a traced graph input (never baking host anchor tokens into the tape) with
    /// exact 0-ULP parity to the eager batched selector.
    fn select_lattice_arrays_batched_tensor(
        &self,
        hidden: &MxArray,
        logits: &MxArray,
        anchor_ids: &MxArray,
        spanned_layout: Option<SpannedVocabLayout>,
    ) -> Result<Vec<(MxArray, MxArray)>> {
        let n = hidden.shape_at(0)? as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_i64 = n as i64;
        let length = hidden.shape_at(1)? as usize;
        let len_i64 = length as i64;
        let top_k = self.selector.top_k;
        let k_i64 = top_k as i64;
        let logits_vocab = logits.shape_at(2)? as usize;
        let active_vocab = self
            .selector
            .valid_vocab_size
            .unwrap_or(self.selector.vocab_size)
            .min(self.selector.vocab_size);
        let logits_sliced;
        let active_logits = if spanned_layout.is_none() && logits_vocab > active_vocab {
            logits_sliced = logits.slice_axis(2, 0, active_vocab as i64)?;
            &logits_sliced
        } else {
            logits
        };
        let logits_dtype = active_logits.dtype()?;
        let (all_candidates, all_unary) = if top_k == 16
            && let Some((ids, values)) = crate::kernels::dflash2::topk16(active_logits)
        {
            let dims = [n_i64, len_i64, k_i64];
            (ids.reshape(&dims)?, values.reshape(&dims)?)
        } else {
            let vocab = active_logits.shape_at(2)?;
            let candidates = active_logits
                .argpartition(-(top_k as i32), Some(-1))?
                .slice_axis(2, vocab - k_i64, vocab)?;
            let unary = active_logits.take_along_axis(&candidates, -1)?;
            (candidates, unary)
        };
        let rank_i64 = self.selector.rank as i64;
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
        let all_projected = self.selector.hidden_projection.forward(hidden)?; // [N, L, rank]

        let softcap = self
            .selector
            .post_softcap
            .filter(|&c| c > 0.0)
            .unwrap_or(0.0);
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
        let has_dense_codebooks = matches!(
            self.selector.predecessor_codebook.raw_view(),
            Some(EmbeddingRawView::Dense(_))
        ) && matches!(
            self.selector.successor_codebook.raw_view(),
            Some(EmbeddingRawView::Dense(_))
        );
        if top_k == 16
            && self.selector.rank == 256
            && (use_cuda || use_metal)
            && has_dense_codebooks
        {
            let predecessor = self.selector.predecessor_codebook.get_weight();
            let successor = self.selector.successor_codebook.get_weight();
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
            .selector
            .successor_codebook
            .forward(&candidate_flat)?
            .reshape(&[n_i64, len_i64, k_i64, rank_i64])?;
        let anchor_embeddings = self
            .selector
            .predecessor_codebook
            .forward(anchor_ids)?
            .reshape(&[n_i64, 1, 1, rank_i64])?
            .broadcast_to(&[n_i64, 1, k_i64, rank_i64])?;
        let predecessors = if length > 1 {
            let prev_ids = all_candidates.slice_axis(1, 0, len_i64 - 1)?;
            let previous = self
                .selector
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
            let unary_native = if unary_4d.dtype()? != logits_dtype {
                unary_4d.astype(logits_dtype)?
            } else {
                unary_4d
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

    /// Compiled multi-lane tree-lattice head + `TopK16` + spanned remap +
    /// `hidden_projection` + per-lane `selector_edges` taking final-normed
    /// `[N, rows, hidden]` BF16 rows and `[N]` anchors (`N in 2..=8`), returning
    /// `N` `(candidates [1, L, K] Int32, scores [L, K, K] Float32)` pairs in ONE
    /// `mlx::core::compile` invocation.
    pub(super) fn select_tree_lattice_head_compiled_batched(
        &self,
        hidden: &MxArray,
        anchors: &[u32],
        target_lm_head: Option<EmbeddedLmHead<'_>>,
        draft_head: Option<&ResolvedDraftHead>,
        project_proposals_only: bool,
    ) -> Result<Option<Vec<(MxArray, MxArray)>>> {
        let n = anchors.len();
        if self.compiled.disabled.load(Ordering::Relaxed)
            || !self.execution_policy.compile_draft()
            || unsafe { sys::mlx_default_device() } != 1
            || self.selector.top_k > 64
            || !(2..=8).contains(&n)
            || hidden.ndim()? != 3
            || hidden.shape_at(0)? as usize != n
            || hidden.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = hidden.shape_at(1)?;
        if !(2..=256).contains(&rows) {
            return Ok(None);
        }
        if !self.selector_and_head_weights_materialized(target_lm_head, draft_head) {
            return Ok(None);
        }
        let spanned_layout = draft_head.and_then(ResolvedDraftHead::spanned_layout);
        let is_spanned = spanned_layout.is_some();
        let has_draft_head = draft_head.is_some();
        let proposals_only =
            !has_draft_head && (project_proposals_only || crate::accelerator::cuda_ops_available());
        let fn_id = compiled_batched_lattice_head_fn_id(
            self.compiled.id,
            n,
            is_spanned,
            has_draft_head,
            proposals_only,
            rows,
        );
        let anchor_vals: Vec<i32> = anchors.iter().map(|&a| a as i32).collect();
        let anchor_ids = MxArray::from_int32(&anchor_vals, &[n as i64])?;
        let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
            let block_hidden = &args[0];
            let anchor_tensor = &args[1];
            let draft_hidden = block_hidden.slice_axis(1, 1, rows)?;
            let draft_logits = if let Some(head) = draft_head {
                head.forward_proposal_logits(block_hidden, &draft_hidden, 1, rows)?
            } else {
                let target_head = target_lm_head.ok_or_else(|| {
                    Error::from_reason("compiled batched lattice head missing target lm_head")
                })?;
                if proposals_only {
                    target_head.forward_logits(&draft_hidden)?
                } else {
                    target_head
                        .forward_logits(block_hidden)?
                        .slice_axis(1, 1, rows)?
                }
            };
            let pairs = self.select_lattice_arrays_batched_tensor(
                &draft_hidden,
                &draft_logits,
                anchor_tensor,
                spanned_layout,
            )?;
            let mut outputs = Vec::with_capacity(n * 2);
            for (cands, scores) in pairs {
                outputs.push(cands);
                outputs.push(scores);
            }
            Ok(outputs)
        };
        let Some(outputs) = crate::compiled_graph::invoke_compiled_graph_with_mode(
            fn_id,
            &[hidden, &anchor_ids],
            n * 2,
            false,
            crate::accelerator::cuda_draft_no_fuse(),
            &mut builder,
        )?
        else {
            return Ok(None);
        };
        let mut pairs = Vec::with_capacity(n);
        let mut iter = outputs.into_iter();
        while let (Some(cands), Some(scores)) = (iter.next(), iter.next()) {
            pairs.push((cands, scores));
        }
        Ok(Some(pairs))
    }
}
