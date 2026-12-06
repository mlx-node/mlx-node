use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use super::{DFlash2Model, EmbeddedLmHead};
use crate::array::{DType, MxArray, MxHandle};
use crate::models::quantized_linear::{LinearProj, QuantizedLinear};

/// Adaptive spanned draft vocabulary for Qwen3.8 (`vocab_size == 248,320`),
/// matching TensorFold `cuda_draft_frame.zig`: `[0, 98_304) U [248_032, 248_320)`.
///
/// Target verification ALWAYS uses the full 248,320-row `lm_head`, so verified
/// tokens are mathematically unchanged. For narrow turns on CUDA, the draft
/// head projects the 64-aligned low span `[0, 98_304)` and the 64-aligned tail
/// tile `[248_000, 248_320)`, drops the leading 32 padding columns, runs top-k
/// over the packed 98,592 columns, and remaps candidate IDs `>= 98_304` by
/// `+149_728` before `edge_scores`. Any prompt or emitted/accepted token in
/// `[98_304, 248_032)` permanently switches the turn back to the full head.
pub(super) const QWEN38_SPANNED_VOCAB_SIZE: i64 = 248_320;
pub(super) const QWEN38_SPANNED_LOW_END: i64 = 98_304;
pub(super) const QWEN38_SPANNED_HIGH_START: i64 = 248_032;
pub(super) const QWEN38_SPANNED_TAIL_TILE_START: i64 = 248_000;

/// Splash `kQwenDraftVocabulary` for Qwen3.8-Flash-Next (`vocab_size == 248_320`):
/// `[0..148_288) U [248_000..248_320)` — 148,608 rows (59.8% of vocab), both
/// spans 64-aligned (`tail_skip_front = 0`, `tail_tile_len = 320`), covering
/// English + code + Chinese + chat/tool/thinking special tokens. Overridable
/// via `MLX_DFLASH2_SPANNED_LOW_END` (e.g. `98304` for EN/code-only turns).
pub(crate) const QWEN4_FLASH_NEXT_SPANNED_LOW_END: i64 = 148_288;
pub(crate) const QWEN4_FLASH_NEXT_SPANNED_TAIL_START: i64 = 248_000;
/// Splash `DFlashDraft::kVocabularyWindow`: sliding window of recent tokens
/// checked to decide narrow spanned vs full wide draft vocabulary.
pub(crate) const SPANNED_VOCAB_WINDOW: usize = 64;

/// Adaptive spanned draft vocabulary for Inkling-2-Mini o200k
/// (`vocab_size == 201,024`, `valid_vocab_size == 200,058`):
/// - `[0, low_end)`: top BPE tokens (`131,072 = 2048 * 64` by default,
///   overridable via `MLX_DFLASH2_SPANNED_LOW_END`, e.g. `98304` or `131072`)
/// - `[199_936, 200_058)`: 64-aligned tail tile `[199_936, 200_064)` (`128`
///   rows = `2 * 64`) covering all 60 special tokens (`199_998..200_058`),
///   slicing off the 6 zero-padding rows `[200_058..200_064)` to keep `122`
///   valid tail columns with zero leading skip.
///
/// Any prompt or emitted/accepted token in `[low_end, 199_936)` permanently
/// switches the turn to the full valid draft head `[0, 200_058)`.
pub(super) const INKLING2_VOCAB_SIZE: i64 = 201_024;
pub(super) const INKLING2_VALID_VOCAB_SIZE: i64 = 200_058;
pub(super) const INKLING2_DEFAULT_LOW_END: i64 = 131_072;
pub(super) const INKLING2_TAIL_TILE_START: i64 = 199_936;
pub(super) const INKLING2_TAIL_TILE_END: i64 = 200_064;

const DRAFT_AF4_GROUP_SIZE: i32 = 64;
const DRAFT_AF4_BITS: i32 = 4;
const DRAFT_AF4_CHUNK_ROWS: i64 = 8_192;

fn env_flag_enabled(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no")
            {
                false
            } else if trimmed.eq_ignore_ascii_case("1")
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("on")
                || trimmed.eq_ignore_ascii_case("yes")
            {
                true
            } else {
                default
            }
        }
        Err(_) => default,
    }
}

/// Geometry of a two-span adaptive draft vocabulary
/// `[0, low_end) U [high_start, valid_vocab_size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpannedVocabLayout {
    pub(crate) vocab_size: i64,
    pub(crate) valid_vocab_size: i64,
    pub(crate) low_end: i64,
    pub(crate) high_start: i64,
    pub(crate) tail_tile_start: i64,
    pub(crate) tail_tile_end: i64,
    pub(crate) tail_skip_front: i64,
    pub(crate) tail_keep_end: i64,
    pub(crate) id_shift: i32,
}

impl SpannedVocabLayout {
    #[inline]
    pub(crate) fn tail_tile_len(self) -> i64 {
        self.tail_tile_end - self.tail_tile_start
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn packed_vocab_size(self) -> i64 {
        self.low_end + (self.tail_keep_end - self.tail_skip_front)
    }

    #[inline]
    pub(crate) fn is_wide_token(self, token: u32) -> bool {
        (self.low_end as u32..self.high_start as u32).contains(&token)
    }
}

pub(super) fn parse_inkling2_spanned_low_end(raw: Option<&str>) -> i64 {
    if let Some(val) = raw
        && let Ok(parsed) = val.trim().parse::<i64>()
        && (64..INKLING2_TAIL_TILE_START).contains(&parsed)
        && parsed % 64 == 0
    {
        return parsed;
    }
    INKLING2_DEFAULT_LOW_END
}

pub(super) fn inkling2_spanned_low_end() -> i64 {
    static LOW_END: OnceLock<i64> = OnceLock::new();
    *LOW_END.get_or_init(|| {
        let raw = std::env::var("MLX_DFLASH2_SPANNED_LOW_END").ok();
        let resolved = parse_inkling2_spanned_low_end(raw.as_deref());
        if let Some(val) = raw
            && val.trim().parse::<i64>().ok() != Some(resolved)
        {
            tracing::warn!(
                "Ignoring invalid MLX_DFLASH2_SPANNED_LOW_END='{}' (expected 64-aligned value in 64..{}); using {}",
                val,
                INKLING2_TAIL_TILE_START,
                resolved,
            );
        }
        resolved
    })
}

pub(crate) fn parse_qwen4_spanned_low_end(raw: Option<&str>) -> i64 {
    if let Some(val) = raw
        && let Ok(parsed) = val.trim().parse::<i64>()
        && (64..QWEN4_FLASH_NEXT_SPANNED_TAIL_START).contains(&parsed)
        && parsed % 64 == 0
    {
        return parsed;
    }
    QWEN4_FLASH_NEXT_SPANNED_LOW_END
}

fn qwen4_spanned_low_end() -> i64 {
    static LOW_END: OnceLock<i64> = OnceLock::new();
    *LOW_END.get_or_init(|| {
        let raw = std::env::var("MLX_DFLASH2_SPANNED_LOW_END").ok();
        let resolved = parse_qwen4_spanned_low_end(raw.as_deref());
        if let Some(val) = raw
            && val.trim().parse::<i64>().ok() != Some(resolved)
        {
            tracing::warn!(
                "Ignoring invalid MLX_DFLASH2_SPANNED_LOW_END='{}' (expected 64-aligned value in 64..{}); using {}",
                val,
                QWEN4_FLASH_NEXT_SPANNED_TAIL_START,
                resolved,
            );
        }
        resolved
    })
}

/// Build Splash's Qwen3.8-Flash-Next spanned draft vocabulary layout:
/// `[0..low_end) U [248_000..248_320)` (`low_end = 148_288` by default,
/// overridable via `MLX_DFLASH2_SPANNED_LOW_END`).
pub(crate) fn qwen4_flash_next_spanned_layout(low_end_override: Option<i64>) -> SpannedVocabLayout {
    let low_end = low_end_override
        .filter(|&v| (64..QWEN4_FLASH_NEXT_SPANNED_TAIL_START).contains(&v) && v % 64 == 0)
        .unwrap_or_else(qwen4_spanned_low_end);
    SpannedVocabLayout {
        vocab_size: QWEN38_SPANNED_VOCAB_SIZE,
        valid_vocab_size: QWEN38_SPANNED_VOCAB_SIZE,
        low_end,
        high_start: QWEN4_FLASH_NEXT_SPANNED_TAIL_START,
        tail_tile_start: QWEN4_FLASH_NEXT_SPANNED_TAIL_START,
        tail_tile_end: QWEN38_SPANNED_VOCAB_SIZE,
        tail_skip_front: 0,
        tail_keep_end: QWEN38_SPANNED_VOCAB_SIZE - QWEN4_FLASH_NEXT_SPANNED_TAIL_START,
        id_shift: (QWEN4_FLASH_NEXT_SPANNED_TAIL_START - low_end) as i32,
    }
}

pub(super) fn spanned_vocab_layout_for(
    vocab_size: usize,
    valid_vocab_size: Option<usize>,
    inkling2_low_end_override: Option<i64>,
) -> Option<SpannedVocabLayout> {
    match vocab_size as i64 {
        QWEN38_SPANNED_VOCAB_SIZE
            if valid_vocab_size.is_none_or(|v| v as i64 == QWEN38_SPANNED_VOCAB_SIZE) =>
        {
            Some(SpannedVocabLayout {
                vocab_size: QWEN38_SPANNED_VOCAB_SIZE,
                valid_vocab_size: QWEN38_SPANNED_VOCAB_SIZE,
                low_end: QWEN38_SPANNED_LOW_END,
                high_start: QWEN38_SPANNED_HIGH_START,
                tail_tile_start: QWEN38_SPANNED_TAIL_TILE_START,
                tail_tile_end: QWEN38_SPANNED_VOCAB_SIZE,
                tail_skip_front: QWEN38_SPANNED_HIGH_START - QWEN38_SPANNED_TAIL_TILE_START,
                tail_keep_end: QWEN38_SPANNED_VOCAB_SIZE - QWEN38_SPANNED_TAIL_TILE_START,
                id_shift: (QWEN38_SPANNED_HIGH_START - QWEN38_SPANNED_LOW_END) as i32,
            })
        }
        INKLING2_VOCAB_SIZE
            if valid_vocab_size.is_none_or(|v| v as i64 == INKLING2_VALID_VOCAB_SIZE) =>
        {
            let low_end = inkling2_low_end_override
                .filter(|&v| (64..INKLING2_TAIL_TILE_START).contains(&v) && v % 64 == 0)
                .unwrap_or_else(inkling2_spanned_low_end);
            Some(SpannedVocabLayout {
                vocab_size: INKLING2_VOCAB_SIZE,
                valid_vocab_size: INKLING2_VALID_VOCAB_SIZE,
                low_end,
                high_start: INKLING2_TAIL_TILE_START,
                tail_tile_start: INKLING2_TAIL_TILE_START,
                tail_tile_end: INKLING2_TAIL_TILE_END,
                tail_skip_front: 0,
                tail_keep_end: INKLING2_VALID_VOCAB_SIZE - INKLING2_TAIL_TILE_START,
                id_shift: (INKLING2_TAIL_TILE_START - low_end) as i32,
            })
        }
        _ => None,
    }
}

#[inline]
pub(crate) fn is_wide_vocab_token_for(vocab_size: usize, token: u32) -> bool {
    spanned_vocab_layout_for(vocab_size, None, None)
        .is_some_and(|layout| layout.is_wide_token(token))
}

#[inline]
#[allow(dead_code)]
pub(crate) fn is_wide_vocab_token(token: u32) -> bool {
    is_wide_vocab_token_for(QWEN38_SPANNED_VOCAB_SIZE as usize, token)
}

pub(super) fn spanned_head_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_enabled("MLX_DFLASH2_SPANNED_HEAD", true))
}

/// Enable draft-only `af4g64` (`bits=4, group_size=64`, tiled into `a4g64@t64`
/// on Metal) `lm_head` quantization for Inkling-2-Mini
/// (`MLX_DFLASH2_DRAFT_LM_HEAD_Q4`, default `1`; `0` uses the target `Q8_0` /
/// `BF16` head directly). Target verification ALWAYS uses the exact lossless
/// target `lm_head`, and Qwen3.8 stays 100% untouched on Metal.
pub(super) fn draft_lm_head_q4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_enabled("MLX_DFLASH2_DRAFT_LM_HEAD_Q4", true))
}

/// On Metal NAX (Apple10+), tiled `a4g64@t64` enters the tensor-op
/// `qmm_m8_nax_t64` kernel at `M = 8..=32`, whereas `M = 2..=7` falls back to
/// scalar `qmv_wide_t64`. When `draft_hidden` has `< 8` rows (solo `B = 1,
/// L = 7`) and `block_hidden` already holds `8` BF16 rows (anchor + 7
/// proposals), projecting `block_hidden` hits `qmm_m8_nax_t64` directly with
/// zero padding copy and slices `start_row..end_row` zero-copy afterwards.
/// Batched calls (`B >= 2`, `M = 14/21/28`) already enter `qmm_m16/m32_nax_t64`
/// directly on `draft_hidden`.
fn should_project_block_for_m8_nax(
    ql: &QuantizedLinear,
    block_hidden: &MxArray,
    draft_hidden: &MxArray,
    start_row: i64,
    end_row: i64,
) -> Result<bool> {
    if !crate::accelerator::metal_ops_available()
        || !ql.is_kquant_tiled()
        || !unsafe { sys::mlx_metal_is_nax_available() }
    {
        return Ok(false);
    }
    if block_hidden.dtype()? != DType::BFloat16 || block_hidden.ndim()? != 3 {
        return Ok(false);
    }
    let batch = block_hidden.shape_at(0)?;
    let block_rows = block_hidden.shape_at(1)?;
    let draft_rows = draft_hidden.shape_at(1)?;
    Ok(batch == 1
        && block_rows == 8
        && draft_rows > 0
        && draft_rows < 8
        && start_row >= 0
        && end_row <= block_rows
        && end_row - start_row == draft_rows)
}

pub(super) fn remap_spanned_candidate_ids(
    candidates: &MxArray,
    layout: SpannedVocabLayout,
) -> Result<MxArray> {
    let split = MxArray::from_int32(&[layout.low_end as i32], &[1])?;
    let shift = MxArray::from_int32(&[layout.id_shift], &[1])?;
    candidates
        .greater_equal(&split)?
        .where_(&candidates.add(&shift)?, candidates)
}

pub(super) struct SpannedDraftHeads {
    /// Weak reference to the target head's packed weight handle so a replaced
    /// head never aliases a stale cached slice view.
    source_weight: Weak<MxHandle>,
    layout: SpannedVocabLayout,
    low: QuantizedLinear,
    tail: QuantizedLinear,
}

/// Project a quantized draft head slice without triggering MLX's FP32 sidecar
/// promotion on Metal affine Q8_0 g32 weights (`Float16` scales/biases with
/// `BFloat16` activations, e.g. `qwen4_exp` zero-RAM spanned Q8_0 fallback).
/// Routes `a4g64@t64` and non-Q8 projections straight to `ql.forward(hidden)`.
fn forward_quantized_head_metal_aware(ql: &QuantizedLinear, hidden: &MxArray) -> Result<MxArray> {
    if !crate::accelerator::cuda_ops_available()
        && crate::accelerator::metal_ops_available()
        && !ql.is_kquant_tiled()
        && ql.grouped_moe_plain_projection()
        && ql.mode() == "affine"
        && ql.bits() == 8
        && ql.group_size() == 32
        && hidden.dtype()? == DType::BFloat16
        && ql.get_scales().dtype()? == DType::Float16
        && let Some(biases) = ql.get_biases()
        && biases.dtype()? == DType::Float16
    {
        let w = ql.get_weight();
        let s = ql.get_scales();
        let shape = hidden.shape()?;
        let k = shape.last().copied().unwrap_or(0);
        let rows = if k > 0 { hidden.size()? as i64 / k } else { 0 };
        let n = w.shape_at(0)?;
        if rows == 1
            && let Some(out) = crate::kernels::qwen4::metal::dense_decode(hidden, w, s, biases)?
        {
            return Ok(out);
        }
        let use_nax = (5..=16).contains(&rows) && (n > 1024 || (n == 1024 && rows > 8));
        if use_nax
            && crate::engine::persistence::compiled_forward_backend_available()
            && let Some(out) = crate::kernels::qwen4::metal::dense_nax(hidden, w, s, biases)?
        {
            return Ok(out);
        }
        if (2..=16).contains(&rows) {
            let flat = hidden.reshape(&[1, rows, k])?;
            if let Some(out) = crate::kernels::qwen4::metal::dense_decode_rows(&flat, w, s, biases)?
            {
                let mut out_shape = shape.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = n;
                }
                return out.reshape(&out_shape);
            }
        }
        if rows > 16 {
            if let Some(out) = crate::kernels::qwen4::metal::dense_prefill(hidden, w, s, biases)? {
                return Ok(out);
            }
            if rows <= 64 {
                let flat = hidden.reshape(&[1, rows, k])?;
                let mut parts = Vec::with_capacity(((rows + 15) / 16) as usize);
                let mut ok = true;
                for start in (0..rows).step_by(16) {
                    let slice = flat.slice_axis(1, start, (start + 16).min(rows))?;
                    let chunk_rows = slice.shape_at(1)?;
                    let chunk_out = if (5..=16).contains(&chunk_rows)
                        && (n > 1024 || (n == 1024 && chunk_rows > 8))
                        && crate::engine::persistence::compiled_forward_backend_available()
                    {
                        crate::kernels::qwen4::metal::dense_nax(&slice, w, s, biases)?
                    } else {
                        None
                    };
                    let chunk_out = match chunk_out {
                        Some(out) => Some(out),
                        None => {
                            crate::kernels::qwen4::metal::dense_decode_rows(&slice, w, s, biases)?
                        }
                    };
                    match chunk_out {
                        Some(out) => parts.push(out),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && !parts.is_empty() {
                    let combined = if parts.len() == 1 {
                        parts.remove(0)
                    } else {
                        MxArray::concatenate_many(parts.iter().collect(), Some(1))?
                    };
                    let mut out_shape = shape.to_vec();
                    if let Some(last) = out_shape.last_mut() {
                        *last = n;
                    }
                    return combined.reshape(&out_shape);
                }
            }
        }
    }
    ql.forward(hidden)
}

impl SpannedDraftHeads {
    #[inline]
    pub(super) fn layout(&self) -> SpannedVocabLayout {
        self.layout
    }

    fn concat_spanned_logits(
        &self,
        low_logits: MxArray,
        tail_raw: MxArray,
        last_axis: usize,
    ) -> Result<MxArray> {
        let tail_logits = if self.layout.tail_skip_front == 0
            && self.layout.tail_keep_end == self.layout.tail_tile_len()
        {
            tail_raw
        } else {
            tail_raw.slice_axis(
                last_axis,
                self.layout.tail_skip_front,
                self.layout.tail_keep_end,
            )?
        };
        MxArray::concatenate(&low_logits, &tail_logits, last_axis as i32)
    }

    /// Project `[B, rows, hidden]` over `[0, low_end) U [high_start, valid_vocab_size)`
    /// -> `[B, rows, packed_vocab_size]`.
    pub(super) fn forward_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        let last_axis = hidden.ndim()?.saturating_sub(1) as usize;
        let (low_logits, tail_raw) = if let Some(mut outs) =
            crate::models::quantized_linear::cuda_kquant_multi_ql(hidden, &[&self.low, &self.tail])?
        {
            let tail = outs.pop().ok_or_else(|| {
                Error::from_reason("spanned draft head multi-projection missing tail")
            })?;
            let low = outs.pop().ok_or_else(|| {
                Error::from_reason("spanned draft head multi-projection missing low")
            })?;
            (low, tail)
        } else {
            (
                forward_quantized_head_metal_aware(&self.low, hidden)?,
                forward_quantized_head_metal_aware(&self.tail, hidden)?,
            )
        };
        self.concat_spanned_logits(low_logits, tail_raw, last_axis)
    }

    /// Project proposal rows `start_row..end_row` of `block_hidden` (with
    /// pre-sliced `draft_hidden`), routing `self.low` through `block_hidden`
    /// (`M = 8`) on Metal NAX so tiled `a4g64@t64` hits `qmm_m8_nax_t64`
    /// instead of scalar `qmv_wide_t64`, then slicing `start_row..end_row`
    /// zero-copy before concatenating with `self.tail` on `draft_hidden`.
    pub(super) fn forward_proposal_logits(
        &self,
        block_hidden: &MxArray,
        draft_hidden: &MxArray,
        start_row: i64,
        end_row: i64,
    ) -> Result<MxArray> {
        if should_project_block_for_m8_nax(
            &self.low,
            block_hidden,
            draft_hidden,
            start_row,
            end_row,
        )? {
            let last_axis = block_hidden.ndim()?.saturating_sub(1) as usize;
            let low_logits = self
                .low
                .forward(block_hidden)?
                .slice_axis(1, start_row, end_row)?;
            let tail_raw = forward_quantized_head_metal_aware(&self.tail, draft_hidden)?;
            return self.concat_spanned_logits(low_logits, tail_raw, last_axis);
        }
        self.forward_logits(draft_hidden)
    }

    #[cfg(test)]
    pub(super) fn low_linear(&self) -> &QuantizedLinear {
        &self.low
    }

    #[cfg(test)]
    pub(super) fn tail_linear(&self) -> &QuantizedLinear {
        &self.tail
    }
}

/// Cached entry for the optional draft-only `af4g64` / `a4g64@t64` `lm_head`:
/// either a materialized head or a failed-source weak sentinel preventing
/// per-cycle retry thrashing when construction falls back to the target head.
pub(super) enum DraftAf4G64CacheEntry {
    Built(Arc<CachedDraftAf4G64>),
    Failed(Weak<MxHandle>),
}

/// Cached draft-only `af4g64` full valid `lm_head` (`[0, padded_valid_rows)`)
/// and its zero-copy spanned views, weak-keyed on the target `lm_head` weight
/// handle so target replacement never aliases stale weights.
pub(super) struct CachedDraftAf4G64 {
    source_weight: Weak<MxHandle>,
    full: QuantizedLinear,
    valid_vocab_size: i64,
    spanned: Option<Arc<SpannedDraftHeads>>,
}

impl CachedDraftAf4G64 {
    /// Resident device bytes occupied by the full packed draft `lm_head`
    /// (`spanned` views are zero-copy row slices of `self.full`).
    pub(super) fn resident_bytes(&self) -> u64 {
        (self.full.get_weight().nbytes() as u64)
            .saturating_add(self.full.get_scales().nbytes() as u64)
            .saturating_add(self.full.get_biases().map_or(0, |b| b.nbytes() as u64))
    }

    /// Project `[B, rows, hidden]` over `[0, valid_vocab_size)` using the
    /// 64-aligned `af4g64` / `a4g64@t64` full valid draft head, slicing off
    /// trailing zero-padding columns so padding tokens can never enter top-k.
    pub(super) fn forward_full_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        let last_axis = hidden.ndim()?.saturating_sub(1);
        let logits = self.full.forward(hidden)?;
        if logits.shape_at(last_axis)? > self.valid_vocab_size {
            logits.slice_axis(last_axis as usize, 0, self.valid_vocab_size)
        } else {
            Ok(logits)
        }
    }

    /// Project proposal rows `start_row..end_row` of `block_hidden` (with
    /// pre-sliced `draft_hidden`), routing through `block_hidden` (`M = 8`) on
    /// Metal NAX so tiled `a4g64@t64` hits `qmm_m8_nax_t64` directly.
    pub(super) fn forward_proposal_logits(
        &self,
        block_hidden: &MxArray,
        draft_hidden: &MxArray,
        start_row: i64,
        end_row: i64,
    ) -> Result<MxArray> {
        if should_project_block_for_m8_nax(
            &self.full,
            block_hidden,
            draft_hidden,
            start_row,
            end_row,
        )? {
            let last_axis = block_hidden.ndim()?.saturating_sub(1);
            let logits = self
                .full
                .forward(block_hidden)?
                .slice_axis(1, start_row, end_row)?;
            if logits.shape_at(last_axis)? > self.valid_vocab_size {
                return logits.slice_axis(last_axis as usize, 0, self.valid_vocab_size);
            }
            return Ok(logits);
        }
        self.forward_full_logits(draft_hidden)
    }

    #[cfg(test)]
    pub(super) fn full_linear(&self) -> &QuantizedLinear {
        &self.full
    }

    #[cfg(test)]
    pub(super) fn spanned_heads(&self) -> Option<&Arc<SpannedDraftHeads>> {
        self.spanned.as_ref()
    }
}

/// Resolved draft LM head override for one proposal call.
#[derive(Clone)]
pub(super) enum ResolvedDraftHead {
    /// Adaptive narrow-vocab spanned head (`[0, low_end) U [high_start, valid_vocab_size)`),
    /// backed by zero-copy slices of either the cached `af4g64` / `a4g64@t64`
    /// draft head (Inkling-2-Mini default) or the target quantized `lm_head`
    /// (CUDA Qwen3.8 or CUDA Inkling-2-Mini with `MLX_DFLASH2_DRAFT_LM_HEAD_Q4=0`).
    Spanned(Arc<SpannedDraftHeads>),
    /// Full valid draft-only `af4g64` / `a4g64@t64` head (`[0, valid_vocab_size)`)
    /// used on wide-vocab turns or when `MLX_DFLASH2_SPANNED_HEAD=0`.
    FullAf4G64(Arc<CachedDraftAf4G64>),
}

impl ResolvedDraftHead {
    #[inline]
    pub(super) fn spanned_layout(&self) -> Option<SpannedVocabLayout> {
        match self {
            Self::Spanned(spanned) => Some(spanned.layout()),
            Self::FullAf4G64(_) => None,
        }
    }

    pub(super) fn forward_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        match self {
            Self::Spanned(spanned) => spanned.forward_logits(hidden),
            Self::FullAf4G64(cached) => cached.forward_full_logits(hidden),
        }
    }

    pub(super) fn forward_proposal_logits(
        &self,
        block_hidden: &MxArray,
        draft_hidden: &MxArray,
        start_row: i64,
        end_row: i64,
    ) -> Result<MxArray> {
        match self {
            Self::Spanned(spanned) => {
                spanned.forward_proposal_logits(block_hidden, draft_hidden, start_row, end_row)
            }
            Self::FullAf4G64(cached) => {
                cached.forward_proposal_logits(block_hidden, draft_hidden, start_row, end_row)
            }
        }
    }
}

/// Quantize a 2D `[rows, K]` BF16 weight chunk into row-major MLX affine Q4/g64
/// and evaluate immediately so the dense chunk is released before the next chunk.
fn quantize_bf16_chunk_af4g64(chunk_bf16: &MxArray) -> Result<(MxArray, MxArray, MxArray)> {
    let mut out_q = std::ptr::null_mut();
    let mut out_s = std::ptr::null_mut();
    let mut out_b = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_quantize(
            chunk_bf16.as_raw_ptr(),
            DRAFT_AF4_GROUP_SIZE,
            DRAFT_AF4_BITS,
            c"affine".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_quantize(affine, bits=4, group_size=64) failed on draft lm_head chunk",
        ));
    }
    let q = MxArray::from_handle(out_q, "dflash2_draft_lm_head_af4_w")?;
    let s = MxArray::from_handle(out_s, "dflash2_draft_lm_head_af4_s")?;
    let b = MxArray::from_handle(out_b, "dflash2_draft_lm_head_af4_b")?;
    MxArray::eval_arrays_with_context(&[&q, &s, &b], "dflash2_draft_lm_head_af4_chunk")?;
    Ok((q, s, b))
}

fn dequantize_target_chunk_bf16(
    target_head: EmbeddedLmHead<'_>,
    start: i64,
    end: i64,
    total_rows: i64,
) -> Result<MxArray> {
    match target_head {
        EmbeddedLmHead::Proj(LinearProj::Standard(lin)) => {
            let w = lin.get_weight();
            let slice = w.slice_axis(0, start, end)?;
            if slice.dtype()? == DType::BFloat16 {
                Ok(slice)
            } else {
                slice.astype(DType::BFloat16)
            }
        }
        EmbeddedLmHead::Proj(LinearProj::Quantized(ql)) | EmbeddedLmHead::Quantized(ql) => {
            let slice_end = if ql.is_kquant_tiled() && end % 64 != 0 {
                ((end + 63) / 64 * 64).min(total_rows)
            } else {
                end
            };
            let sub = ql.slice_rows(start, slice_end)?;
            let mut bf16 = if crate::accelerator::cuda_ops_available()
                && sub.mode() == "affine"
                && sub.bits() == 8
                && sub.group_size() == 32
                && (sub.get_biases().is_some() || sub.is_symmetric_q8())
                && let Some(fast) = crate::kernels::linear::dequant_q8_bf16_cuda(
                    sub.get_weight(),
                    sub.get_scales(),
                    sub.get_biases(),
                )? {
                fast
            } else {
                let deq = sub.dequantized_weight()?;
                if deq.dtype()? == DType::BFloat16 {
                    deq
                } else {
                    deq.astype(DType::BFloat16)?
                }
            };
            if slice_end > end {
                bf16 = bf16.slice_axis(0, 0, end - start)?;
            }
            Ok(bf16)
        }
    }
}

fn target_head_weight_handle(target_head: EmbeddedLmHead<'_>) -> Option<Arc<MxHandle>> {
    match target_head {
        EmbeddedLmHead::Proj(LinearProj::Standard(lin)) => {
            if lin.get_bias().is_some() {
                return None;
            }
            Some(Arc::clone(&lin.get_weight().handle))
        }
        EmbeddedLmHead::Proj(LinearProj::Quantized(ql)) | EmbeddedLmHead::Quantized(ql) => {
            if !ql.grouped_moe_plain_projection() || ql.mode() == "sym8" {
                return None;
            }
            Some(Arc::clone(&ql.get_weight().handle))
        }
    }
}

fn target_head_row_count(target_head: EmbeddedLmHead<'_>) -> Result<i64> {
    match target_head {
        EmbeddedLmHead::Proj(LinearProj::Standard(lin)) => lin.get_weight().shape_at(0),
        EmbeddedLmHead::Proj(LinearProj::Quantized(ql)) | EmbeddedLmHead::Quantized(ql) => {
            ql.get_weight().shape_at(0)
        }
    }
}

/// Build a draft-only `af4g64` (`bits=4, group_size=64`, BF16 scales/biases)
/// full valid head covering `[0, valid_vocab_size)` (zero-padded to a multiple
/// of 64 rows) in `chunk_rows`-row chunks so transient peak memory stays
/// bounded, promoted to CUDA `device == 0` when on CUDA, together with
/// optional zero-copy spanned views.
///
/// Keeps row-major `"affine"` layout; production Metal resolution calls
/// [`build_draft_af4g64_head_impl`] with `tile_for_metal = true` so the packed
/// head and its zero-copy spanned views run in the `a4g64@t64` Metal layout.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn build_draft_af4g64_head(
    target_head: EmbeddedLmHead<'_>,
    valid_vocab_size: i64,
    hidden_size: i64,
    spanned_layout: Option<SpannedVocabLayout>,
    chunk_rows: i64,
) -> Result<Option<Arc<CachedDraftAf4G64>>> {
    build_draft_af4g64_head_impl(
        target_head,
        valid_vocab_size,
        hidden_size,
        spanned_layout,
        chunk_rows,
        false,
    )
}

fn build_draft_af4g64_head_impl(
    target_head: EmbeddedLmHead<'_>,
    valid_vocab_size: i64,
    hidden_size: i64,
    spanned_layout: Option<SpannedVocabLayout>,
    chunk_rows: i64,
    tile_for_metal: bool,
) -> Result<Option<Arc<CachedDraftAf4G64>>> {
    let Some(source_handle) = target_head_weight_handle(target_head) else {
        return Ok(None);
    };
    if valid_vocab_size <= 0
        || hidden_size <= 0
        || hidden_size % i64::from(DRAFT_AF4_GROUP_SIZE) != 0
        || chunk_rows <= 0
        || chunk_rows % 64 != 0
    {
        return Ok(None);
    }
    let total_rows = target_head_row_count(target_head)?;
    if total_rows < valid_vocab_size {
        return Ok(None);
    }
    let padded_valid_rows = ((valid_vocab_size + 63) / 64) * 64;
    let pad_rows = padded_valid_rows - valid_vocab_size;

    let started = Instant::now();
    let num_chunks = ((valid_vocab_size + chunk_rows - 1) / chunk_rows) as usize;
    let mut q_chunks = Vec::with_capacity(num_chunks);
    let mut s_chunks = Vec::with_capacity(num_chunks);
    let mut b_chunks = Vec::with_capacity(num_chunks);

    let mut start = 0i64;
    while start < valid_vocab_size {
        let end = (start + chunk_rows).min(valid_vocab_size);
        let mut chunk_bf16 = dequantize_target_chunk_bf16(target_head, start, end, total_rows)?;
        if chunk_bf16.shape_at(1)? != hidden_size {
            return Ok(None);
        }
        if end == valid_vocab_size && pad_rows > 0 {
            let zeros = MxArray::zeros(&[pad_rows, hidden_size], Some(DType::BFloat16))?;
            chunk_bf16 = MxArray::concatenate(&chunk_bf16, &zeros, 0)?;
        }
        let (q, s, b) = quantize_bf16_chunk_af4g64(&chunk_bf16)?;
        drop(chunk_bf16);
        q_chunks.push(q);
        s_chunks.push(s);
        b_chunks.push(b);
        start = end;
    }

    let (weight, scales, biases) = if q_chunks.len() == 1 {
        (
            q_chunks
                .pop()
                .ok_or_else(|| Error::from_reason("empty af4g64 weight chunks"))?,
            s_chunks
                .pop()
                .ok_or_else(|| Error::from_reason("empty af4g64 scales chunks"))?,
            b_chunks
                .pop()
                .ok_or_else(|| Error::from_reason("empty af4g64 biases chunks"))?,
        )
    } else {
        let w = MxArray::concatenate_many(q_chunks.iter().collect(), Some(0))?;
        let s = MxArray::concatenate_many(s_chunks.iter().collect(), Some(0))?;
        let b = MxArray::concatenate_many(b_chunks.iter().collect(), Some(0))?;
        (w, s, b)
    };

    let mut full = QuantizedLinear::new(
        weight,
        scales,
        Some(biases),
        None,
        DRAFT_AF4_GROUP_SIZE,
        DRAFT_AF4_BITS,
        "affine".to_string(),
    );
    full.eval_packed_arrays("dflash2_draft_lm_head_af4_full")?;
    drop(q_chunks);
    drop(s_chunks);
    drop(b_chunks);
    full.ensure_cuda_device()?;
    if tile_for_metal
        && crate::models::quant_dispatch::kquant_tiled_enabled()
        && crate::models::quant_dispatch::kquant_tileable(padded_valid_rows, hidden_size)
        && !full.tile_kquant_layout_any_shape()?
    {
        tracing::warn!(
            "DFlash2 draft-only af4g64 lm_head [{}, {}] did not tile to a4g64@t64; keeping row-major affine",
            padded_valid_rows,
            hidden_size,
        );
    }

    let source_weight = Arc::downgrade(&source_handle);
    let spanned = if let Some(layout) = spanned_layout
        && layout.tail_tile_end <= padded_valid_rows
        && layout.low_end > 0
        && layout.low_end < layout.tail_tile_start
        && (!full.is_kquant_tiled()
            || (layout.low_end % 64 == 0
                && layout.tail_tile_start % 64 == 0
                && layout.tail_tile_end % 64 == 0))
    {
        let low = full.slice_rows(0, layout.low_end)?;
        let tail = full.slice_rows(layout.tail_tile_start, layout.tail_tile_end)?;
        // Materialize zero-copy slice views once before any compiled graph
        // captures them, so no `Slice` producer ops bake into the replay tape.
        low.eval_packed_arrays("dflash2_spanned_af4_low_head")?;
        tail.eval_packed_arrays("dflash2_spanned_af4_tail_head")?;
        Some(Arc::new(SpannedDraftHeads {
            source_weight: source_weight.clone(),
            layout,
            low,
            tail,
        }))
    } else {
        None
    };

    let cached = Arc::new(CachedDraftAf4G64 {
        source_weight,
        full,
        valid_vocab_size,
        spanned,
    });
    let bytes = cached.resident_bytes();
    tracing::info!(
        "DFlash2 draft-only {} lm_head built in {:.1}ms (rows={}/{}, hidden={}, {:.1} MiB, spanned_low={:?})",
        cached.full.mode(),
        started.elapsed().as_secs_f64() * 1000.0,
        valid_vocab_size,
        padded_valid_rows,
        hidden_size,
        bytes as f64 / (1024.0 * 1024.0),
        cached.spanned.as_ref().map(|s| s.layout.low_end),
    );

    Ok(Some(cached))
}

#[cfg(test)]
type DraftAf4BuildHook = Box<
    dyn Fn(
        EmbeddedLmHead<'_>,
        SpannedVocabLayout,
        i64,
        bool,
    ) -> Result<Option<Arc<CachedDraftAf4G64>>>,
>;

#[cfg(test)]
thread_local! {
    /// Test-only thread-local hook replacing `build_draft_af4g64_head_impl`
    /// inside `DFlash2Model::draft_af4g64_head` so unit tests can exercise
    /// eager prebuild budgeting, idempotency, drop cleanup, and fail-soft
    /// negative caching without allocating a full 201k-row matrix.
    static TEST_DRAFT_AF4_BUILD_HOOK: std::cell::RefCell<Option<DraftAf4BuildHook>> =
        const { std::cell::RefCell::new(None) };
}

impl DFlash2Model {
    /// Opt this `DFlash2Model` into Qwen3.8-Flash-Next's fast draft `lm_head`:
    /// - Draft-only Q4 `a4g64@t64` head (341 MiB full, 204 MiB spanned read,
    ///   with `M = 8` NAX trick on solo blocks), automatically falling back to
    ///   zero-RAM spanned Q8_0 if Q4 is disabled or KV-budget evicted.
    /// - Splash's 59.8% spanned vocabulary `[0..148_288) U [248_000..248_320)`
    ///   (overridable via `MLX_DFLASH2_SPANNED_LOW_END`).
    /// - 64-token sliding window (`SPANNED_VOCAB_WINDOW`) for wide-vocab recovery.
    #[allow(dead_code)]
    pub(crate) fn configure_qwen4_flash_next_draft_head(&mut self) {
        self.invalidate_compiled();
        self.compiled.draft_af4g64_opt_in = true;
        self.compiled.spanned_layout_override = Some(qwen4_flash_next_spanned_layout(None));
        self.compiled.spanned_sliding_window = true;
    }

    #[cfg(test)]
    pub(crate) fn configure_qwen4_flash_next_draft_head_with_layout(
        &mut self,
        layout: SpannedVocabLayout,
    ) {
        self.invalidate_compiled();
        self.compiled.draft_af4g64_opt_in = true;
        self.compiled.spanned_layout_override = Some(layout);
        self.compiled.spanned_sliding_window = true;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn is_draft_af4g64_opt_in(&self) -> bool {
        self.compiled.draft_af4g64_opt_in
    }

    #[inline]
    pub(super) fn effective_spanned_layout(&self) -> Option<SpannedVocabLayout> {
        self.compiled.spanned_layout_override.or_else(|| {
            spanned_vocab_layout_for(self.config.vocab_size, self.config.valid_vocab_size, None)
        })
    }

    /// True when Metal draft proposals vary by `wide_vocab` (either Inkling-2-Mini's
    /// Q4 spanned head or an opted-in target such as `qwen4_exp` Flash Next, which
    /// uses Q4 spanned or zero-RAM Q8_0 spanned fallback on narrow turns).
    #[inline]
    pub(super) fn has_spanned_metal_head(&self) -> bool {
        if !crate::accelerator::metal_ops_available() || !spanned_head_enabled() {
            return false;
        }
        if self.compiled.draft_af4g64_opt_in {
            return self.effective_spanned_layout().is_some();
        }
        self.config.vocab_size == INKLING2_VOCAB_SIZE as usize && draft_lm_head_q4_enabled()
    }

    /// Effective `wide_vocab` decision for one lane: checks the 64-token sliding
    /// window when `spanned_sliding_window` is enabled (`qwen4_exp`), else uses
    /// the latched `context.wide_vocab()` flag (`qwen3_5` / `inkling2`).
    #[inline]
    pub(super) fn context_wide_vocab(
        &self,
        context: &super::cache::DFlash2ContextCache,
        anchor: u32,
    ) -> bool {
        if self.compiled.spanned_sliding_window
            && let Some(layout) = self.effective_spanned_layout()
        {
            return context.wide_vocab_window(layout, anchor);
        }
        context.wide_vocab()
    }

    /// Eagerly build and cache the optional draft-only `af4g64` / `a4g64@t64`
    /// `lm_head` before KV pool sizing so its resident bytes are present in
    /// `live_memory()` and accounted in `self.weight_bytes`.
    ///
    /// Idempotent when called repeatedly for the same `target_lm_head` (and
    /// safe across `invalidate_compiled()` / head replacement), and fail-soft:
    /// returns `0` when disabled, inapplicable, or if optional Q4 construction
    /// falls back to the target `lm_head`.
    pub(crate) fn prebuild_draft_af4g64_head(&mut self, target_lm_head: &LinearProj) -> u64 {
        self.prebuild_draft_af4g64_head_inner(EmbeddedLmHead::Proj(target_lm_head))
    }

    /// [`QuantizedLinear`] counterpart to [`Self::prebuild_draft_af4g64_head`]
    /// for targets whose resident `output.weight` is exposed directly as a
    /// [`QuantizedLinear`] (e.g. `qwen4_exp` Flash Next).
    #[allow(dead_code)]
    pub(crate) fn prebuild_draft_af4g64_head_from_qlinear(
        &mut self,
        target_lm_head: &QuantizedLinear,
    ) -> u64 {
        self.prebuild_draft_af4g64_head_inner(EmbeddedLmHead::Quantized(target_lm_head))
    }

    fn prebuild_draft_af4g64_head_inner(&mut self, target_lm_head: EmbeddedLmHead<'_>) -> u64 {
        let new_bytes = self
            .draft_af4g64_head(target_lm_head)
            .ok()
            .flatten()
            .map_or(0, |built| built.resident_bytes());
        let prev_bytes = self
            .compiled
            .draft_af4g64_accounted_bytes
            .swap(new_bytes, Ordering::Relaxed);
        self.weight_bytes = self
            .weight_bytes
            .saturating_sub(prev_bytes)
            .saturating_add(new_bytes);
        new_bytes
    }

    /// True when the optional draft-only `af4g64` / `a4g64@t64` `lm_head` is
    /// currently materialized and resident in this model's cache.
    pub fn has_prebuilt_draft_af4g64_head(&self) -> bool {
        self.compiled
            .draft_af4g64
            .lock()
            .ok()
            .is_some_and(|guard| matches!(guard.as_ref(), Some(DraftAf4G64CacheEntry::Built(_))))
    }

    /// Permanently disable and immediately evict any cached optional draft-only
    /// `af4g64` / `a4g64@t64` `lm_head` on this `DFlash2Model` instance (e.g.
    /// when startup KV planning needs the ~247 MiB headroom to keep DFlash2
    /// active using the target `lm_head`). Returns reclaimed bytes and updates
    /// `self.weight_bytes`.
    pub(crate) fn disable_draft_af4g64_head(&mut self) -> u64 {
        self.compiled
            .draft_af4g64_disabled
            .store(true, Ordering::Relaxed);
        let dropped_bytes = self
            .compiled
            .draft_af4g64
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
            .map_or(0, |entry| match entry {
                DraftAf4G64CacheEntry::Built(cached) => cached.resident_bytes(),
                DraftAf4G64CacheEntry::Failed(_) => 0,
            });
        let prev_accounted = self
            .compiled
            .draft_af4g64_accounted_bytes
            .swap(0, Ordering::Relaxed);
        self.weight_bytes = self.weight_bytes.saturating_sub(prev_accounted);
        prev_accounted.max(dropped_bytes)
    }

    /// Return cached draft-only `af4g64` `[0, 200_064)` head (tiled as
    /// `a4g64@t64` on Metal, row-major `affine` on CUDA, with zero-copy
    /// spanned views) for Inkling-2-Mini, or `None` when disabled, for
    /// non-Inkling-2-Mini models (Qwen3.8 stays 100% untouched), or if
    /// optional construction failed and fell back to the exact target `lm_head`.
    fn draft_af4g64_head(
        &self,
        target_head: EmbeddedLmHead<'_>,
    ) -> Result<Option<Arc<CachedDraftAf4G64>>> {
        if self.compiled.draft_af4g64_disabled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let cuda = crate::accelerator::cuda_ops_available();
        let metal = crate::accelerator::metal_ops_available();
        if (!cuda && !metal) || !draft_lm_head_q4_enabled() {
            return Ok(None);
        }
        let Some(layout) = self.effective_spanned_layout() else {
            return Ok(None);
        };
        // Only Inkling-2-Mini and opted-in targets (e.g. `qwen4_exp` Flash Next)
        // build a draft-only af4g64 lm_head; Qwen3.8 (`qwen3_5`) keeps its exact
        // zero-extra-RAM Tiled64 / Q8_0 behavior unchanged on Metal.
        if layout.vocab_size != INKLING2_VOCAB_SIZE && !self.compiled.draft_af4g64_opt_in {
            return Ok(None);
        }
        let hidden = self.config.hidden_size as i64;
        if hidden < 1024 || hidden % 256 != 0 {
            return Ok(None);
        }
        let Some(source_handle) = target_head_weight_handle(target_head) else {
            return Ok(None);
        };
        if let Ok(guard) = self.compiled.draft_af4g64.lock()
            && let Some(entry) = guard.as_ref()
        {
            match entry {
                DraftAf4G64CacheEntry::Built(cached)
                    if cached
                        .source_weight
                        .upgrade()
                        .is_some_and(|src| Arc::ptr_eq(&src, &source_handle)) =>
                {
                    return Ok(Some(Arc::clone(cached)));
                }
                DraftAf4G64CacheEntry::Failed(failed_source)
                    if failed_source
                        .upgrade()
                        .is_some_and(|src| Arc::ptr_eq(&src, &source_handle)) =>
                {
                    return Ok(None);
                }
                _ => {}
            }
        }
        let tile_for_metal = metal && crate::models::quant_dispatch::kquant_tiled_enabled();
        #[cfg(test)]
        let build_res = TEST_DRAFT_AF4_BUILD_HOOK.with(|hook| {
            hook.borrow()
                .as_ref()
                .map(|f| f(target_head, layout, hidden, tile_for_metal))
        });
        #[cfg(test)]
        let build_res = build_res.unwrap_or_else(|| {
            build_draft_af4g64_head_impl(
                target_head,
                layout.valid_vocab_size,
                hidden,
                Some(layout),
                DRAFT_AF4_CHUNK_ROWS,
                tile_for_metal,
            )
        });
        #[cfg(not(test))]
        let build_res = build_draft_af4g64_head_impl(
            target_head,
            layout.valid_vocab_size,
            hidden,
            Some(layout),
            DRAFT_AF4_CHUNK_ROWS,
            tile_for_metal,
        );
        let built = match build_res {
            Ok(Some(built)) => built,
            Ok(None) => return Ok(None),
            Err(err) => {
                tracing::warn!(
                    "DFlash2 optional draft-only af4g64 lm_head build failed ({err}); falling back to target lm_head"
                );
                if let Ok(mut guard) = self.compiled.draft_af4g64.lock() {
                    *guard = Some(DraftAf4G64CacheEntry::Failed(Arc::downgrade(
                        &source_handle,
                    )));
                }
                return Ok(None);
            }
        };
        if let Ok(mut guard) = self.compiled.draft_af4g64.lock() {
            *guard = Some(DraftAf4G64CacheEntry::Built(Arc::clone(&built)));
        }
        Ok(Some(built))
    }

    /// Return cached materialized zero-copy spanned views of a quantized target
    /// `lm_head` (`Tiled64` K-quant, CUDA affine Q8_0 g32, or CUDA affine Q4 g64),
    /// or `None` for dense, unsupported, or unconfigured vocabularies.
    pub(super) fn spanned_draft_heads_ql(
        &self,
        ql: &QuantizedLinear,
    ) -> Result<Option<Arc<SpannedDraftHeads>>> {
        let Some(layout) = self.effective_spanned_layout() else {
            return Ok(None);
        };
        let cuda_affine_q8 = crate::accelerator::cuda_ops_available()
            && ql.mode() == "affine"
            && ql.bits() == 8
            && ql.group_size() == 32;
        let cuda_affine_q4 = crate::accelerator::cuda_ops_available()
            && ql.mode() == "affine"
            && ql.bits() == 4
            && ql.group_size() == 64;
        let cuda_rowmajor_kquant = crate::accelerator::cuda_ops_available()
            && !ql.is_kquant_tiled()
            && matches!(
                crate::models::quant_dispatch::split_kquant_layout(ql.mode()).0,
                "q3k" | "q4k" | "q5k" | "q6k" | "iq4nl" | "iq4xs"
            );
        let metal_opt_in_affine_q8 = crate::accelerator::metal_ops_available()
            && self.compiled.draft_af4g64_opt_in
            && ql.mode() == "affine"
            && ql.bits() == 8
            && ql.group_size() == 32;
        let weight_rows = ql.get_weight().shape_at(0)?;
        let rows_ok = if layout.vocab_size == QWEN38_SPANNED_VOCAB_SIZE
            && self.compiled.spanned_layout_override.is_none()
        {
            weight_rows == layout.vocab_size
        } else {
            weight_rows >= layout.tail_tile_end
        };
        if (!ql.is_kquant_tiled()
            && !cuda_affine_q8
            && !cuda_affine_q4
            && !cuda_rowmajor_kquant
            && !metal_opt_in_affine_q8)
            || !rows_ok
        {
            return Ok(None);
        }
        let weight_handle = &ql.get_weight().handle;
        if let Ok(guard) = self.compiled.spanned_heads.lock()
            && let Some(cached) = guard.as_ref()
            && cached.layout == layout
            && cached
                .source_weight
                .upgrade()
                .is_some_and(|src| Arc::ptr_eq(&src, weight_handle))
        {
            return Ok(Some(Arc::clone(cached)));
        }
        let Ok(low) = ql.slice_rows(0, layout.low_end) else {
            return Ok(None);
        };
        let Ok(tail) = ql.slice_rows(layout.tail_tile_start, layout.tail_tile_end) else {
            return Ok(None);
        };
        // Materialize the zero-copy slice views once before any compiled graph
        // captures them, so no `Slice` producer ops bake into the replay tape.
        low.eval_packed_arrays("dflash2_spanned_low_head")?;
        tail.eval_packed_arrays("dflash2_spanned_tail_head")?;
        let built = Arc::new(SpannedDraftHeads {
            source_weight: Arc::downgrade(weight_handle),
            layout,
            low,
            tail,
        });
        if let Ok(mut guard) = self.compiled.spanned_heads.lock() {
            *guard = Some(Arc::clone(&built));
        }
        Ok(Some(built))
    }

    /// Resolve the active draft LM head override for one proposal call:
    /// - Inkling-2-Mini on Metal (`a4g64@t64`) and CUDA (`af4g64`) with
    ///   `MLX_DFLASH2_DRAFT_LM_HEAD_Q4=1` (default): uses zero-copy spanned
    ///   views of the cached 4-bit draft head on narrow turns
    ///   (`!wide_vocab && MLX_DFLASH2_SPANNED_HEAD=1`), and the full valid
    ///   `[0, 200_058)` 4-bit draft head on wide turns or when spanned is off.
    /// - Inkling-2-Mini on Metal with `MLX_DFLASH2_DRAFT_LM_HEAD_Q4=0`:
    ///   returns `None` so exact `Inkling2TargetView::logits` runs directly.
    /// - Qwen3.8 on Metal: returns `None` immediately (100% untouched).
    /// - Qwen3.8 on CUDA (always) and Inkling-2-Mini on CUDA with
    ///   `MLX_DFLASH2_DRAFT_LM_HEAD_Q4=0`: uses zero-copy spanned views of the
    ///   target quantized `lm_head` on narrow turns, and `None` on wide turns.
    pub(super) fn resolve_draft_head(
        &self,
        target_head: Option<EmbeddedLmHead<'_>>,
        wide_vocab: bool,
    ) -> Result<Option<ResolvedDraftHead>> {
        let cuda = crate::accelerator::cuda_ops_available();
        let metal = crate::accelerator::metal_ops_available();
        let metal_enabled = metal
            && (self.compiled.draft_af4g64_opt_in
                || self.config.vocab_size == INKLING2_VOCAB_SIZE as usize);
        if !cuda && !metal_enabled {
            return Ok(None);
        }
        let Some(head) = target_head else {
            return Ok(None);
        };
        let want_spanned = spanned_head_enabled() && !wide_vocab;
        if let Some(af4) = self.draft_af4g64_head(head)? {
            if want_spanned && let Some(spanned) = af4.spanned.as_ref() {
                return Ok(Some(ResolvedDraftHead::Spanned(Arc::clone(spanned))));
            }
            return Ok(Some(ResolvedDraftHead::FullAf4G64(af4)));
        }
        if (cuda || (metal && self.compiled.draft_af4g64_opt_in))
            && want_spanned
            && let Some(ql) = head.as_quantized()
            && let Some(spanned) = self.spanned_draft_heads_ql(ql)?
        {
            return Ok(Some(ResolvedDraftHead::Spanned(spanned)));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::quant_dispatch::kquant_tiled_enabled;
    use crate::models::qwen3_5::config::Qwen3_5Config;
    use crate::nn::Linear;

    fn build_sym_q8_head(w_vals: &[f32], vocab: usize, hidden: usize) -> LinearProj {
        let groups_q8 = hidden / 32;
        let mut q8_words = vec![0u32; vocab * (hidden / 4)];
        let mut q8_scales = vec![0.0f32; vocab * groups_q8];
        for row in 0..vocab {
            for g in 0..groups_q8 {
                let base = row * hidden + g * 32;
                let amax = w_vals[base..base + 32]
                    .iter()
                    .fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                q8_scales[row * groups_q8 + g] = sc;
                for q in 0..8 {
                    let mut word = 0u32;
                    for b in 0..4 {
                        let v = w_vals[base + q * 4 + b];
                        let qi = (v / sc).round().clamp(-127.0, 127.0) as i8;
                        let byte = (qi as u8) ^ 0x80;
                        word |= u32::from(byte) << (b * 8);
                    }
                    q8_words[row * (hidden / 4) + g * 8 + q] = word;
                }
            }
        }
        let q8_w = MxArray::from_uint32(&q8_words, &[vocab as i64, (hidden / 4) as i64]).unwrap();
        let q8_s = MxArray::from_float32(&q8_scales, &[vocab as i64, groups_q8 as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q8_b = q8_s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut q8_ql = QuantizedLinear::new(q8_w, q8_s, Some(q8_b), None, 32, 8, "affine".into());
        assert!(q8_ql.try_compact_symmetric_q8_f16().unwrap());
        assert!(q8_ql.is_symmetric_q8());
        LinearProj::Quantized(q8_ql)
    }

    #[test]
    fn metal_inkling2_sym_q8_and_bf16_build_a4g64_t64_spanned_and_m8_nax_parity() {
        const VOCAB: usize = 512;
        const VALID_VOCAB: usize = 442;
        const PADDED_VALID: usize = 448;
        const LOW_END: usize = 256;
        const TAIL_START: usize = 384;
        const HIDDEN: usize = 1024;
        const BLOCK_ROWS: usize = 8;
        const DRAFT_ROWS: usize = 7;

        let spanned_layout = SpannedVocabLayout {
            vocab_size: VOCAB as i64,
            valid_vocab_size: VALID_VOCAB as i64,
            low_end: LOW_END as i64,
            high_start: TAIL_START as i64,
            tail_tile_start: TAIL_START as i64,
            tail_tile_end: PADDED_VALID as i64,
            tail_skip_front: 0,
            tail_keep_end: (VALID_VOCAB - TAIL_START) as i64,
            id_shift: (TAIL_START - LOW_END) as i32,
        };

        let mut state = 0x7A13_9C05u64;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / 16_777_216.0 * 2.0 - 1.0
        };

        let mut x_block_vals = Vec::with_capacity(BLOCK_ROWS * HIDDEN);
        for _ in 0..BLOCK_ROWS * HIDDEN {
            x_block_vals.push(next_f32() * 0.5 + 0.2);
        }
        let block_hidden =
            MxArray::from_float32(&x_block_vals, &[1, BLOCK_ROWS as i64, HIDDEN as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        block_hidden.eval();
        let draft_hidden = block_hidden.slice_axis(1, 1, BLOCK_ROWS as i64).unwrap();

        let mut w_vals = vec![0.0f32; VOCAB * HIDDEN];
        for row in 0..VALID_VOCAB {
            let scale = 0.08 + ((row * 41) % 100) as f32 * 0.004;
            for col in 0..HIDDEN {
                w_vals[row * HIDDEN + col] = next_f32() * scale;
            }
        }
        for (k, row) in (TAIL_START..TAIL_START + 4).enumerate() {
            for col in 0..HIDDEN {
                w_vals[row * HIDDEN + col] = x_block_vals[(k + 1) * HIDDEN + col] * 0.45;
            }
        }
        // Poison padding rows `[442..512)` so any leak dominates top-16.
        for row in VALID_VOCAB..VOCAB {
            for col in 0..HIDDEN {
                w_vals[row * HIDDEN + col] = 10.0;
            }
        }
        let w_bf16 = MxArray::from_float32(&w_vals, &[VOCAB as i64, HIDDEN as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        w_bf16.eval();

        let bf16_head = LinearProj::Standard(Linear::from_weights(&w_bf16, None).unwrap());
        let sym_q8_head = build_sym_q8_head(&w_vals, VOCAB, HIDDEN);

        let top16_indices = |row: &[f32]| -> Vec<usize> {
            let mut idx: Vec<usize> = (0..row.len()).collect();
            idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
            idx.truncate(16);
            idx
        };

        for (label, target_head) in [("sym_q8", &sym_q8_head), ("bf16", &bf16_head)] {
            let cached = build_draft_af4g64_head_impl(
                EmbeddedLmHead::Proj(target_head),
                VALID_VOCAB as i64,
                HIDDEN as i64,
                Some(spanned_layout),
                128,
                true,
            )
            .unwrap()
            .expect("tiled af4g64 draft head must build");

            let full = cached.full_linear();
            let spanned = cached
                .spanned_heads()
                .expect("spanned zero-copy views must attach");
            if kquant_tiled_enabled() {
                assert_eq!(full.mode(), "a4g64@t64", "{label}: full mode");
                assert!(full.is_kquant_tiled(), "{label}: full must be tiled");
                assert_eq!(
                    spanned.low_linear().mode(),
                    "a4g64@t64",
                    "{label}: low mode"
                );
                assert_eq!(
                    spanned.tail_linear().mode(),
                    "a4g64@t64",
                    "{label}: tail mode"
                );
            } else {
                assert_eq!(full.mode(), "affine", "{label}");
            }

            // Reference exact target logits over `[0, VALID_VOCAB)`.
            let ref_logits = target_head
                .forward_logits(&draft_hidden)
                .unwrap()
                .slice_axis(2, 0, VALID_VOCAB as i64)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();

            // Full head via `forward_proposal_logits` (`M=8` block -> slice `1..8` on Metal NAX)
            // vs `forward_full_logits` (`M=7`).
            let full_prop_arr = cached
                .forward_proposal_logits(&block_hidden, &draft_hidden, 1, BLOCK_ROWS as i64)
                .unwrap();
            let full_direct_arr = cached.forward_full_logits(&draft_hidden).unwrap();
            assert_eq!(
                full_prop_arr.shape().unwrap().as_ref(),
                &[1, DRAFT_ROWS as i64, VALID_VOCAB as i64],
                "{label}: full proposal logits shape"
            );
            let full_prop = full_prop_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let full_direct = full_direct_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();

            let mut total_overlap = 0usize;
            for r in 0..DRAFT_ROWS {
                let ref_row = &ref_logits[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
                let got_row = &full_prop[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
                let dir_row = &full_direct[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];

                let mut diff_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                let mut got_sq = 0.0f64;
                let mut dot = 0.0f64;
                for c in 0..VALID_VOCAB {
                    let tol = 2e-2 + 1e-2 * dir_row[c].abs();
                    assert!(
                        (got_row[c] - dir_row[c]).abs() <= tol,
                        "{label} row {r} col {c}: proposal(M=8) {} vs direct(M=7) {}",
                        got_row[c],
                        dir_row[c]
                    );
                    let d = f64::from(got_row[c] - ref_row[c]);
                    diff_sq += d * d;
                    ref_sq += f64::from(ref_row[c]) * f64::from(ref_row[c]);
                    got_sq += f64::from(got_row[c]) * f64::from(got_row[c]);
                    dot += f64::from(got_row[c]) * f64::from(ref_row[c]);
                }
                let rel_l2 = (diff_sq / ref_sq.max(1e-12)).sqrt();
                let cos = dot / (ref_sq.sqrt() * got_sq.sqrt()).max(1e-12);
                assert!(
                    rel_l2 < 0.15,
                    "{label} row {r}: rel L2 {rel_l2:.4} too high"
                );
                assert!(cos > 0.99, "{label} row {r}: cosine {cos:.4} too low");

                let ref_top = top16_indices(ref_row);
                let got_top = top16_indices(got_row);
                let overlap = got_top.iter().filter(|id| ref_top.contains(id)).count();
                total_overlap += overlap;
                assert!(
                    overlap >= 10,
                    "{label} row {r}: top-16 recall {overlap}/16 too low"
                );
            }
            assert!(
                total_overlap >= 12 * DRAFT_ROWS,
                "{label}: mean top-16 recall {:.1}/16 too low",
                total_overlap as f64 / DRAFT_ROWS as f64
            );

            // Spanned head via `forward_proposal_logits` matches full columns `[0..LOW_END) U [TAIL_START..VALID_VOCAB)`.
            let sp_prop_arr = spanned
                .forward_proposal_logits(&block_hidden, &draft_hidden, 1, BLOCK_ROWS as i64)
                .unwrap();
            let packed = spanned_layout.packed_vocab_size() as usize;
            assert_eq!(
                sp_prop_arr.shape().unwrap().as_ref(),
                &[1, DRAFT_ROWS as i64, packed as i64],
                "{label}: spanned proposal logits shape"
            );
            let sp_prop = sp_prop_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for r in 0..DRAFT_ROWS {
                let full_row = &full_prop[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
                let sp_row = &sp_prop[r * packed..(r + 1) * packed];
                for c in 0..LOW_END {
                    let tol = 2e-2 + 1e-2 * full_row[c].abs();
                    assert!(
                        (sp_row[c] - full_row[c]).abs() <= tol,
                        "{label} row {r} low col {c}: {} vs {}",
                        sp_row[c],
                        full_row[c]
                    );
                }
                for k in 0..(VALID_VOCAB - TAIL_START) {
                    let tol = 2e-2 + 1e-2 * full_row[TAIL_START + k].abs();
                    assert!(
                        (sp_row[LOW_END + k] - full_row[TAIL_START + k]).abs() <= tol,
                        "{label} row {r} tail col {k}: {} vs {}",
                        sp_row[LOW_END + k],
                        full_row[TAIL_START + k]
                    );
                }
            }

            // Batched N=2 (`M = 14`, `[2, 7, 1024]`) hits `qmm_m16_nax_t64` directly on `draft_hidden`
            // and matches solo rows.
            let bat_block = MxArray::concatenate(&block_hidden, &block_hidden, 0).unwrap();
            let bat_draft = bat_block.slice_axis(1, 1, BLOCK_ROWS as i64).unwrap();
            let bat_sp_arr = spanned
                .forward_proposal_logits(&bat_block, &bat_draft, 1, BLOCK_ROWS as i64)
                .unwrap();
            assert_eq!(
                bat_sp_arr.shape().unwrap().as_ref(),
                &[2, DRAFT_ROWS as i64, packed as i64],
                "{label}: batched spanned shape"
            );
            let bat_sp = bat_sp_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for lane in 0..2 {
                let lane_slice =
                    &bat_sp[lane * DRAFT_ROWS * packed..(lane + 1) * DRAFT_ROWS * packed];
                for (idx, (&b, &s)) in lane_slice.iter().zip(sp_prop.iter()).enumerate() {
                    let tol = 2e-2 + 1e-2 * s.abs();
                    assert!(
                        (b - s).abs() <= tol,
                        "{label} batched lane {lane} idx {idx}: {b} vs {s}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_a4g64_t64_large_n_m8_nax_matches_m7_and_keeps_qwen38_untouched() {
        // 1. Exercise real NAX `qmm_m8_nax_t64` dispatch on M5 Max (`N = 16_384` => 256 tiles >= 6 * 40 cores).
        if crate::accelerator::metal_ops_available() && kquant_tiled_enabled() {
            const N_ROWS: i64 = 16_384;
            const K_DIM: i64 = 1024;
            let mut st = 0x3C4D_5E6Fu64;
            let mut next_u = || -> f32 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((st >> 40) as f32) / 16_777_216.0 * 2.0 - 1.0
            };
            // Periodic 256-row pattern tiled to 16,384 rows: fast to build in Rust while
            // still giving distinct weights and hitting `tiles = 256 >= 6 * 40` NAX grid.
            let mut tile_w = Vec::with_capacity((256 * K_DIM) as usize);
            for _ in 0..(256 * K_DIM) {
                tile_w.push(next_u() * 0.08);
            }
            let tile_arr = MxArray::from_float32(&tile_w, &[256, K_DIM])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let w_bf16 = tile_arr.tile(&[(N_ROWS / 256) as i32, 1]).unwrap();
            w_bf16.eval();
            let std_head = LinearProj::Standard(Linear::from_weights(&w_bf16, None).unwrap());
            let cached = build_draft_af4g64_head_impl(
                EmbeddedLmHead::Proj(&std_head),
                N_ROWS,
                K_DIM,
                None,
                8_192,
                true,
            )
            .unwrap()
            .expect("16K a4g64@t64 head must build");
            assert_eq!(cached.full_linear().mode(), "a4g64@t64");

            let mut bx_vals = Vec::with_capacity((8 * K_DIM) as usize);
            for _ in 0..(8 * K_DIM) {
                bx_vals.push(next_u() * 0.5);
            }
            let block_x = MxArray::from_float32(&bx_vals, &[1, 8, K_DIM])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            block_x.eval();
            let draft_x = block_x.slice_axis(1, 1, 8).unwrap();

            assert_eq!(
                should_project_block_for_m8_nax(cached.full_linear(), &block_x, &draft_x, 1, 8)
                    .unwrap(),
                unsafe { sys::mlx_metal_is_nax_available() }
            );
            // Batched N=2 (`M=14`) must NOT take the solo M=8 block path.
            let bat_block = MxArray::concatenate(&block_x, &block_x, 0).unwrap();
            let bat_draft = bat_block.slice_axis(1, 1, 8).unwrap();
            assert!(
                !should_project_block_for_m8_nax(
                    cached.full_linear(),
                    &bat_block,
                    &bat_draft,
                    1,
                    8
                )
                .unwrap()
            );

            let y_m8 = cached
                .forward_proposal_logits(&block_x, &draft_x, 1, 8)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let y_m7 = cached
                .forward_full_logits(&draft_x)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(y_m8.len(), y_m7.len());
            for (i, (&a, &b)) in y_m8.iter().zip(y_m7.iter()).enumerate() {
                let tol = 3e-2 + 1.5e-2 * b.abs();
                assert!(
                    (a - b).abs() <= tol,
                    "16K a4g64@t64 M=8 NAX vs M=7 mismatch at {i}: {a} vs {b} (tol={tol})"
                );
            }
        }

        // 2. Qwen3.8 (`vocab_size = 248_320`) on Metal must always resolve to `None`
        //    so its existing Metal path stays 100% untouched.
        if crate::accelerator::metal_ops_available() {
            let target = Qwen3_5Config {
                rope_scaling: None,
                qwen35_gguf_gdn_layout: None,
                kv_format: None,
                vocab_size: 64,
                hidden_size: 256,
                num_layers: 4,
                num_heads: 4,
                num_kv_heads: 2,
                intermediate_size: 512,
                rms_norm_eps: 1e-6,
                head_dim: 64,
                tie_word_embeddings: false,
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
            };
            let mut qwen38 = super::super::tiny_dflash2_model_with_block(&target, 7).unwrap();
            qwen38.config.vocab_size = QWEN38_SPANNED_VOCAB_SIZE as usize;
            let dummy_w = MxArray::zeros(&[64, 256], Some(DType::BFloat16)).unwrap();
            let dummy_head = LinearProj::Standard(Linear::from_weights(&dummy_w, None).unwrap());
            assert!(
                qwen38
                    .resolve_draft_head(Some(EmbeddedLmHead::Proj(&dummy_head)), false)
                    .unwrap()
                    .is_none(),
                "Qwen3.8 must remain 100% untouched on Metal"
            );
            assert!(
                qwen38
                    .resolve_draft_head(Some(EmbeddedLmHead::Proj(&dummy_head)), true)
                    .unwrap()
                    .is_none(),
                "Qwen3.8 wide_vocab must remain 100% untouched on Metal"
            );
        }
    }

    struct DraftAf4BuildHookGuard(Option<DraftAf4BuildHook>);

    impl DraftAf4BuildHookGuard {
        fn set(hook: DraftAf4BuildHook) -> Self {
            Self(TEST_DRAFT_AF4_BUILD_HOOK.with(|cell| cell.borrow_mut().replace(hook)))
        }
    }

    impl Drop for DraftAf4BuildHookGuard {
        fn drop(&mut self) {
            TEST_DRAFT_AF4_BUILD_HOOK.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }

    fn tiny_inkling2_draft_for_head_tests() -> DFlash2Model {
        let target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 64,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            head_dim: 64,
            tie_word_embeddings: false,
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
        };
        let mut draft = super::super::tiny_dflash2_model_with_block(&target, 7).unwrap();
        draft.config.vocab_size = INKLING2_VOCAB_SIZE as usize;
        draft.config.valid_vocab_size = Some(INKLING2_VALID_VOCAB_SIZE as usize);
        draft.config.hidden_size = 1024;
        draft
    }

    fn small_test_spanned_layout() -> SpannedVocabLayout {
        SpannedVocabLayout {
            vocab_size: 512,
            valid_vocab_size: 442,
            low_end: 256,
            high_start: 384,
            tail_tile_start: 384,
            tail_tile_end: 448,
            tail_skip_front: 0,
            tail_keep_end: 58,
            id_shift: 128,
        }
    }

    #[test]
    fn prebuild_draft_af4g64_head_populates_cache_accounts_weight_bytes_and_frees_on_drop() {
        use std::sync::atomic::AtomicUsize;

        if (!crate::accelerator::metal_ops_available() && !crate::accelerator::cuda_ops_available())
            || !draft_lm_head_q4_enabled()
        {
            return;
        }

        const BASE_BYTES: u64 = 123_456;
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.weight_bytes = BASE_BYTES;

        let w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        w.eval();
        let target_head = LinearProj::Standard(Linear::from_weights(&w, None).unwrap());

        let build_calls = Arc::new(AtomicUsize::new(0));
        let build_calls_hook = Arc::clone(&build_calls);
        let small_layout = small_test_spanned_layout();
        let _hook = DraftAf4BuildHookGuard::set(Box::new(move |head, _layout, hidden, tile| {
            build_calls_hook.fetch_add(1, Ordering::Relaxed);
            build_draft_af4g64_head_impl(
                head,
                small_layout.valid_vocab_size,
                hidden,
                Some(small_layout),
                128,
                tile,
            )
        }));

        // First prebuild populates cache and adds exact resident_bytes() to draft.weight_bytes.
        let bytes1 = draft.prebuild_draft_af4g64_head(&target_head);
        assert!(bytes1 > 0, "prebuild must report non-zero resident bytes");
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        assert_eq!(draft.weight_bytes, BASE_BYTES + bytes1);

        let weak_cached = {
            let guard = draft.compiled.draft_af4g64.lock().unwrap();
            match guard.as_ref() {
                Some(DraftAf4G64CacheEntry::Built(cached)) => {
                    assert_eq!(cached.resident_bytes(), bytes1);
                    Arc::downgrade(cached)
                }
                _ => panic!("prebuild must populate Built cache entry"),
            }
        };

        // Second prebuild for the same target_head is idempotent: cache hit, no double-count.
        let bytes2 = draft.prebuild_draft_af4g64_head(&target_head);
        assert_eq!(bytes2, bytes1);
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        assert_eq!(draft.weight_bytes, BASE_BYTES + bytes1);

        // Runtime proposal resolution reuses the prebuilt cache without rebuilding.
        let resolved = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Proj(&target_head)), false)
            .unwrap();
        assert!(resolved.is_some());
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        drop(resolved);

        // Dropping `draft` (e.g. KV-budget auto-fallback releasing DFlash2) frees the cached head.
        assert!(weak_cached.upgrade().is_some());
        drop(draft);
        assert!(
            weak_cached.upgrade().is_none(),
            "dropping DFlash2Model must release cached CachedDraftAf4G64"
        );
    }

    #[test]
    fn disable_draft_af4g64_head_evicts_immediately_reclaims_bytes_and_prevents_rebuild() {
        use std::sync::atomic::AtomicUsize;

        if (!crate::accelerator::metal_ops_available() && !crate::accelerator::cuda_ops_available())
            || !draft_lm_head_q4_enabled()
        {
            return;
        }

        const BASE_BYTES: u64 = 98_765;
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.weight_bytes = BASE_BYTES;

        let w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        w.eval();
        let target_head = LinearProj::Standard(Linear::from_weights(&w, None).unwrap());

        let build_calls = Arc::new(AtomicUsize::new(0));
        let build_calls_hook = Arc::clone(&build_calls);
        let small_layout = small_test_spanned_layout();
        let _hook = DraftAf4BuildHookGuard::set(Box::new(move |head, _layout, hidden, tile| {
            build_calls_hook.fetch_add(1, Ordering::Relaxed);
            build_draft_af4g64_head_impl(
                head,
                small_layout.valid_vocab_size,
                hidden,
                Some(small_layout),
                128,
                tile,
            )
        }));

        assert!(!draft.has_prebuilt_draft_af4g64_head());
        let built_bytes = draft.prebuild_draft_af4g64_head(&target_head);
        assert!(built_bytes > 0);
        assert!(draft.has_prebuilt_draft_af4g64_head());
        assert_eq!(draft.weight_bytes, BASE_BYTES + built_bytes);
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);

        let weak_cached = {
            let guard = draft.compiled.draft_af4g64.lock().unwrap();
            match guard.as_ref() {
                Some(DraftAf4G64CacheEntry::Built(cached)) => Arc::downgrade(cached),
                _ => panic!("expected Built cache entry"),
            }
        };

        // Evict & disable: immediately drops Arc<CachedDraftAf4G64>, subtracts weight_bytes,
        // and sets per-instance kill switch.
        let reclaimed = draft.disable_draft_af4g64_head();
        assert_eq!(reclaimed, built_bytes);
        assert!(!draft.has_prebuilt_draft_af4g64_head());
        assert_eq!(draft.weight_bytes, BASE_BYTES);
        assert!(
            weak_cached.upgrade().is_none(),
            "disable_draft_af4g64_head must immediately drop CachedDraftAf4G64"
        );

        // Subsequent calls must be no-ops and never rebuild the optional Q4 head.
        assert_eq!(draft.disable_draft_af4g64_head(), 0);
        assert_eq!(draft.weight_bytes, BASE_BYTES);
        assert_eq!(draft.prebuild_draft_af4g64_head(&target_head), 0);
        assert!(
            draft
                .draft_af4g64_head(EmbeddedLmHead::Proj(&target_head))
                .unwrap()
                .is_none()
        );
        if crate::accelerator::metal_ops_available() {
            assert!(
                draft
                    .resolve_draft_head(Some(EmbeddedLmHead::Proj(&target_head)), false)
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(
            build_calls.load(Ordering::Relaxed),
            1,
            "disabled optional Q4 draft head must never rebuild at runtime"
        );
    }

    #[test]
    fn draft_af4g64_head_fails_soft_and_negative_caches_failed_source_handle() {
        use std::sync::atomic::AtomicUsize;

        if (!crate::accelerator::metal_ops_available() && !crate::accelerator::cuda_ops_available())
            || !draft_lm_head_q4_enabled()
        {
            return;
        }

        const BASE_BYTES: u64 = 65_536;
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.weight_bytes = BASE_BYTES;

        let bad_w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        bad_w.eval();
        let bad_head = LinearProj::Standard(Linear::from_weights(&bad_w, None).unwrap());
        let bad_handle = target_head_weight_handle(EmbeddedLmHead::Proj(&bad_head)).unwrap();

        let good_w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        good_w.eval();
        let good_head = LinearProj::Standard(Linear::from_weights(&good_w, None).unwrap());

        let bad_calls = Arc::new(AtomicUsize::new(0));
        let good_calls = Arc::new(AtomicUsize::new(0));
        let bad_calls_hook = Arc::clone(&bad_calls);
        let good_calls_hook = Arc::clone(&good_calls);
        let small_layout = small_test_spanned_layout();
        let _hook = DraftAf4BuildHookGuard::set(Box::new(move |head, _layout, hidden, tile| {
            let src = target_head_weight_handle(head).unwrap();
            if Arc::ptr_eq(&src, &bad_handle) {
                bad_calls_hook.fetch_add(1, Ordering::Relaxed);
                return Err(Error::from_reason(
                    "simulated optional Q4 draft head failure",
                ));
            }
            good_calls_hook.fetch_add(1, Ordering::Relaxed);
            build_draft_af4g64_head_impl(
                head,
                small_layout.valid_vocab_size,
                hidden,
                Some(small_layout),
                128,
                tile,
            )
        }));

        // Optional build error must fail soft (Ok(None), NOT Err) and record Failed sentinel.
        let first = draft.draft_af4g64_head(EmbeddedLmHead::Proj(&bad_head));
        assert!(
            first.as_ref().is_ok_and(Option::is_none),
            "optional Q4 draft head build failure must return Ok(None), got err={:?}",
            first.err()
        );
        assert_eq!(bad_calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            draft.compiled.draft_af4g64.lock().unwrap().as_ref(),
            Some(DraftAf4G64CacheEntry::Failed(_))
        ));

        // Repeated calls and resolve_draft_head / prebuild for the same source_handle must NOT retry.
        assert!(
            draft
                .draft_af4g64_head(EmbeddedLmHead::Proj(&bad_head))
                .unwrap()
                .is_none()
        );
        assert!(
            draft
                .resolve_draft_head(Some(EmbeddedLmHead::Proj(&bad_head)), false)
                .unwrap()
                .is_none()
        );
        assert_eq!(draft.prebuild_draft_af4g64_head(&bad_head), 0);
        assert_eq!(draft.weight_bytes, BASE_BYTES);
        assert_eq!(
            bad_calls.load(Ordering::Relaxed),
            1,
            "failed source_handle must be negative-cached without retry thrashing"
        );

        // A distinct target_head still builds cleanly and replaces the Failed sentinel.
        let built = draft
            .draft_af4g64_head(EmbeddedLmHead::Proj(&good_head))
            .unwrap()
            .expect("distinct target_head must build after a prior Failed sentinel");
        assert!(built.resident_bytes() > 0);
        assert_eq!(good_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            draft.prebuild_draft_af4g64_head(&good_head),
            built.resident_bytes()
        );
        assert_eq!(draft.weight_bytes, BASE_BYTES + built.resident_bytes());
        assert_eq!(good_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn metal_inkling2_full_200k_draft_af4g64_build_timing() {
        if !crate::accelerator::metal_ops_available() || !kquant_tiled_enabled() {
            return;
        }
        const VOCAB: i64 = INKLING2_VOCAB_SIZE;
        const VALID_VOCAB: i64 = INKLING2_VALID_VOCAB_SIZE;
        const HIDDEN: i64 = 2_304;

        let tile_w = MxArray::from_uint32(
            &vec![0x8180_7f82u32; (256 * (HIDDEN / 4)) as usize],
            &[256, HIDDEN / 4],
        )
        .unwrap();
        let tile_s = MxArray::from_float32(
            &vec![0.01f32; (256 * (HIDDEN / 32)) as usize],
            &[256, HIDDEN / 32],
        )
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
        let reps = (VOCAB / 256) as i32;
        let w = tile_w
            .tile(&[reps + 1, 1])
            .unwrap()
            .slice_axis(0, 0, VOCAB)
            .unwrap();
        let s = tile_s
            .tile(&[reps + 1, 1])
            .unwrap()
            .slice_axis(0, 0, VOCAB)
            .unwrap();
        let b = s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        MxArray::eval_arrays(&[&w, &s, &b]).unwrap();
        let mut ql = QuantizedLinear::new(w, s, Some(b), None, 32, 8, "affine".into());
        assert!(ql.try_compact_symmetric_q8_f16().unwrap());
        assert!(ql.is_symmetric_q8());
        ql.eval_packed_arrays("inkling2_200k_sym_q8_init").unwrap();

        let target_head = LinearProj::Quantized(ql);
        let layout =
            spanned_vocab_layout_for(VOCAB as usize, Some(VALID_VOCAB as usize), None).unwrap();

        let started = Instant::now();
        let built = build_draft_af4g64_head_impl(
            EmbeddedLmHead::Proj(&target_head),
            VALID_VOCAB,
            HIDDEN,
            Some(layout),
            DRAFT_AF4_CHUNK_ROWS,
            true,
        )
        .unwrap()
        .expect("full Inkling-2-Mini 200k a4g64@t64 draft head must build");
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[spanned_head] full [{VALID_VOCAB}, {HIDDEN}] Sym-Q8_0 -> {} built in {elapsed_ms:.1}ms ({:.1} MiB)",
            built.full_linear().mode(),
            built.resident_bytes() as f64 / (1024.0 * 1024.0),
        );
        assert_eq!(built.full_linear().mode(), "a4g64@t64");
        assert!(built.spanned_heads().is_some());
        drop(built);
        drop(target_head);
        crate::array::synchronize();
        crate::array::clear_cache();
    }

    #[test]
    fn qwen4_flash_next_spanned_layout_remapping_and_64_token_sliding_window() {
        let layout = qwen4_flash_next_spanned_layout(Some(QWEN4_FLASH_NEXT_SPANNED_LOW_END));
        assert_eq!(layout.vocab_size, 248_320);
        assert_eq!(layout.valid_vocab_size, 248_320);
        assert_eq!(layout.low_end, 148_288);
        assert_eq!(layout.high_start, 248_000);
        assert_eq!(layout.tail_tile_start, 248_000);
        assert_eq!(layout.tail_tile_end, 248_320);
        assert_eq!(layout.tail_skip_front, 0);
        assert_eq!(layout.tail_keep_end, 320);
        assert_eq!(layout.tail_tile_len(), 320);
        assert_eq!(layout.packed_vocab_size(), 148_608);
        assert_eq!(layout.id_shift, 99_712);

        // Low-end override parsing (EN/code 98_304 accepted; unaligned / OOB fall back to 148_288).
        assert_eq!(parse_qwen4_spanned_low_end(None), 148_288);
        assert_eq!(parse_qwen4_spanned_low_end(Some("98304")), 98_304);
        assert_eq!(parse_qwen4_spanned_low_end(Some("100")), 148_288);
        assert_eq!(parse_qwen4_spanned_low_end(Some("248000")), 148_288);
        assert_eq!(parse_qwen4_spanned_low_end(Some("bogus")), 148_288);

        let override_98k = qwen4_flash_next_spanned_layout(Some(98_304));
        assert_eq!(override_98k.low_end, 98_304);
        assert_eq!(override_98k.packed_vocab_size(), 98_304 + 320);
        assert_eq!(override_98k.id_shift, 248_000 - 98_304);

        // Exact wide-token predicate boundaries.
        assert!(!layout.is_wide_token(0));
        assert!(!layout.is_wide_token(148_287));
        assert!(layout.is_wide_token(148_288));
        assert!(layout.is_wide_token(247_999));
        assert!(!layout.is_wide_token(248_000));
        assert!(!layout.is_wide_token(248_319));

        // Exact candidate ID remapping.
        let packed = MxArray::from_int32(&[0, 148_287, 148_288, 148_607], &[1, 4]).unwrap();
        let remapped = remap_spanned_candidate_ids(&packed, layout)
            .unwrap()
            .to_int32()
            .unwrap();
        assert_eq!(remapped.as_ref(), &[0, 148_287, 248_000, 248_319]);

        // 64-token sliding window recovery (`SPANNED_VOCAB_WINDOW = 64`):
        // 1 wide token in history stays wide for 63 subsequent narrow history tokens + anchor,
        // then recovers narrow on the 64th consecutive in-subset token!
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.config.vocab_size = QWEN38_SPANNED_VOCAB_SIZE as usize;
        draft.configure_qwen4_flash_next_draft_head_with_layout(layout);
        let mut ctx = super::super::cache::DFlash2ContextCache::new(&draft.config);

        assert!(!ctx.wide_vocab_window(layout, 42));
        assert!(ctx.wide_vocab_window(layout, 150_000));
        assert!(!ctx.wide_vocab_window(layout, 248_077)); // mask / special token in tail span

        ctx.token_history.push(150_000); // 1 wide token in history
        for _ in 0..62 {
            ctx.token_history.push(100);
        }
        // History has [150_000, 100 x 62] (63 tokens): 150_000 is still in the last 63 tokens.
        assert!(draft.context_wide_vocab(&ctx, 100));

        // Push 1 more narrow token -> history tail of 63 is all 100, plus narrow anchor = 64 narrow tokens!
        ctx.token_history.push(100);
        assert!(
            !draft.context_wide_vocab(&ctx, 100),
            "64 consecutive narrow tokens must recover spanned head"
        );
        // A wide anchor immediately switches back to wide vocab.
        assert!(draft.context_wide_vocab(&ctx, 200_000));
    }

    #[test]
    fn qwen4_opt_in_prebuild_q4_and_zero_ram_spanned_q8_fallback_on_metal() {
        if !crate::accelerator::metal_ops_available() {
            return;
        }
        // `low_end = 1536 > 1024` exercises `dense_nax` on Q8_0 fallback;
        // `tail = 128 <= 1024` exercises `dense_decode_rows` on Q8_0 fallback.
        const VOCAB: i64 = 2048;
        const HIDDEN: i64 = 1024;
        let layout = SpannedVocabLayout {
            vocab_size: VOCAB,
            valid_vocab_size: VOCAB,
            low_end: 1536,
            high_start: 1920,
            tail_tile_start: 1920,
            tail_tile_end: VOCAB,
            tail_skip_front: 0,
            tail_keep_end: 128,
            id_shift: 1920 - 1536,
        };

        // Build affine Q8_0 g32 with explicit Float16 scales + biases matching
        // `qwen4_exp`'s `output.weight` format.
        let groups_q8 = (HIDDEN / 32) as usize;
        let mut q8_words = vec![0u32; (VOCAB * (HIDDEN / 4)) as usize];
        let mut q8_scales = vec![0.0f32; VOCAB as usize * groups_q8];
        for row in 0..VOCAB as usize {
            for g in 0..groups_q8 {
                let sc = 0.002 + ((row * 31 + g * 7) % 19) as f32 * 0.0005;
                q8_scales[row * groups_q8 + g] = sc;
                for q in 0..8 {
                    let mut word = 0u32;
                    for b in 0..4 {
                        let qi = (((row * 17 + g * 13 + q * 5 + b * 3) % 201) as i32 - 100) as i8;
                        let byte = (qi as u8) ^ 0x80;
                        word |= u32::from(byte) << (b * 8);
                    }
                    q8_words[row * (HIDDEN / 4) as usize + g * 8 + q] = word;
                }
            }
        }
        let q8_w = MxArray::from_uint32(&q8_words, &[VOCAB, HIDDEN / 4]).unwrap();
        let q8_s = MxArray::from_float32(&q8_scales, &[VOCAB, groups_q8 as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q8_b = q8_s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        MxArray::eval_arrays(&[&q8_w, &q8_s, &q8_b]).unwrap();
        let target_ql = QuantizedLinear::new(q8_w, q8_s, Some(q8_b), None, 32, 8, "affine".into());

        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.config.vocab_size = VOCAB as usize;
        draft.config.valid_vocab_size = None;
        draft.config.hidden_size = HIDDEN as usize;
        draft.configure_qwen4_flash_next_draft_head_with_layout(layout);
        assert!(draft.has_spanned_metal_head());

        // 1. Eager Q4 prebuild from `&QuantizedLinear` builds a4g64@t64 + zero-copy spanned views.
        let base_weight_bytes = draft.weight_bytes;
        let built_bytes = draft.prebuild_draft_af4g64_head_from_qlinear(&target_ql);
        assert!(built_bytes > 0, "opt-in Q4 prebuild must succeed on Metal");
        assert_eq!(draft.weight_bytes, base_weight_bytes + built_bytes);
        assert!(draft.has_prebuilt_draft_af4g64_head());

        let narrow_q4 = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), false)
            .unwrap()
            .expect("narrow turn must resolve to Q4 spanned head");
        assert_eq!(narrow_q4.spanned_layout(), Some(layout));
        let wide_q4 = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), true)
            .unwrap()
            .expect("wide turn must resolve to full Q4 head");
        assert_eq!(wide_q4.spanned_layout(), None);

        // Verify M=8 NAX block proposal path produces expected packed spanned shape.
        let x_vals: Vec<f32> = (0..(8 * HIDDEN) as usize)
            .map(|i| (((i * 73 + 11) % 257) as f32 / 128.0 - 1.0) * 0.4)
            .collect();
        let block_x = MxArray::from_float32(&x_vals, &[1, 8, HIDDEN])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let draft_x = block_x.slice_axis(1, 1, 8).unwrap();
        let y_q4_prop = narrow_q4
            .forward_proposal_logits(&block_x, &draft_x, 1, 8)
            .unwrap();
        assert_eq!(y_q4_prop.shape().unwrap().as_ref(), &[1, 7, 1664]);

        // 2. Evicting Q4 head reclaims bytes AND falls back to zero-RAM spanned Q8_0 on narrow turns!
        let freed = draft.disable_draft_af4g64_head();
        assert_eq!(freed, built_bytes);
        assert_eq!(draft.weight_bytes, base_weight_bytes);
        assert!(!draft.has_prebuilt_draft_af4g64_head());

        let narrow_q8 = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), false)
            .unwrap()
            .expect("narrow turn after Q4 eviction must fall back to zero-RAM spanned Q8_0");
        assert_eq!(narrow_q8.spanned_layout(), Some(layout));
        let ResolvedDraftHead::Spanned(ref spanned_q8) = narrow_q8 else {
            panic!("expected ResolvedDraftHead::Spanned for zero-RAM Q8_0 fallback");
        };
        assert_eq!(spanned_q8.low_linear().mode(), "affine");
        assert_eq!(spanned_q8.low_linear().bits(), 8);

        // Wide turn after Q4 eviction falls back to `None` (caller runs full target Q8_0 head).
        assert!(
            draft
                .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), true)
                .unwrap()
                .is_none()
        );

        // Verify zero-RAM spanned Q8_0 logits match exact slices of full Q8_0 logits!
        let y_spanned = narrow_q8
            .forward_proposal_logits(&block_x, &draft_x, 1, 8)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let y_full_arr = target_ql.forward(&draft_x).unwrap();
        let y_ref = MxArray::concatenate(
            &y_full_arr.slice_axis(2, 0, layout.low_end).unwrap(),
            &y_full_arr
                .slice_axis(2, layout.tail_tile_start, layout.tail_tile_end)
                .unwrap(),
            2,
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
        assert_eq!(y_spanned.len(), y_ref.len());
        for (i, (&got, &want)) in y_spanned.iter().zip(y_ref.iter()).enumerate() {
            let tol = 2e-2 + 1.5e-2 * want.abs();
            assert!(
                (got - want).abs() <= tol,
                "zero-RAM spanned Q8_0 fallback mismatch at {i}: got={got} want={want} (tol={tol})"
            );
        }
    }
}
