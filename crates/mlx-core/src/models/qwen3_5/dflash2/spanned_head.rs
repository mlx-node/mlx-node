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
pub const QWEN38_SPANNED_VOCAB_SIZE: i64 = 248_320;
pub const QWEN38_SPANNED_LOW_END: i64 = 98_304;
pub const QWEN38_SPANNED_HIGH_START: i64 = 248_032;
pub const QWEN38_SPANNED_TAIL_TILE_START: i64 = 248_000;

/// Splash `kQwenDraftVocabulary` for Qwen3.8-Flash-Next (`vocab_size == 248_320`):
/// `[0..148_288) U [248_000..248_320)` — 148,608 rows (59.8% of vocab), both
/// spans 64-aligned (`tail_skip_front = 0`, `tail_tile_len = 320`), covering
/// English + code + Chinese + chat/tool/thinking special tokens. Overridable
/// via `MLX_DFLASH2_SPANNED_LOW_END` (e.g. `98304` for EN/code-only turns).
pub const QWEN4_FLASH_NEXT_SPANNED_LOW_END: i64 = 148_288;
pub const QWEN4_FLASH_NEXT_SPANNED_TAIL_START: i64 = 248_000;
/// Splash `DFlashDraft::kVocabularyWindow`: sliding window of recent tokens
/// checked to decide narrow spanned vs full wide draft vocabulary.
pub const SPANNED_VOCAB_WINDOW: usize = 64;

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
pub const INKLING2_VOCAB_SIZE: i64 = 201_024;
pub const INKLING2_VALID_VOCAB_SIZE: i64 = 200_058;
pub const INKLING2_DEFAULT_LOW_END: i64 = 131_072;
pub const INKLING2_TAIL_TILE_START: i64 = 199_936;
pub const INKLING2_TAIL_TILE_END: i64 = 200_064;

const DRAFT_AF4_GROUP_SIZE: i32 = 64;
const DRAFT_AF4_BITS: i32 = 4;
pub const DRAFT_AF4_CHUNK_ROWS: i64 = 8_192;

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
pub struct SpannedVocabLayout {
    pub vocab_size: i64,
    pub valid_vocab_size: i64,
    pub low_end: i64,
    pub high_start: i64,
    pub tail_tile_start: i64,
    pub tail_tile_end: i64,
    pub tail_skip_front: i64,
    pub tail_keep_end: i64,
    pub id_shift: i32,
}

impl SpannedVocabLayout {
    #[inline]
    pub fn tail_tile_len(self) -> i64 {
        self.tail_tile_end - self.tail_tile_start
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn packed_vocab_size(self) -> i64 {
        self.low_end + (self.tail_keep_end - self.tail_skip_front)
    }

    #[inline]
    pub fn is_wide_token(self, token: u32) -> bool {
        (self.low_end as u32..self.high_start as u32).contains(&token)
    }
}

pub fn parse_inkling2_spanned_low_end(raw: Option<&str>) -> i64 {
    if let Some(val) = raw
        && let Ok(parsed) = val.trim().parse::<i64>()
        && (64..INKLING2_TAIL_TILE_START).contains(&parsed)
        && parsed % 64 == 0
    {
        return parsed;
    }
    INKLING2_DEFAULT_LOW_END
}

pub fn inkling2_spanned_low_end() -> i64 {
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

pub fn parse_qwen4_spanned_low_end(raw: Option<&str>) -> i64 {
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
pub fn qwen4_flash_next_spanned_layout(low_end_override: Option<i64>) -> SpannedVocabLayout {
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

pub fn spanned_vocab_layout_for(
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
pub fn is_wide_vocab_token_for(vocab_size: usize, token: u32) -> bool {
    spanned_vocab_layout_for(vocab_size, None, None)
        .is_some_and(|layout| layout.is_wide_token(token))
}

#[inline]
#[allow(dead_code)]
pub fn is_wide_vocab_token(token: u32) -> bool {
    is_wide_vocab_token_for(QWEN38_SPANNED_VOCAB_SIZE as usize, token)
}

pub fn spanned_head_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_enabled("MLX_DFLASH2_SPANNED_HEAD", true))
}

/// Enable draft-only `af4g64` (`bits=4, group_size=64`, tiled into `a4g64@t64`
/// on Metal) `lm_head` quantization for Inkling-2-Mini
/// (`MLX_DFLASH2_DRAFT_LM_HEAD_Q4`, default `1`; `0` uses the target `Q8_0` /
/// `BF16` head directly). Target verification ALWAYS uses the exact lossless
/// target `lm_head`, and Qwen3.8 stays 100% untouched on Metal.
pub fn draft_lm_head_q4_enabled() -> bool {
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
pub fn should_project_block_for_m8_nax(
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

pub fn remap_spanned_candidate_ids(
    candidates: &MxArray,
    layout: SpannedVocabLayout,
) -> Result<MxArray> {
    let split = MxArray::from_int32(&[layout.low_end as i32], &[1])?;
    let shift = MxArray::from_int32(&[layout.id_shift], &[1])?;
    candidates
        .greater_equal(&split)?
        .where_(&candidates.add(&shift)?, candidates)
}

pub struct SpannedDraftHeads {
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
    pub fn layout(&self) -> SpannedVocabLayout {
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
    pub fn forward_logits(&self, hidden: &MxArray) -> Result<MxArray> {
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
    pub fn forward_proposal_logits(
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

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn low_linear(&self) -> &QuantizedLinear {
        &self.low
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn tail_linear(&self) -> &QuantizedLinear {
        &self.tail
    }
}

/// Cached entry for the optional draft-only `af4g64` / `a4g64@t64` `lm_head`:
/// either a materialized head or a failed-source weak sentinel preventing
/// per-cycle retry thrashing when construction falls back to the target head.
#[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
pub enum DraftAf4G64CacheEntry {
    Built(Arc<CachedDraftAf4G64>),
    Failed(Weak<MxHandle>),
}

/// Cached draft-only `af4g64` full valid `lm_head` (`[0, padded_valid_rows)`)
/// and its zero-copy spanned views, weak-keyed on the target `lm_head` weight
/// handle so target replacement never aliases stale weights.
pub struct CachedDraftAf4G64 {
    source_weight: Weak<MxHandle>,
    full: QuantizedLinear,
    valid_vocab_size: i64,
    spanned: Option<Arc<SpannedDraftHeads>>,
}

impl CachedDraftAf4G64 {
    /// Resident device bytes occupied by the full packed draft `lm_head`
    /// (`spanned` views are zero-copy row slices of `self.full`).
    pub fn resident_bytes(&self) -> u64 {
        (self.full.get_weight().nbytes() as u64)
            .saturating_add(self.full.get_scales().nbytes() as u64)
            .saturating_add(self.full.get_biases().map_or(0, |b| b.nbytes() as u64))
    }

    /// Project `[B, rows, hidden]` over `[0, valid_vocab_size)` using the
    /// 64-aligned `af4g64` / `a4g64@t64` full valid draft head, slicing off
    /// trailing zero-padding columns so padding tokens can never enter top-k.
    pub fn forward_full_logits(&self, hidden: &MxArray) -> Result<MxArray> {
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
    pub fn forward_proposal_logits(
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

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn full_linear(&self) -> &QuantizedLinear {
        &self.full
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn spanned_heads(&self) -> Option<&Arc<SpannedDraftHeads>> {
        self.spanned.as_ref()
    }
}

/// Resolved draft LM head override for one proposal call.
#[derive(Clone)]
pub enum ResolvedDraftHead {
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
    pub fn spanned_layout(&self) -> Option<SpannedVocabLayout> {
        match self {
            Self::Spanned(spanned) => Some(spanned.layout()),
            Self::FullAf4G64(_) => None,
        }
    }

    pub fn forward_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        match self {
            Self::Spanned(spanned) => spanned.forward_logits(hidden),
            Self::FullAf4G64(cached) => cached.forward_full_logits(hidden),
        }
    }

    pub fn forward_proposal_logits(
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
        EmbeddedLmHead::Proj(LinearProj::SplashTiled64Q8(sq8)) => {
            let deq = sq8.dequantized_weight()?;
            let slice = deq.slice_axis(0, start, end)?;
            if slice.dtype()? == DType::BFloat16 {
                Ok(slice)
            } else {
                slice.astype(DType::BFloat16)
            }
        }
    }
}

#[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
pub fn target_head_weight_handle(target_head: EmbeddedLmHead<'_>) -> Option<Arc<MxHandle>> {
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
        EmbeddedLmHead::Proj(LinearProj::SplashTiled64Q8(_)) => None,
    }
}

fn target_head_row_count(target_head: EmbeddedLmHead<'_>) -> Result<i64> {
    match target_head {
        EmbeddedLmHead::Proj(LinearProj::Standard(lin)) => lin.get_weight().shape_at(0),
        EmbeddedLmHead::Proj(LinearProj::Quantized(ql)) | EmbeddedLmHead::Quantized(ql) => {
            ql.get_weight().shape_at(0)
        }
        EmbeddedLmHead::Proj(LinearProj::SplashTiled64Q8(sq8)) => Ok(sq8.out_features()),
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
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
pub fn build_draft_af4g64_head(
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

pub fn build_draft_af4g64_head_impl(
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

#[cfg(any(test, feature = "test-hooks"))]
pub type DraftAf4BuildHook = Box<
    dyn Fn(
        EmbeddedLmHead<'_>,
        SpannedVocabLayout,
        i64,
        bool,
    ) -> Result<Option<Arc<CachedDraftAf4G64>>>,
>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only thread-local hook replacing `build_draft_af4g64_head_impl`
    /// inside `DFlash2Model::draft_af4g64_head` so unit tests can exercise
    /// eager prebuild budgeting, idempotency, drop cleanup, and fail-soft
    /// negative caching without allocating a full 201k-row matrix.
    pub static TEST_DRAFT_AF4_BUILD_HOOK: std::cell::RefCell<Option<DraftAf4BuildHook>> =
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
    pub fn configure_qwen4_flash_next_draft_head(&mut self) {
        self.invalidate_compiled();
        self.compiled.draft_af4g64_opt_in = true;
        self.compiled.spanned_layout_override = Some(qwen4_flash_next_spanned_layout(None));
        self.compiled.spanned_sliding_window = true;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn configure_qwen4_flash_next_draft_head_with_layout(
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
    pub fn effective_spanned_layout(&self) -> Option<SpannedVocabLayout> {
        self.compiled.spanned_layout_override.or_else(|| {
            spanned_vocab_layout_for(self.config.vocab_size, self.config.valid_vocab_size, None)
        })
    }

    /// True when Metal draft proposals vary by `wide_vocab` (either Inkling-2-Mini's
    /// Q4 spanned head or an opted-in target such as `qwen4_exp` Flash Next, which
    /// uses Q4 spanned or zero-RAM Q8_0 spanned fallback on narrow turns).
    #[inline]
    pub fn has_spanned_metal_head(&self) -> bool {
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
    pub fn context_wide_vocab(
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
    pub fn prebuild_draft_af4g64_head(&mut self, target_lm_head: &LinearProj) -> u64 {
        self.prebuild_draft_af4g64_head_inner(EmbeddedLmHead::Proj(target_lm_head))
    }

    /// [`QuantizedLinear`] counterpart to [`Self::prebuild_draft_af4g64_head`]
    /// for targets whose resident `output.weight` is exposed directly as a
    /// [`QuantizedLinear`] (e.g. `qwen4_exp` Flash Next).
    #[allow(dead_code)]
    pub fn prebuild_draft_af4g64_head_from_qlinear(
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
    pub fn disable_draft_af4g64_head(&mut self) -> u64 {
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
    #[cfg(not(feature = "test-hooks"))]
    fn draft_af4g64_head(
        &self,
        target_head: EmbeddedLmHead<'_>,
    ) -> Result<Option<Arc<CachedDraftAf4G64>>> {
        self.draft_af4g64_head_with_mode(target_head, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn draft_af4g64_head(
        &self,
        target_head: EmbeddedLmHead<'_>,
    ) -> Result<Option<Arc<CachedDraftAf4G64>>> {
        self.draft_af4g64_head_with_mode(target_head, true)
    }

    fn draft_af4g64_head_with_mode(
        &self,
        target_head: EmbeddedLmHead<'_>,
        allow_build_eval: bool,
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
        if !allow_build_eval {
            return Ok(None);
        }
        let tile_for_metal = metal && crate::models::quant_dispatch::kquant_tiled_enabled();
        #[cfg(any(test, feature = "test-hooks"))]
        let build_res = TEST_DRAFT_AF4_BUILD_HOOK.with(|hook| {
            hook.borrow()
                .as_ref()
                .map(|f| f(target_head, layout, hidden, tile_for_metal))
        });
        #[cfg(any(test, feature = "test-hooks"))]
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
        #[cfg(not(any(test, feature = "test-hooks")))]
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
    pub fn spanned_draft_heads_ql(
        &self,
        ql: &QuantizedLinear,
    ) -> Result<Option<Arc<SpannedDraftHeads>>> {
        self.spanned_draft_heads_ql_with_mode(ql, true)
    }

    fn spanned_draft_heads_ql_with_mode(
        &self,
        ql: &QuantizedLinear,
        allow_build_eval: bool,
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
        if !allow_build_eval {
            return Ok(None);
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
    pub fn resolve_draft_head(
        &self,
        target_head: Option<EmbeddedLmHead<'_>>,
        wide_vocab: bool,
    ) -> Result<Option<ResolvedDraftHead>> {
        self.resolve_draft_head_with_mode(target_head, wide_vocab, true)
    }

    /// Like [`Self::resolve_draft_head`], but when `allow_build_eval` is
    /// `false` (graph-only DecodeAhead), only returns already-materialized
    /// cached heads and never triggers hidden synchronous `eval_packed_arrays`
    /// or `eval_arrays_with_context` builds on cache miss.
    pub(super) fn resolve_draft_head_with_mode(
        &self,
        target_head: Option<EmbeddedLmHead<'_>>,
        wide_vocab: bool,
        allow_build_eval: bool,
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
        if let Some(af4) = self.draft_af4g64_head_with_mode(head, allow_build_eval)? {
            if want_spanned && let Some(spanned) = af4.spanned.as_ref() {
                return Ok(Some(ResolvedDraftHead::Spanned(Arc::clone(spanned))));
            }
            return Ok(Some(ResolvedDraftHead::FullAf4G64(af4)));
        }
        if (cuda || (metal && self.compiled.draft_af4g64_opt_in))
            && want_spanned
            && let Some(ql) = head.as_quantized()
            && let Some(spanned) = self.spanned_draft_heads_ql_with_mode(ql, allow_build_eval)?
        {
            return Ok(Some(ResolvedDraftHead::Spanned(spanned)));
        }
        Ok(None)
    }
}
