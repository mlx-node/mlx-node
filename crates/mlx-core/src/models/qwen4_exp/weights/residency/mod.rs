//! Admitted hot banks use contiguous quantized storage. Partial residency can
//! assemble fixed projections while experts, PLE/token rows and optional
//! vision/MTP remain demand loaded. All source reads stay bounded.

use super::*;
use std::sync::atomic::Ordering;

pub(super) fn is_auxiliary(name: &str) -> bool {
    ["mtp.", "visual.", "vision_tower.", "v.", "mm.", "nextn."]
        .iter()
        .any(|p| name.starts_with(p))
}

pub(super) fn is_inline_mtp_tensor(name: &str, inline_mtp_block: Option<usize>) -> bool {
    let Some(block) = inline_mtp_block else {
        return false;
    };
    let Some((layer, _)) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return false;
    };
    layer.parse::<usize>().ok() == Some(block)
}

pub(super) fn is_auxiliary_with_mtp(name: &str, inline_mtp_block: Option<usize>) -> bool {
    is_auxiliary(name) || is_inline_mtp_tensor(name, inline_mtp_block)
}

pub(super) fn is_hc_inject_weight(name: &str) -> bool {
    name.ends_with(".hc_attn_inject.weight") || name.ends_with(".hc_ffn_inject.weight")
}

pub(super) fn is_ssm_beta_alpha_weight(name: &str) -> bool {
    name.ends_with(".ssm_beta_alpha.weight")
}

/// Real-geometry quantized `ssm_beta_alpha.weight` (`K >= 64, K % 64 == 0`,
/// e.g. `[64, 2048]`) is dequantized once into BF16 at bank prepare time so
/// Metal `small_dense_bf16(..., out_f32=true)` runs in 1 dispatch (64 TGs).
/// Tiny non-64-aligned fixtures (`[8, 32]`) stay quantized to match unfused Q8.
pub(super) fn is_ssm_beta_alpha_bf16_candidate(name: &str, tensor: &Tensor) -> bool {
    is_ssm_beta_alpha_weight(name)
        && tensor.is_gguf_quantized()
        && tensor.shape.len() == 2
        && tensor.shape[1] >= 64
        && tensor.shape[1].is_multiple_of(64)
}

pub(super) fn is_ple_conv_weight(name: &str) -> bool {
    name.ends_with(".ple_conv1d.weight") || name.ends_with(".ple.conv1d.weight")
}

pub(super) fn is_linear_attn_conv_weight(name: &str) -> bool {
    name.ends_with(".linear_attn.conv1d.weight") || name.ends_with(".ssm_conv1d.weight")
}

pub(super) fn is_conv1d_weight(name: &str) -> bool {
    is_ple_conv_weight(name) || is_linear_attn_conv_weight(name)
}

/// Whether a dense F16/BF16 depthwise conv1d weight is promoted once to FP32 at
/// resident bank prepare time (always for PLE conv1d; on CUDA also for GDN
/// `linear_attn.conv1d.weight` / `ssm_conv1d.weight` so `gdn_prepare` never
/// re-casts BF16 -> FP32 on every token).
pub(super) fn promotes_conv_to_f32(name: &str, encoding: &Encoding) -> bool {
    let is_f16_or_bf16 = matches!(
        encoding,
        Encoding::Gguf(GgufTensorType::F16 | GgufTensorType::BF16)
    ) || matches!(
        encoding,
        Encoding::Safe(dt) if matches!(dt.as_str(), "F16" | "BF16")
    );
    if !is_f16_or_bf16 {
        return false;
    }
    is_ple_conv_weight(name)
        || (is_linear_attn_conv_weight(name) && crate::accelerator::cuda_ops_available())
}

pub fn is_hot(name: &str) -> bool {
    name != "token_embd.weight"
        && name != "embed_tokens.weight"
        && name != "per_layer_token_embd.weight"
        && !name.contains(".ngram_embedding")
        && !name.contains(".ple_embedding.")
        && !is_auxiliary(name)
}

pub fn is_fixed_projection(name: &str, tensor: &Tensor) -> bool {
    is_hot(name)
        && (tensor.shape.len() <= 2
            || (tensor.shape.len() == 3 && tensor.shape[1] == 1 && is_conv1d_weight(name)))
        && !name.contains(".experts.")
        && !name.contains("_exps.")
}

/// Whether in-place Splash Tiled64 Q8_0 repacking is enabled on this host.
///
/// Active by default on macOS Metal GPU unless `MLX_QWEN4_TILED64=0` (or
/// `off`/`false`/`no`). Disabled on CUDA and CPU-only builds.
pub fn tiled64_enabled() -> bool {
    if !cfg!(target_os = "macos")
        || crate::accelerator::cuda_ops_available()
        || !crate::engine::persistence::compiled_forward_backend_available()
    {
        return false;
    }
    super::super::precision::Plan::current().allow_tiled64()
}

/// Pure-CPU predicate backing [`metal_nax_active`]: combines hardware NAX
/// availability with [`precision::Plan::current`] (`NAX_ACCUM`).
#[cfg(feature = "test-hooks")]
#[inline]
pub(in super::super) fn metal_nax_active_for(hw_nax_available: bool) -> bool {
    hw_nax_available && super::super::precision::Plan::current().allow_nax_accum()
}

/// True when Metal 4.0 NAX tensor-op hardware is available and permitted by
/// [`precision::Plan::current`] (which mirrors `MLX_QWEN4_FORCE_NON_NAX` and
/// `MLX_QWEN4_PLAN`). Short-circuits to `false` before querying Metal when
/// `Plan` forbids NAX accumulation.
pub(in super::super) fn metal_nax_active() -> bool {
    if !super::super::precision::Plan::current().allow_nax_accum() {
        return false;
    }
    unsafe { mlx_sys::mlx_metal_is_nax_available() }
}

/// Whether in-place Splash Tiled64 dense `Q8_0` repacking is enabled on this host.
///
/// Requires Metal 4.0 NAX (`metal_nax_active()`): Apple9 (M3/M4) has no
/// Metal 3.2 `simdgroup_matrix` MMA kernel for dense `Tiled64` `Q8_0` (falling
/// back to scalar `BM=8` during prefill), whereas row-major `Q8_0` hits MLX's
/// native Metal 3.2 `simdgroup_matrix` `quantized_matmul`. `q6k@t64` LM head
/// and routed `OutLayout::Tiled64` keep [`tiled64_enabled`] / `moe_tiled64_enabled`
/// ON for Apple9.
pub fn dense_tiled64_enabled() -> bool {
    tiled64_enabled() && metal_nax_active()
}

/// Whether `name` / `tensor` is an eligible resident dense 2-D `Q8_0`
/// projection that should be repacked in-place to Splash Tiled64 Q8_0.
///
/// Excludes `output.weight` / `lm_head.weight` (uses `Qwen4LmHeadQ8Argmax`),
/// shared experts (`ffn_*_shexp.weight`, read row-major by `Qwen4GroupedMoe`
/// and `Qwen4PrefillMoe`), demand-fetched tables, and routed experts.
pub fn is_tiled64_repack_candidate(name: &str, tensor: &Tensor) -> bool {
    if !dense_tiled64_enabled()
        || !matches!(tensor.encoding, Encoding::Gguf(GgufTensorType::Q8_0))
        || !is_fixed_projection(name, tensor)
        || tensor.shape.len() != 2
    {
        return false;
    }
    let (n, k) = (tensor.shape[0], tensor.shape[1]);
    if n < 64 || !n.is_multiple_of(64) || k < 64 || !k.is_multiple_of(64) {
        return false;
    }
    if name == "output.weight"
        || name == "lm_head.weight"
        || is_ssm_beta_alpha_weight(name)
        || name.ends_with(".ffn_gate_shexp.weight")
        || name.ends_with(".ffn_up_shexp.weight")
        || name.ends_with(".ffn_down_shexp.weight")
        || name.ends_with(".shared_expert.gate_proj.weight")
        || name.ends_with(".shared_expert.up_proj.weight")
        || name.ends_with(".shared_expert.down_proj.weight")
    {
        return false;
    }
    // Real Qwen4 GGUF dense projections live under `blk.*` or `output_hc_*`.
    // Keep synthetic non-model unit-test tensors (`proj.weight`, `down.weight`,
    // `up.weight`) in row-major affine Q8_0 so legacy kernel unit tests stay exact.
    name.starts_with("blk.") || name.starts_with("output_hc_")
}

/// Whether `name` / `tensor` is a `Q6_K` vocabulary head (`output.weight` /
/// `lm_head.weight`) eligible for `q6k@t64` (`OutLayout::Tiled64`) repacking.
pub fn is_q6k_t64_repack_candidate(name: &str, tensor: &Tensor) -> bool {
    if !tiled64_enabled()
        || (name != "output.weight" && name != "lm_head.weight")
        || !matches!(tensor.encoding, Encoding::Gguf(GgufTensorType::Q6K))
        || tensor.shape.len() != 2
    {
        return false;
    }
    let (rows, width) = (tensor.shape[0], tensor.shape[1]);
    rows >= 64 && rows.is_multiple_of(64) && width >= 256 && width.is_multiple_of(256)
}

impl Tensor {
    // Only fixed linear projections use this representation. Convolution and
    // normalization retain their FP32 arithmetic; routed and optional banks
    // must not silently acquire another dense copy.
    fn dense_projection_cache_bytes(&self, name: &str) -> Result<u64> {
        let f32 = matches!(&self.encoding, Encoding::Safe(t) if t == "F32")
            || matches!(self.encoding, Encoding::Gguf(GgufTensorType::F32));
        if !f32
            || !is_fixed_projection(name, self)
            || name.contains("conv1d")
            || !(self.shape.len() == 2
                || name.ends_with(".ffn_gate_inp_shexp.weight")
                || name.ends_with(".shared_expert_gate.weight"))
        {
            return Ok(0);
        }
        Ok(self.runtime_bytes()? / 2)
    }

    pub fn bank_bytes(&self, name: &str) -> Result<u64> {
        // Quantized `hc_*_inject` (`[4, 4H]`, e.g. split from Q8_0
        // `hc_*_down_inject`) and `ssm_beta_alpha` (`[64, H]`) are dequantized
        // once into BF16 at bank prepare time so Metal `hc_down_inject_fused`
        // and `small_dense_bf16(..., out_f32=true)` run in one dispatch.
        if (is_hc_inject_weight(name) && self.is_gguf_quantized())
            || is_ssm_beta_alpha_bf16_candidate(name, self)
        {
            let n = self
                .shape
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
                .ok_or_else(|| err("Resident compute weight size overflow"))?;
            return n
                .checked_mul(2)
                .ok_or_else(|| err("Resident compute weight size overflow"));
        }
        // F16/BF16 `ple_conv1d` / `ple.conv1d` (and CUDA `linear_attn.conv1d` /
        // `ssm_conv1d`) are promoted once to F32 at bank prepare time.
        if promotes_conv_to_f32(name, &self.encoding) {
            let n = self
                .shape
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
                .ok_or_else(|| err("Resident compute weight size overflow"))?;
            return n
                .checked_mul(4)
                .ok_or_else(|| err("Resident compute weight size overflow"));
        }
        // Plan conservatively at row-major `runtime_bytes()` (36/32 B/weight for
        // Q8_0) even for `Tiled64Q8` repack candidates: if repack declines at
        // load (e.g. OOM or missing symbol), falling back to row-major must not
        // exceed the admitted load plan. After repack succeeds, `Weight::bytes()`
        // records the actual reduced 34/32 B/weight footprint in `install_bank`.
        self.runtime_bytes()?
            .checked_add(self.dense_projection_cache_bytes(name)?)
            .ok_or_else(|| err("Resident compute weight size overflow"))
    }

    pub fn runtime_bytes(&self) -> Result<u64> {
        let n = self
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
            .ok_or_else(|| err("Hot tensor size overflow"))?;
        // Includes symmetric affine minima reconstructed by the importer.
        let (num, den) = match &self.encoding {
            Encoding::Safe(_) => return Ok(self.bytes),
            Encoding::SafeFp8E4M3(_) => return Ok(self.bytes.saturating_mul(2)),
            Encoding::SafeMxfp8(sc) => return Ok(self.bytes.saturating_add(sc.bytes)),
            Encoding::Gguf(t) => match t {
                GgufTensorType::F32 => (4, 1),
                GgufTensorType::F16 | GgufTensorType::BF16 => (2, 1),
                GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (20, 32),
                GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (24, 32),
                GgufTensorType::Q8_0 => (36, 32),
                // E8M0 scale byte + 16 nibble bytes, no biases.
                GgufTensorType::MXFP4 => (17, 32),
                // 4 UE4M3 scale bytes + 32 nibble bytes, no biases.
                GgufTensorType::NVFP4 => (36, 64),
                // 64 code bytes + 32 unpacked (sc, m) bytes + (d, dmin).
                GgufTensorType::Q2K => (100, 256),
                GgufTensorType::Q3K => (114, 256),
                GgufTensorType::Q4K => (148, 256),
                GgufTensorType::Q5K => (180, 256),
                GgufTensorType::Q6K => (210, 256),
                GgufTensorType::IQ4NL => (19, 32),
                GgufTensorType::IQ4XS => (138, 256),
                // The grid formats keep ggml's bytes (gguf_kquant.rs); IQ1_M
                // adds the 2-byte f16 d the contract makes explicit, IQ3_S
                // the 4 bytes of its scale nibbles stored one per byte.
                GgufTensorType::IQ3S => (114, 256),
                GgufTensorType::IQ2XXS => (66, 256),
                GgufTensorType::IQ2XS => (74, 256),
                GgufTensorType::IQ2S => (82, 256),
                GgufTensorType::IQ3XXS => (98, 256),
                GgufTensorType::IQ1S => (50, 256),
                GgufTensorType::IQ1M => (58, 256),
                GgufTensorType::PQ2_0 => {
                    return Err(err("Qwen4 does not support PQ2_0 tensor residency"));
                }
                GgufTensorType::MXFP8 => {
                    return Err(err("Qwen4 does not support MXFP8 tensor residency"));
                }
            },
        };
        n.checked_mul(num)
            .map(|n| n / den)
            .ok_or_else(|| err("Hot tensor size overflow"))
    }
}

impl Weight {
    pub fn tiled_expert_rows(
        &self,
        x: &MxArray,
        ids: &MxArray,
        tiles: &MxArray,
        experts: usize,
    ) -> Result<Option<MxArray>> {
        let (Some(scales), Some(biases)) = (&self.scales, &self.biases) else {
            return Ok(None);
        };
        crate::kernels::qwen4::metal::expert_prefill(
            x,
            ids,
            tiles,
            &self.values,
            scales,
            biases,
            experts,
            self.group,
            self.bits,
            &self.mode,
        )
    }

    pub fn slice_rows(&self, start: usize, rows: usize) -> Result<Self> {
        if let Some(t64) = self.tiled64_q8()? {
            if rows == 0 || start.checked_add(rows).is_none_or(|end| end > t64.n) {
                return Err(err("Tiled64 Q8_0 slice_rows range is out of bounds"));
            }
            if start.is_multiple_of(64) && rows.is_multiple_of(64) {
                let tile_start = (start / 64) as i64;
                let tile_end = ((start + rows) / 64) as i64;
                let plane0 = t64.plane0.slice_axis(0, tile_start, tile_end)?;
                let meta = t64.meta.slice_axis(0, tile_start, tile_end)?;
                return Self::from_tiled64(plane0, meta);
            }
            // Unaligned row slice (e.g. `Store::read` of single rows in tests):
            // untile only the covering 64-row tile span and slice exact rows.
            let tile_start = start / 64;
            let tile_end = (start + rows).div_ceil(64);
            let sub = Self::from_tiled64(
                t64.plane0
                    .slice_axis(0, tile_start as i64, tile_end as i64)?,
                t64.meta.slice_axis(0, tile_start as i64, tile_end as i64)?,
            )?;
            let local_start = (start - tile_start * 64) as i64;
            let values =
                sub.dense_pending()?
                    .slice_axis(0, local_start, local_start + rows as i64)?;
            return Ok(Self {
                values,
                dense_bf16: None,
                scales: None,
                biases: None,
                group: 0,
                bits: 0,
                mode: String::new(),
                q8_symmetric_128: false,
                qlinear: None,
            });
        }
        if self.mode == "q6k@t64"
            && let (Some(scales), Some(biases)) = (&self.scales, &self.biases)
        {
            let total = self.values.shape_at(0)? as usize;
            if rows == 0 || start.checked_add(rows).is_none_or(|end| end > total) {
                return Err(err("Tiled64 Q6_K slice_rows range is out of bounds"));
            }
            if start.is_multiple_of(64) && rows.is_multiple_of(64) {
                let s = start as i64;
                let e = (start + rows) as i64;
                return Ok(Self {
                    values: self.values.slice_axis(0, s, e)?,
                    dense_bf16: None,
                    scales: Some(scales.slice_axis(0, s, e)?),
                    biases: Some(biases.slice_axis(0, s, e)?),
                    qlinear: None,
                    ..self.clone()
                }
                .with_cached_qlinear());
            }
            // Unaligned row slice (e.g. `Store::read` of single rows in tests):
            // untile only the covering 64-row tile span back to row-major `"q6k"`
            // so callers (including `.dense()`) work seamlessly.
            let tile_start = (start / 64) * 64;
            let tile_end = (start + rows).div_ceil(64) * 64;
            let local_start = (start - tile_start) as i64;
            let local_end = local_start + rows as i64;
            let w_rm = crate::models::quant_dispatch::kquant_untile_rows(
                &self
                    .values
                    .slice_axis(0, tile_start as i64, tile_end as i64)?,
                6,
            )?;
            let s_rm = crate::models::quant_dispatch::kquant_untile_rows(
                &scales.slice_axis(0, tile_start as i64, tile_end as i64)?,
                16,
            )?;
            let b_rm = crate::models::quant_dispatch::kquant_untile_rows(
                &biases.slice_axis(0, tile_start as i64, tile_end as i64)?,
                1,
            )?;
            return Ok(Self {
                values: w_rm.slice_axis(0, local_start, local_end)?,
                dense_bf16: None,
                scales: Some(s_rm.slice_axis(0, local_start, local_end)?),
                biases: Some(b_rm.slice_axis(0, local_start, local_end)?),
                group: self.group,
                bits: self.bits,
                mode: "q6k".into(),
                q8_symmetric_128: false,
                qlinear: None,
            }
            .with_cached_qlinear());
        }
        let slice = |a: &MxArray| a.slice_axis(0, start as i64, (start + rows) as i64);
        Ok(Self {
            values: slice(&self.values)?,
            dense_bf16: self.dense_bf16.as_ref().map(slice).transpose()?,
            scales: self.scales.as_ref().map(slice).transpose()?,
            biases: self.biases.as_ref().map(slice).transpose()?,
            qlinear: None,
            ..self.clone()
        }
        .with_cached_qlinear())
    }

    pub fn concatenate_rows(weights: &[Arc<Self>]) -> Result<Self> {
        let first = weights
            .first()
            .ok_or_else(|| err("Cannot concatenate an empty resident weight list"))?;
        if weights.iter().any(|w| {
            w.mode != first.mode
                || w.bits != first.bits
                || w.group != first.group
                || w.scales.is_some() != first.scales.is_some()
                || w.biases.is_some() != first.biases.is_some()
        }) {
            return Err(err("Incompatible resident weight chunks"));
        }
        if let Some(first_t64) = first.tiled64_q8()? {
            let mut planes = Vec::with_capacity(weights.len());
            let mut metas = Vec::with_capacity(weights.len());
            for w in weights {
                let Some(t64) = w.tiled64_q8()? else {
                    return Err(err("Incompatible Tiled64 Q8_0 weight chunks"));
                };
                if t64.k != first_t64.k {
                    return Err(err("Tiled64 Q8_0 weight chunks have mismatched widths"));
                }
                planes.push(t64.plane0);
                metas.push(t64.meta);
            }
            let plane0 = MxArray::concatenate_many(planes, Some(0))?;
            let meta = MxArray::concatenate_many(metas, Some(0))?;
            return Self::from_tiled64(plane0, meta);
        }
        let values =
            MxArray::concatenate_many(weights.iter().map(|w| &w.values).collect(), Some(0))?;
        let scales = if first.scales.is_some() {
            let arrays = weights
                .iter()
                .map(|w| w.scales.as_ref())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| err("Resident weight chunk is missing scales"))?;
            Some(MxArray::concatenate_many(arrays, Some(0))?)
        } else {
            None
        };
        let biases = if first.biases.is_some() {
            let arrays = weights
                .iter()
                .map(|w| w.biases.as_ref())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| err("Resident weight chunk is missing biases"))?;
            Some(MxArray::concatenate_many(arrays, Some(0))?)
        } else {
            None
        };
        Ok(Self {
            values,
            scales,
            biases,
            // Never retain a cached view of only the first input's rows.
            dense_bf16: weights
                .iter()
                .map(|w| w.dense_bf16.as_ref())
                .collect::<Option<Vec<_>>>()
                .map(|arrays| MxArray::concatenate_many(arrays, Some(0)))
                .transpose()?,
            q8_symmetric_128: weights.iter().all(|w| w.q8_symmetric_128),
            qlinear: None,
            ..first.as_ref().clone()
        }
        .with_cached_qlinear())
    }

    pub fn gather_rows(
        &self,
        x: &MxArray,
        indices: &MxArray,
        experts: usize,
        sorted: bool,
    ) -> Result<MxArray> {
        if let Some(t64) = self.tiled64_q8()? {
            if experts != 1 {
                return Err(err(
                    "Tiled64 Q8_0 bank does not support multi-expert gather",
                ));
            }
            let count = x.shape_at(0)?;
            let flat = x.reshape(&[1, count, t64.k as i64])?;
            let out = self.tiled64_col_exact_rows(&flat)?;
            return out.reshape(&[count, 1, t64.n as i64]);
        }
        let shape = self.values.shape()?;
        let view = |a: &MxArray| {
            let s = a.shape()?;
            a.reshape(&[experts as i64, s[0] / experts as i64, s[1]])
        };
        if experts == 0 || shape.len() != 2 || shape[0] % experts as i64 != 0 {
            return Err(err("Invalid resident expert shape"));
        }
        if let Some(scales) = &self.scales {
            let w = view(&self.values)?;
            let scales = view(scales)?;
            let biases = self.biases.as_ref().map(view).transpose()?;
            let mode = std::ffi::CString::new(self.mode.as_str()).map_err(err)?;
            // MLX runs sorted rows through its batched kernel from 16 rows
            // and 4 rows per bank expert, else through a per-row GEMV that
            // rounds differently; a slot piece of a window must keep the
            // window's kernel, so a sorted call pads up to that floor.
            let rows = indices.size()? as i64;
            let floor = (4 * experts as i64).max(16);
            let padded = if sorted && rows > 0 && rows < floor && x.shape_at(0)? == rows {
                let shape = x.shape()?;
                let mut pad = shape.to_vec();
                pad[0] = floor - rows;
                let x = MxArray::concatenate(x, &MxArray::zeros(&pad, Some(x.dtype()?))?, 0)?;
                let last = indices.slice_axis(0, rows - 1, rows)?;
                let indices =
                    MxArray::concatenate(indices, &last.broadcast_to(&[floor - rows])?, 0)?;
                Some((x, indices))
            } else {
                None
            };
            let (x_in, indices_in) = padded.as_ref().map_or((x, indices), |(x, i)| (x, i));
            let out = unsafe {
                mlx_sys::mlx_gather_qmm(
                    x_in.as_raw_ptr(),
                    w.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases
                        .as_ref()
                        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
                    std::ptr::null_mut(),
                    indices_in.as_raw_ptr(),
                    true,
                    self.group,
                    self.bits,
                    mode.as_ptr(),
                    sorted,
                )
            };
            let out = MxArray::from_handle(out, "Qwen4 resident gather")?;
            let out = if padded.is_some() {
                out.slice_axis(0, 0, rows)?
            } else {
                out
            };
            if self.mode == "affine" {
                out.astype(x.dtype()?)
            } else {
                Ok(out)
            }
        } else {
            x.gather_mm(
                &view(&self.values)?
                    .transpose(Some(&[0, 2, 1]))?
                    .astype(x.dtype()?)?,
                indices,
                false,
            )
        }
    }
}

impl Store {
    pub fn is_auxiliary(&self, name: &str) -> bool {
        is_auxiliary_with_mtp(name, self.inline_mtp_block)
    }

    pub(super) fn is_hot(&self, name: &str) -> bool {
        is_hot(name)
            && !is_inline_mtp_tensor(name, self.inline_mtp_block)
            && !(self.decision_only && matches!(name, "output.weight" | "lm_head.weight"))
    }

    pub(super) fn is_fixed_projection(&self, name: &str, tensor: &Tensor) -> bool {
        self.is_hot(name)
            && (tensor.shape.len() <= 2
                || (tensor.shape.len() == 3 && tensor.shape[1] == 1 && is_conv1d_weight(name)))
            && !name.contains(".experts.")
            && !name.contains("_exps.")
    }

    pub(super) fn is_fixed_projection_or_inline_mtp(&self, name: &str, tensor: &Tensor) -> bool {
        (self.is_hot(name) || is_inline_mtp_tensor(name, self.inline_mtp_block))
            && (tensor.shape.len() <= 2
                || (tensor.shape.len() == 3 && tensor.shape[1] == 1 && is_conv1d_weight(name)))
            && !name.contains(".experts.")
            && !name.contains("_exps.")
    }

    pub fn hot_bytes(&self) -> Result<u64> {
        let tensor_bytes = self
            .tensors
            .iter()
            .filter(|(name, _)| self.is_hot(name))
            .try_fold(0u64, |n, (name, t)| {
                n.checked_add(t.bank_bytes(name)?)
                    .ok_or_else(|| err("Hot weight inventory overflow"))
            })?;
        tensor_bytes
            .checked_add(self.nvfp4_expert_bytes())
            .ok_or_else(|| err("Hot weight inventory overflow"))
    }

    pub fn resident_bank(&self, name: &str) -> Option<Arc<Weight>> {
        self.banks.get(name).cloned()
    }

    /// Return a cached zero-copy `[rows, K]` row-slice view of a resident dense
    /// 2-D bank `name` starting at `start`, evaluated once so repeated narrow
    /// projections (e.g. safetensors `index_qk_proj` K-only `[512..640]` when
    /// `!need_indexer_q`) emit zero per-token `Slice` nodes and zero extra VRAM.
    pub(in super::super) fn resident_dense_row_slice(
        &mut self,
        name: &str,
        start: usize,
        rows: usize,
    ) -> Result<Option<Arc<Weight>>> {
        let key = (name.to_owned(), format!("slice:{start}:{rows}"));
        if let Some(cached) = self.paired_banks.get(&key) {
            return Ok(Some(cached.clone()));
        }
        let Some(bank) = self.banks.get(name).cloned() else {
            return Ok(None);
        };
        if bank.scales.is_some() || bank.values.ndim()? != 2 {
            return Ok(None);
        }
        let total = bank.values.shape_at(0)? as usize;
        if rows == 0 || start.checked_add(rows).is_none_or(|end| end > total) {
            return Ok(None);
        }
        let sliced = Arc::new(bank.slice_rows(start, rows)?);
        let arrays: Vec<&MxArray> = [Some(&sliced.values), sliced.dense_bf16.as_ref()]
            .into_iter()
            .flatten()
            .collect();
        MxArray::eval_arrays_with_context(&arrays, "Qwen4 resident row slice")?;
        self.paired_banks.insert(key, sliced.clone());
        Ok(Some(sliced))
    }

    pub(in super::super) fn resident_qlinear(
        &self,
        name: &str,
    ) -> Option<&crate::models::quantized_linear::QuantizedLinear> {
        self.banks.get(name)?.qlinear()
    }

    pub fn prepare_hot(&mut self) -> Result<()> {
        if self.plan.direct || self.slot_bank_budget.is_some() {
            self.prepare_hot_with_policy(&mut super::super::memory::admit_direct)
        } else {
            self.prepare_hot_with_policy(&mut super::super::memory::admit)
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prepare_fixture_hot(&mut self) -> Result<()> {
        self.prepare_hot_with_policy(&mut |_| Ok(()))
    }

    fn prepare_hot_with_policy(&mut self, admit: &mut impl FnMut(u64) -> Result<()>) -> Result<()> {
        self.prepare_hot_with_admission(admit)?;
        if let (Some(experts), Some(top)) = (
            self.metadata
                .get("qwen4exp.expert_count")
                .and_then(GgufMetaValue::as_u64),
            self.metadata
                .get("qwen4exp.expert_used_count")
                .and_then(GgufMetaValue::as_u64),
        ) {
            self.plan.partial_expert_slots =
                self.expert_slot_capacity(experts as usize, top as usize)?;
        }
        Ok(())
    }

    pub fn prepare_hot_with_admission(
        &mut self,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        if !self.banks.is_empty() {
            return Ok(());
        }
        if !self.slots.is_empty() && !self.plan.direct {
            return Err(err(
                "Qwen4 bank residency must be prepared before expert execution",
            ));
        }
        let names = self.projection_bank_names()?;
        if names.is_empty() {
            return Ok(());
        }
        // The store's cap is a plan number the host never grants in one piece
        // (Splash `ExpertStore` starts at its floor; the plan counts the rest
        // as `hostHeldBackBytes`): admit the banks this call builds. Slots,
        // each dense bank and the draft banks pass their own gates.
        if !self.plan.direct {
            let mut banks = 0u64;
            for name in &names {
                banks = banks.saturating_add(self.descriptor(name)?.bank_bytes(name)?);
            }
            admit(banks)?;
        }
        if self.prepare_banks(names, admit)? && admit(super::super::memory::WORKING_BYTES).is_ok() {
            self.prebuild_qsa_triple_banks()?;
            self.try_pin_safe_embed_tokens(admit)?;
            return Ok(());
        }
        // No decoder output can hold these banks during bootstrap. Release the
        // abandoned plan completely before resizing; never allocate a second
        // model alongside it or count another owner's memory as ours.
        self.banks.clear();
        self.paired_banks.clear();
        self.dense_cache.clear();
        self.cache.clear();
        self.window_banks.clear();
        self.row_bank.clear();
        self.order.clear();
        self.recency.clear();
        self.protected.clear();
        self.protected_bytes = 0;
        self.bank_bytes = 0;
        self.mtp_banks_declined = false;
        self.cache_bytes = if self.plan.direct { self.slot_bytes } else { 0 };
        self.growth_bytes = 0;
        self.plan.resident_bank_bytes.store(0, Ordering::Relaxed);
        if !self.plan.direct {
            self.plan.partial_expert_slots = 0;
        }
        crate::array::memory::synchronize_and_clear_cache();
        if !self.plan.direct {
            self.slot_capacity = None;
        }
        let names = self.projection_bank_names()?;
        if !self.prepare_banks(names, admit)? {
            return Err(err(
                "Qwen4 partial residency lost first-request headroom during load",
            ));
        }
        admit(super::super::memory::WORKING_BYTES)?;
        self.prebuild_qsa_triple_banks()
    }

    /// Best-effort GPU/unified-RAM residency for SafeTensors
    /// `embed_tokens.weight` (<= 1 GiB) on direct loads (e.g. NVFP4): keeps
    /// `is_hot("embed_tokens.weight") == false` while eliminating thousands of
    /// per-wave file reads during prefill/draft/verify whenever live headroom
    /// comfortably holds both the unloaded direct experts and the pinned table.
    fn try_pin_safe_embed_tokens(
        &mut self,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        const EMBED_NAME: &str = "embed_tokens.weight";
        if self.gguf || !self.plan.direct || self.banks.contains_key(EMBED_NAME) {
            return Ok(());
        }
        let Some(tensor) = self.tensors.get(EMBED_NAME) else {
            return Ok(());
        };
        if tensor.shape.len() != 2 || tensor.is_gguf() {
            return Ok(());
        }
        let size = tensor.bank_bytes(EMBED_NAME)?;
        if size == 0 || size > (1u64 << 30) {
            return Ok(());
        }
        let staging = self.import_staging_bytes()?;
        // Ensure `self.read` inside `prepare_banks` has staging headroom so
        // `evict_to` never trips on a tight fixture `cache_limit`.
        if self.bank_bytes.saturating_add(staging) > self.cache_limit {
            return Ok(());
        }
        // Direct NVFP4 experts load right after `prepare_hot()` in
        // `prepare_post_hot_banks()`. Require live headroom for BOTH the
        // unloaded direct experts AND 2x temporary duplication during
        // `prepare_banks` plus `WORKING_BYTES`.
        let unloaded_direct = self.plan.direct_bytes.saturating_sub(self.slot_bytes);
        let headroom_need = unloaded_direct
            .saturating_add(size.saturating_mul(2))
            .saturating_add(super::super::memory::WORKING_BYTES);
        if admit(headroom_need).is_err() {
            tracing::debug!(
                "qwen4 skipping GPU pin of {EMBED_NAME} ({:.1} MiB): insufficient live headroom beside unloaded direct banks",
                size as f64 / (1024.0 * 1024.0),
            );
            return Ok(());
        }
        if !self.prepare_banks(vec![EMBED_NAME.to_owned()], admit)? {
            return Ok(());
        }
        // Ensure `cache_limit` covers pinned banks + planned direct banks +
        // import staging so subsequent cold reads (e.g. lazy vision weights)
        // never fail `evict_to(cache_limit - import_staging_bytes)`. Because
        // `embed_tokens.weight` is now resident in GPU RAM, `live.active_bytes`
        // already reflects it for `plan_engine_with_margin`.
        let required_limit = self
            .bank_bytes
            .saturating_add(self.slot_bytes.max(self.plan.direct_bytes))
            .saturating_add(staging);
        if required_limit > self.cache_limit {
            self.cache_limit = required_limit;
            self.plan.budget = required_limit;
        }
        tracing::info!(
            "qwen4 pinned SafeTensors {EMBED_NAME} ({:.1} MiB) in resident bank",
            size as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    /// Release an optional SafeTensors `embed_tokens.weight` bank so a tight
    /// configured `max_memory_bytes` / `max_context_tokens` budget can replan
    /// with streamed embeddings instead of failing to load.
    pub fn unpin_safe_embed_tokens(&mut self) -> bool {
        const EMBED_NAME: &str = "embed_tokens.weight";
        if self.gguf {
            return false;
        }
        let Some(removed) = self.banks.remove(EMBED_NAME) else {
            return false;
        };
        let freed = removed.bytes().unwrap_or_else(|_| {
            self.tensors
                .get(EMBED_NAME)
                .and_then(|t| t.bank_bytes(EMBED_NAME).ok())
                .unwrap_or(0)
        });
        drop(removed);
        self.bank_bytes = self.bank_bytes.saturating_sub(freed);
        self.cache_bytes = self.cache_bytes.saturating_sub(freed);
        let floor = self.cache_bytes.max(
            self.bank_bytes
                .saturating_add(self.slot_bytes.max(self.plan.direct_bytes)),
        );
        self.cache_limit = self.cache_limit.saturating_sub(freed).max(floor);
        self.plan.budget = self.cache_limit;
        self.plan
            .resident_bank_bytes
            .store(self.bank_bytes, Ordering::Relaxed);
        crate::array::memory::synchronize_and_clear_cache();
        tracing::info!(
            "qwen4 evicted optional SafeTensors {EMBED_NAME} ({:.1} MiB) to fit configured budget/context",
            freed as f64 / (1024.0 * 1024.0),
        );
        true
    }

    pub fn projection_bank_names(&self) -> Result<Vec<String>> {
        // Compare the checkpoint's actual sizes with the bootstrap budget.
        // Fixed projections get at most a quarter, leaving most RAM for experts.
        let mut names = Vec::new();
        let mut bytes = 0u64;
        // Full direct experts are gated separately: fixed banks may take all
        // but the row cache the store plan holds.
        let cap = if self.plan.direct {
            self.cache_limit
                .saturating_sub(self.slot_bytes.max(self.plan.direct_bytes))
                .saturating_sub(self.store_plan.map_or(0, |store| store.row_cache_bytes))
        } else {
            self.cache_limit / 4
        };
        for (name, tensor) in &self.tensors {
            if !self.is_fixed_projection(name, tensor) {
                continue;
            }
            let size = tensor.bank_bytes(name)?;
            // An unusual dense/BF16 checkpoint keeps its bounded chunk path.
            if size > 1 << 30 || size > cap.saturating_sub(bytes) {
                return Ok(Vec::new());
            }
            bytes += size;
            names.push(name.clone());
        }
        // In direct or partial-slot residency (matching `load_inventory`), also
        // admit a quantized `token_embd.weight` (<= 1 GiB) so token lookups hit
        // the zero-I/O in-RAM take+dequant path while keeping
        // `is_hot("token_embd.weight") == false`.
        if (self.plan.direct || self.slot_bank_budget.is_some())
            && let Some(tensor) = self.tensors.get("token_embd.weight")
            && tensor.is_gguf_quantized()
        {
            let size = tensor.bank_bytes("token_embd.weight")?;
            if size <= 1 << 30 && size <= cap.saturating_sub(bytes) {
                names.push("token_embd.weight".to_owned());
            }
        }
        if let Some(source) = &self.gguf_source {
            let shard_idx: HashMap<&Path, usize> = source
                .shards
                .iter()
                .enumerate()
                .map(|(i, s)| (s.path.as_path(), i))
                .collect();
            let mut ordered: Vec<(usize, u64, String)> = names
                .into_iter()
                .map(|name| {
                    let (shard, offset) =
                        self.tensors.get(&name).map_or((usize::MAX, u64::MAX), |t| {
                            (
                                shard_idx
                                    .get(t.path.as_path())
                                    .copied()
                                    .unwrap_or(usize::MAX),
                                t.offset,
                            )
                        });
                    (shard, offset, name)
                })
                .collect();
            ordered.sort();
            return Ok(ordered.into_iter().map(|(_, _, name)| name).collect());
        }
        names.sort();
        Ok(names)
    }

    fn prepare_q6k_t64_direct(&mut self, name: &str, d: &Tensor) -> Result<Option<Weight>> {
        use crate::array::alloc::OutLayout;
        use crate::utils::gguf_gpu::{
            GpuRepackKind, RepackDst, gpu_repack_available, gpu_repack_band,
            gpu_repack_supports_kind,
        };
        if d.path.as_os_str().is_empty()
            || !gpu_repack_available()
            || !gpu_repack_supports_kind(GpuRepackKind::Q6K)
        {
            return Ok(None);
        }
        let rows = d.rows()?;
        let width = d.width()?;
        let row_bytes = d.row_bytes()? as usize;
        let info = GgufTensorInfo {
            name: name.to_owned(),
            n_dims: 2,
            dims: vec![width as u64, rows as u64],
            tensor_type: GgufTensorType::Q6K,
            offset: 0,
        };
        let (mut dst, _) =
            RepackDst::alloc_for_kind(&info, GpuRepackKind::Q6K, OutLayout::Tiled64)?;
        let max_band_rows = ((MAX_READ_BYTES as usize / row_bytes.max(1)) / 64).max(1) * 64;
        let band_rows = max_band_rows.min(4096).min(rows);
        let (staging, ptr, staging_cap) =
            MxArray::alloc_uninit(&[(band_rows * row_bytes) as i64], DType::Uint8)?;
        let file = self.file(&d.path)?;
        for row0 in (0..rows).step_by(band_rows) {
            let take = (rows - row0).min(band_rows);
            let byte_len = take * row_bytes;
            if byte_len > staging_cap {
                return Err(err("Q6_K Tiled64 repack staging overflow"));
            }
            let file_off = d.offset + (row0 as u64) * (row_bytes as u64);
            // SAFETY: `ptr.0` owns `staging_cap >= byte_len` writable bytes,
            // and the previous band's GPU eval completed before reuse.
            let buf = unsafe { std::slice::from_raw_parts_mut(ptr.0, byte_len) };
            file.read_exact_at(buf, file_off).map_err(err)?;
            self.count_bytes_read(byte_len as u64);
            dst = gpu_repack_band(
                &staging,
                0,
                GpuRepackKind::Q6K,
                OutLayout::Tiled64,
                width as u32,
                row0 as u32,
                take as u32,
                dst,
            )?;
            let eval_list: Vec<&MxArray> =
                [Some(&dst.weight), dst.scales.as_ref(), dst.biases.as_ref()]
                    .into_iter()
                    .flatten()
                    .collect();
            MxArray::eval_arrays_with_context(&eval_list, "Qwen4 Q6_K Tiled64 repack band")?;
        }
        Ok(Some(
            Weight {
                values: dst.weight,
                dense_bf16: None,
                scales: dst.scales,
                biases: dst.biases,
                group: 16,
                bits: 6,
                mode: "q6k@t64".into(),
                q8_symmetric_128: false,
                qlinear: None,
            }
            .with_cached_qlinear(),
        ))
    }

    pub fn prepare_banks(
        &mut self,
        names: Vec<String>,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        for name in &names {
            let d = self.descriptor(name)?;
            // Bound concatenation's temporary duplication independently of the
            // full model. The released quantized expert matrices are <1 GiB.
            if d.bank_bytes(name)? > 1 << 30 {
                return Err(err(format!(
                    "Resident tensor {name} exceeds the 1 GiB bank budget"
                )));
            }
        }
        let use_gguf_parallel = self.gguf
            && self.gguf_source.is_some()
            && crate::utils::gguf_gpu::gpu_repack_available()
            && if cfg!(target_os = "macos") {
                crate::accelerator::metal_ops_available()
                    && !crate::accelerator::cuda_ops_available()
            } else {
                super::super::cuda_qwen4_fast_enabled() && crate::accelerator::cuda_ops_available()
            };
        if use_gguf_parallel {
            return self.prepare_banks_gguf_parallel(names, admit);
        }
        #[cfg(not(target_os = "macos"))]
        if !self.gguf
            && super::super::cuda_qwen4_fast_enabled()
            && crate::accelerator::cuda_ops_available()
        {
            return self.prepare_banks_cuda_fallback(names, admit);
        }
        self.prepare_banks_serial_fallback(names, admit)
    }

    fn prepare_banks_serial_fallback(
        &mut self,
        names: Vec<String>,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        for name in names {
            let d = self.descriptor(&name)?.clone();
            // Both imported chunks and the concatenated bank coexist until
            // evaluation completes. Preserve the first request's allowance at
            // every growth step, including the final bank.
            if admit(d.bank_bytes(&name)?.saturating_mul(2) + super::super::memory::WORKING_BYTES)
                .is_err()
            {
                return Ok(false);
            }
            if is_q6k_t64_repack_candidate(&name, &d)
                && let Some(bank) = self.prepare_q6k_t64_direct(&name, &d)?
            {
                self.install_bank(name, bank)?;
                super::super::memory::maintain_freelist(self.plan.physical_bytes);
                continue;
            }
            let staging_rows = (MAX_READ_BYTES as usize / (d.width()? * 4)).clamp(1, 4096);
            // Share exact prepared-cache keys with streamed expert reads.
            // Otherwise full-bank loading creates overlapping 4096-row files
            // and can fill the disk budget with duplicate representations.
            let chunk = if d.shape.len() == 3 && name.contains("_exps.") {
                d.shape[1].min(staging_rows)
            } else {
                staging_rows
            };
            let mut chunks = Vec::new();
            let rows = d.rows()?;
            let requests: Vec<_> = (0..rows)
                .step_by(chunk)
                .map(|start| (name.clone(), start, (rows - start).min(chunk)))
                .collect();
            for batch in requests.chunks(8) {
                chunks.extend(self.read_expert_batch(batch)?);
            }
            let mut bank = Weight::concatenate_rows(&chunks)?;
            if self.is_fixed_projection_or_inline_mtp(&name, &d)
                && d.dense_projection_cache_bytes(&name)? != 0
            {
                bank.dense_bf16 = Some(bank.values.astype(DType::BFloat16)?);
            } else if (is_hc_inject_weight(&name) || is_ssm_beta_alpha_bf16_candidate(&name, &d))
                && bank.scales.is_some()
            {
                bank = Weight {
                    values: bank.dense_pending()?,
                    dense_bf16: None,
                    scales: None,
                    biases: None,
                    group: 0,
                    bits: 0,
                    mode: String::new(),
                    q8_symmetric_128: false,
                    qlinear: None,
                };
            } else if promotes_conv_to_f32(&name, &d.encoding)
                && bank.scales.is_none()
                && bank.values.dtype()? != DType::Float32
            {
                bank.values = bank.values.astype(DType::Float32)?;
            } else if is_q6k_t64_repack_candidate(&name, &d)
                && bank.mode == "q6k"
                && let (Some(scales), Some(biases)) = (&bank.scales, &bank.biases)
            {
                bank = Weight {
                    values: crate::models::quant_dispatch::kquant_tile_rows(&bank.values, 6)?,
                    dense_bf16: None,
                    scales: Some(crate::models::quant_dispatch::kquant_tile_rows(scales, 16)?),
                    biases: Some(crate::models::quant_dispatch::kquant_tile_rows(biases, 1)?),
                    group: bank.group,
                    bits: bank.bits,
                    mode: "q6k@t64".into(),
                    q8_symmetric_128: false,
                    qlinear: None,
                }
                .with_cached_qlinear();
            } else if self.is_fixed_projection_or_inline_mtp(&name, &d)
                && is_tiled64_repack_candidate(&name, &d)
            {
                bank = bank.try_into_tiled64()?;
            }
            let arrays: Vec<_> = if let Some(t64) = bank.tiled64_q8()? {
                vec![t64.plane0, t64.meta, &bank.values]
            } else {
                [
                    Some(&bank.values),
                    bank.dense_bf16.as_ref(),
                    bank.scales.as_ref(),
                    bank.biases.as_ref(),
                ]
                .into_iter()
                .flatten()
                .collect()
            };
            MxArray::eval_arrays_with_context(&arrays, "Qwen4 prepare resident bank")?;
            if super::super::cuda_qwen4_fast_enabled() {
                let mut promoted = false;
                if let Some(dev_v) = bank.values.ensure_cuda_device()? {
                    bank.values = dev_v;
                    promoted = true;
                }
                if let Some(bf16) = &bank.dense_bf16
                    && let Some(dev_b) = bf16.ensure_cuda_device()?
                {
                    bank.dense_bf16 = Some(dev_b);
                    promoted = true;
                }
                if let Some(s) = &bank.scales
                    && let Some(dev_s) = s.ensure_cuda_device()?
                {
                    bank.scales = Some(dev_s);
                    promoted = true;
                }
                if let Some(b) = &bank.biases
                    && let Some(dev_b) = b.ensure_cuda_device()?
                {
                    bank.biases = Some(dev_b);
                    promoted = true;
                }
                if promoted {
                    bank = bank.with_cached_qlinear();
                }
            }
            self.install_bank(name, bank)?;
            drop(chunks);
            super::super::memory::maintain_freelist(self.plan.physical_bytes);
        }
        Ok(true)
    }

    /// Replace the LRU rows of `name` with one resident bank, outside the LRU
    /// but inside the cache budget.
    fn install_bank(&mut self, name: String, bank: Weight) -> Result<()> {
        let keys: Vec<_> = self
            .cache
            .keys()
            .filter(|(n, _, _)| n == &name)
            .cloned()
            .collect();
        for key in keys {
            if let Some((w, freed)) = self.uncache(&key)? {
                self.cache_bytes -= freed;
                if self.protected.remove(&key) {
                    self.protected_bytes -= w.bytes()?;
                }
            }
            self.recency.remove(&key);
        }
        let bytes = bank.bytes()?;
        self.bank_bytes += bytes;
        self.cache_bytes += bytes;
        self.plan
            .resident_bank_bytes
            .store(self.bank_bytes, Ordering::Relaxed);
        self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
        self.dense_cache.remove(&name);
        self.paired_banks.retain(|(k, _), _| k != &name);
        self.banks.insert(name, Arc::new(bank));
        Ok(())
    }

    fn prepare_banks_gguf_fallback(
        &mut self,
        names: Vec<String>,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        #[cfg(not(target_os = "macos"))]
        {
            self.prepare_banks_cuda_fallback(names, admit)
        }
        #[cfg(target_os = "macos")]
        {
            self.prepare_banks_serial_fallback(names, admit)
        }
    }

    /// Parallel GGUF fast path for `prepare_banks` on macOS Metal and CUDA:
    /// streams all eligible fixed projections (`Q8_0` -> `Tiled64` or
    /// `Q8_0Bias`, `Q6_K` -> `q6k@t64` or row-major, `Q5_1`, `Q4_K`/`Q5_K`/
    /// K-quants, `NVFP4`/`MXFP4`, quantized BF16 dequant targets, plus dense
    /// `F32`/`BF16`/`F16`) in ascending `(shard, offset)` file order through
    /// ONE 8-thread `gguf_read::Reader` and ONE reusable 64 MiB staging ring
    /// straight into batched GPU band repacks, avoiding random seeks, CPU Q8_0
    /// unpack, and hundreds of serial single-tensor `eval` sync stalls.
    fn prepare_banks_gguf_parallel(
        &mut self,
        names: Vec<String>,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        use crate::array::alloc::OutLayout;
        use crate::utils::gguf_gpu::{
            CudaDeviceBudget, GpuRepackKind, RepackDst, band_offset_rule, gpu_kind_for,
            gpu_repack_band, gpu_repack_supports_kind,
        };
        use crate::utils::gguf_read::{
            ALIGN, PageCacheMode, READ_THREADS, Reader, open_file, set_nocache,
        };

        const FIXED_SLOT_BYTES: usize = 64 << 20;
        #[cfg(target_os = "macos")]
        const FIXED_CHUNK_BYTES: usize = 4 << 20;
        #[cfg(not(target_os = "macos"))]
        const FIXED_CHUNK_BYTES: usize = 8 << 20;
        const FIXED_RING_SLOTS: usize = 4;
        const FIXED_RING_SLOTS_FALLBACK: usize = 2;
        const FIXED_MAX_GAP_BYTES: u64 = 256 << 10;
        let max_band_bytes = (FIXED_SLOT_BYTES as u64).saturating_sub(ALIGN);

        let Some(source) = self.gguf_source.clone() else {
            return self.prepare_banks_gguf_fallback(names, admit);
        };
        let Some(first_shard_path) = source.shards.first().map(|s| s.path.clone()) else {
            return self.prepare_banks_gguf_fallback(names, admit);
        };
        let shard_map: HashMap<&Path, (u64, u64)> = source
            .shards
            .iter()
            .map(|s| (s.path.as_path(), (s.base, s.len)))
            .collect();

        let mut fast_items: Vec<FixedGgufItem> = Vec::with_capacity(names.len());
        let mut fallback_names: Vec<String> = Vec::new();

        for name in names {
            let d = self.descriptor(&name)?.clone();
            let Some(&(shard_base, shard_len)) = shard_map.get(d.path.as_path()) else {
                fallback_names.push(name);
                continue;
            };
            let Some(logical_offset) = shard_base.checked_add(d.offset) else {
                fallback_names.push(name);
                continue;
            };
            if d.offset
                .checked_add(d.bytes)
                .is_none_or(|end| end > shard_len)
            {
                fallback_names.push(name);
                continue;
            }
            let rows = d.rows()?;
            let width = d.width()?;
            let row_bytes = d.row_bytes()?;
            let bank_bytes = d.bank_bytes(&name)?;
            let cache_bf16 = self.is_fixed_projection_or_inline_mtp(&name, &d)
                && d.dense_projection_cache_bytes(&name)? != 0;
            let dequant_bf16 = (is_hc_inject_weight(&name)
                || is_ssm_beta_alpha_bf16_candidate(&name, &d))
                && d.is_gguf_quantized();
            let promote_f32 = promotes_conv_to_f32(&name, &d.encoding);
            let q6k_t64 = !dequant_bf16 && is_q6k_t64_repack_candidate(&name, &d);
            let tiled64_q8 = !dequant_bf16
                && self.is_fixed_projection_or_inline_mtp(&name, &d)
                && is_tiled64_repack_candidate(&name, &d);

            let (route, row_align) = match d.encoding {
                Encoding::Gguf(ty) if !cache_bf16 && !promote_f32 => {
                    let (gpu_kind, layout, align) = if q6k_t64 {
                        (Some(GpuRepackKind::Q6K), OutLayout::Tiled64, 64usize)
                    } else if tiled64_q8 {
                        (Some(GpuRepackKind::Q8_0), OutLayout::RowMajor, 1usize)
                    } else {
                        let kind = match ty {
                            GgufTensorType::Q8_0 => Some(GpuRepackKind::Q8_0Bias),
                            GgufTensorType::Q5_1 => Some(GpuRepackKind::Q5_1),
                            GgufTensorType::MXFP4 => Some(GpuRepackKind::Mxfp4),
                            GgufTensorType::NVFP4 => Some(GpuRepackKind::Nvfp4),
                            _ if ty.k_quant_format().is_some() => gpu_kind_for(ty),
                            _ => None,
                        };
                        (kind, OutLayout::RowMajor, 1usize)
                    };
                    if let Some(kind) = gpu_kind
                        && gpu_repack_supports_kind(kind)
                        && width > 0
                        && width.is_multiple_of(ty.block_size())
                        && rows > 0
                        && rows.is_multiple_of(align)
                        && u32::try_from(width).is_ok()
                        && u32::try_from(rows).is_ok()
                        && row_bytes > 0
                        && row_bytes.saturating_mul(align as u64) <= max_band_bytes
                    {
                        let rule = band_offset_rule(kind) as u64;
                        let info_size = GgufTensorInfo {
                            name: String::new(),
                            n_dims: 2,
                            dims: vec![width as u64, rows as u64],
                            tensor_type: ty,
                            offset: 0,
                        }
                        .data_size()
                        .ok();
                        if d.offset.is_multiple_of(rule)
                            && row_bytes.is_multiple_of(rule)
                            && info_size == Some(d.bytes)
                        {
                            (
                                Some(FixedGgufRoute::GpuRepack {
                                    ty,
                                    kind,
                                    layout,
                                    tiled64_q8,
                                    dequant_bf16,
                                }),
                                align,
                            )
                        } else {
                            (None, 1)
                        }
                    } else if !dequant_bf16 && cfg!(target_endian = "little") {
                        let dense_dtype = match ty {
                            GgufTensorType::F32 => Some(DType::Float32),
                            GgufTensorType::F16 => Some(DType::Float16),
                            GgufTensorType::BF16 => Some(DType::BFloat16),
                            _ => None,
                        };
                        let r = dense_dtype.and_then(|dtype| {
                            let elem = dtype.byte_size() as u64;
                            if d.bytes > 0
                                && row_bytes == (width as u64).saturating_mul(elem)
                                && row_bytes <= max_band_bytes
                                && d.offset.is_multiple_of(elem)
                                && d.bytes == row_bytes.saturating_mul(rows as u64)
                            {
                                Some(FixedGgufRoute::DenseCopy {
                                    dtype,
                                    cache_bf16: false,
                                    promote_f32: false,
                                })
                            } else {
                                None
                            }
                        });
                        (r, 1)
                    } else {
                        (None, 1)
                    }
                }
                Encoding::Gguf(GgufTensorType::F32)
                    if cache_bf16 && cfg!(target_endian = "little") =>
                {
                    let elem = DType::Float32.byte_size() as u64;
                    let r = if d.bytes > 0
                        && row_bytes == (width as u64).saturating_mul(elem)
                        && row_bytes <= max_band_bytes
                        && d.offset.is_multiple_of(elem)
                        && d.bytes == row_bytes.saturating_mul(rows as u64)
                    {
                        Some(FixedGgufRoute::DenseCopy {
                            dtype: DType::Float32,
                            cache_bf16: true,
                            promote_f32: false,
                        })
                    } else {
                        None
                    };
                    (r, 1)
                }
                Encoding::Gguf(ty @ (GgufTensorType::F16 | GgufTensorType::BF16))
                    if promote_f32 && cfg!(target_endian = "little") =>
                {
                    let dtype = if ty == GgufTensorType::F16 {
                        DType::Float16
                    } else {
                        DType::BFloat16
                    };
                    let elem = dtype.byte_size() as u64;
                    let r = if d.bytes > 0
                        && row_bytes == (width as u64).saturating_mul(elem)
                        && row_bytes <= max_band_bytes
                        && d.offset.is_multiple_of(elem)
                        && d.bytes == row_bytes.saturating_mul(rows as u64)
                    {
                        Some(FixedGgufRoute::DenseCopy {
                            dtype,
                            cache_bf16: false,
                            promote_f32: true,
                        })
                    } else {
                        None
                    };
                    (r, 1)
                }
                _ => (None, 1),
            };

            if let Some(route) = route {
                fast_items.push(FixedGgufItem {
                    name,
                    logical_offset,
                    rows,
                    width,
                    row_bytes,
                    row_align,
                    total_bytes: d.bytes,
                    bank_bytes,
                    route,
                });
            } else {
                fallback_names.push(name);
            }
        }

        if !fast_items.is_empty() {
            fast_items.sort_by(|a, b| {
                (a.logical_offset, a.name.as_str()).cmp(&(b.logical_offset, b.name.as_str()))
            });
            let windows = plan_fixed_windows(
                &fast_items,
                source.len,
                FIXED_SLOT_BYTES,
                FIXED_MAX_GAP_BYTES,
            )?;
            let slot_len = windows.iter().map(|w| w.len).max().unwrap_or(0);
            if !windows.is_empty() && slot_len > 0 {
                let mut bands_total = vec![0usize; fast_items.len()];
                for window in &windows {
                    for band in &window.bands {
                        bands_total[band.tensor] += 1;
                    }
                }
                let mut bands_left = bands_total.clone();
                let files: Vec<File> = source
                    .shards
                    .iter()
                    .map(|shard| {
                        open_file(&shard.path).map_err(|error| {
                            err(format!(
                                "Failed to open GGUF '{}': {error}",
                                shard.path.display()
                            ))
                        })
                    })
                    .collect::<Result<_>>()?;
                let total_window_bytes: u64 = windows.iter().map(|w| w.len as u64).sum();
                if PageCacheMode::from_env()?
                    .nocache(total_window_bytes, crate::utils::host::physical_memory())
                {
                    for file in &files {
                        let _ = set_nocache(file);
                    }
                }
                let file_refs: Vec<&File> = files.iter().collect();
                let mut ring_slots = FIXED_RING_SLOTS.min(windows.len());
                if ring_slots > FIXED_RING_SLOTS_FALLBACK {
                    let ring_bytes =
                        (ring_slots as u64).saturating_mul((slot_len as u64).saturating_add(ALIGN));
                    if admit(ring_bytes.saturating_add(super::super::memory::WORKING_BYTES))
                        .is_err()
                    {
                        ring_slots = FIXED_RING_SLOTS_FALLBACK.min(windows.len());
                    }
                }
                // Keep staging owners alive outside `std::thread::scope` so
                // reader threads always join before staging memory drops.
                let mut _staging_owners = Vec::with_capacity(ring_slots);
                let mut staging = Vec::with_capacity(ring_slots);
                for _ in 0..ring_slots {
                    let (owner, array, ptr) = fixed_staging_buffer(slot_len)?;
                    _staging_owners.push(owner);
                    staging.push((array, ptr));
                }
                let read_at = DirectGgufReader::new(&source, &file_refs)?;
                let cuda_budget = CudaDeviceBudget::for_current_device();
                let mut states: Vec<Option<FixedGgufState>> =
                    (0..fast_items.len()).map(|_| None).collect();
                let mut staged_banks: Vec<(String, Weight, u64)> =
                    Vec::with_capacity(fast_items.len());
                let physical_bytes = self.plan.physical_bytes;

                struct InFlightFixedSlot {
                    pending_gpu: Vec<MxArray>,
                    pending_install: Vec<usize>,
                }

                let admitted = std::thread::scope(|scope| -> Result<bool> {
                    let reader = Reader::start(
                        scope,
                        &read_at,
                        &first_shard_path,
                        READ_THREADS,
                        FIXED_CHUNK_BYTES,
                    );
                    let n = windows.len();
                    let use_async_ring =
                        crate::accelerator::supports_async_overlap() && ring_slots >= 2;
                    let gpu_depth = usize::from(use_async_ring);
                    let mut in_flight: Vec<Option<InFlightFixedSlot>> =
                        (0..ring_slots).map(|_| None).collect();
                    for w in 0..ring_slots.min(n) {
                        let (_, ptr) = &staging[w % ring_slots];
                        reader.submit(w as u64, *ptr, windows[w].len, windows[w].file_off);
                    }

                    let run_result: Result<bool> = (|| {
                        for w in 0..n {
                            reader.wait(w as u64).map_err(err)?;
                            let slot = w % ring_slots;
                            let (staging_arr, _) = &staging[slot];
                            let mut pending_gpu: Vec<MxArray> = Vec::new();
                            let mut pending_install: Vec<usize> = Vec::new();
                            for band in &windows[w].bands {
                                let idx = band.tensor;
                                let item = &fast_items[idx];
                                if states[idx].is_none() {
                                    if admit(
                                        item.bank_bytes.saturating_mul(2)
                                            + super::super::memory::WORKING_BYTES,
                                    )
                                    .is_err()
                                    {
                                        return Ok(false);
                                    }
                                    match item.route {
                                        FixedGgufRoute::GpuRepack {
                                            ty, kind, layout, ..
                                        } => {
                                            let info = GgufTensorInfo {
                                                name: item.name.clone(),
                                                n_dims: 2,
                                                dims: vec![item.width as u64, item.rows as u64],
                                                tensor_type: ty,
                                                offset: 0,
                                            };
                                            let (dst, _) =
                                                RepackDst::alloc_gpu_for_kind_with_budget(
                                                    &info,
                                                    kind,
                                                    layout,
                                                    &cuda_budget,
                                                )?;
                                            states[idx] = Some(FixedGgufState::GpuRepack { dst });
                                        }
                                        FixedGgufRoute::DenseCopy { .. } => {
                                            if bands_total[idx] > 1 {
                                                states[idx] = Some(FixedGgufState::DenseMulti {
                                                    chunks: Vec::with_capacity(bands_total[idx]),
                                                });
                                            }
                                        }
                                    }
                                }
                                bands_left[idx] -= 1;
                                let is_last_band = bands_left[idx] == 0;
                                match item.route {
                                    FixedGgufRoute::GpuRepack {
                                        ty,
                                        kind,
                                        layout,
                                        tiled64_q8,
                                        dequant_bf16,
                                    } => {
                                        let Some(FixedGgufState::GpuRepack { dst }) =
                                            states[idx].take()
                                        else {
                                            return Err(err(format!(
                                                "Qwen4 fixed bank '{}' lost its GPU repack destination",
                                                item.name
                                            )));
                                        };
                                        let next_dst = gpu_repack_band(
                                            staging_arr,
                                            band.src_off as u64,
                                            kind,
                                            layout,
                                            item.width as u32,
                                            band.row0 as u32,
                                            band.rows as u32,
                                            dst,
                                        )?;
                                        if !is_last_band {
                                            pending_gpu.push(next_dst.weight.clone());
                                            if let Some(s) = &next_dst.scales {
                                                pending_gpu.push(s.clone());
                                            }
                                            if let Some(b) = &next_dst.biases {
                                                pending_gpu.push(b.clone());
                                            }
                                            states[idx] =
                                                Some(FixedGgufState::GpuRepack { dst: next_dst });
                                        } else if tiled64_q8 {
                                            let mut next_dst = next_dst;
                                            let scales =
                                                next_dst.scales.take().ok_or_else(|| {
                                                    err(format!(
                                                        "Qwen4 fixed bank '{}' missing scales for Tiled64 repack",
                                                        item.name
                                                    ))
                                                })?;
                                            let bank = if let Some((plane0, meta)) =
                                                crate::kernels::qwen4::metal::repack_q8_to_tiled64(
                                                    &next_dst.weight,
                                                    &scales,
                                                )? {
                                                let bank = Weight::from_tiled64(plane0, meta)?;
                                                if let Some(t64) = bank.tiled64_q8()? {
                                                    pending_gpu.push(t64.plane0.clone());
                                                    pending_gpu.push(t64.meta.clone());
                                                    pending_gpu.push(bank.values.clone());
                                                }
                                                bank
                                            } else {
                                                let biases = scales.mul_scalar(-128.0)?;
                                                pending_gpu.push(next_dst.weight.clone());
                                                pending_gpu.push(scales.clone());
                                                pending_gpu.push(biases.clone());
                                                Weight {
                                                    values: next_dst.weight,
                                                    dense_bf16: None,
                                                    scales: Some(scales),
                                                    biases: Some(biases),
                                                    group: 32,
                                                    bits: 8,
                                                    mode: "affine".into(),
                                                    q8_symmetric_128: true,
                                                    qlinear: None,
                                                }
                                                .with_cached_qlinear()
                                            };
                                            states[idx] = Some(FixedGgufState::Ready { bank });
                                        } else if dequant_bf16 {
                                            let tmp = build_repacked_weight(ty, layout, next_dst);
                                            let values = tmp.dense_pending()?;
                                            pending_gpu.push(values.clone());
                                            let bank = Weight {
                                                values,
                                                dense_bf16: None,
                                                scales: None,
                                                biases: None,
                                                group: 0,
                                                bits: 0,
                                                mode: String::new(),
                                                q8_symmetric_128: false,
                                                qlinear: None,
                                            };
                                            states[idx] = Some(FixedGgufState::Ready { bank });
                                        } else {
                                            pending_gpu.push(next_dst.weight.clone());
                                            if let Some(s) = &next_dst.scales {
                                                pending_gpu.push(s.clone());
                                            }
                                            if let Some(b) = &next_dst.biases {
                                                pending_gpu.push(b.clone());
                                            }
                                            let bank = build_repacked_weight(ty, layout, next_dst)
                                                .with_cached_qlinear();
                                            states[idx] = Some(FixedGgufState::Ready { bank });
                                        }
                                    }
                                    FixedGgufRoute::DenseCopy {
                                        dtype,
                                        cache_bf16,
                                        promote_f32,
                                    } => {
                                        let slice = staging_arr.slice_axis(
                                            0,
                                            band.src_off as i64,
                                            (band.src_off + band.bytes) as i64,
                                        )?;
                                        let view = slice
                                            .view(dtype)?
                                            .reshape(&[band.rows as i64, item.width as i64])?;
                                        if bands_total[idx] == 1 {
                                            let values = if promote_f32 && dtype != DType::Float32 {
                                                view.astype(DType::Float32)?
                                            } else {
                                                view.deep_copy()?
                                            };
                                            let dense_bf16 = if cache_bf16 {
                                                Some(values.astype(DType::BFloat16)?)
                                            } else {
                                                None
                                            };
                                            pending_gpu.push(values.clone());
                                            if let Some(bf16) = &dense_bf16 {
                                                pending_gpu.push(bf16.clone());
                                            }
                                            states[idx] = Some(FixedGgufState::Ready {
                                                bank: Weight {
                                                    values,
                                                    dense_bf16,
                                                    scales: None,
                                                    biases: None,
                                                    group: 0,
                                                    bits: 0,
                                                    mode: String::new(),
                                                    q8_symmetric_128: false,
                                                    qlinear: None,
                                                },
                                            });
                                        } else {
                                            let values = view.deep_copy()?;
                                            pending_gpu.push(values.clone());
                                            let Some(FixedGgufState::DenseMulti { chunks }) =
                                                states[idx].as_mut()
                                            else {
                                                return Err(err(format!(
                                                    "Qwen4 fixed bank '{}' lost its dense chunk accumulator",
                                                    item.name
                                                )));
                                            };
                                            chunks.push(values);
                                        }
                                    }
                                }
                                if is_last_band {
                                    pending_install.push(idx);
                                }
                            }
                            if use_async_ring && !pending_gpu.is_empty() {
                                let refs: Vec<&MxArray> = pending_gpu.iter().collect();
                                MxArray::async_eval_arrays_with_context(
                                    &refs,
                                    "Qwen4 prepare resident bank",
                                )?;
                            }
                            in_flight[slot] = Some(InFlightFixedSlot {
                                pending_gpu,
                                pending_install,
                            });
                            if w >= gpu_depth {
                                let drain_w = w - gpu_depth;
                                let drain_slot = drain_w % ring_slots;
                                if let Some(mut finished) = in_flight[drain_slot].take() {
                                    Self::wait_fixed_gguf_slot(&mut finished.pending_gpu)?;
                                    // `staging[drain_slot]`'s GPU work is complete, so it is
                                    // safe to reuse for `next = drain_w + ring_slots` while
                                    // installing completed banks and processing `w + 1`.
                                    let next = drain_w + ring_slots;
                                    if next < n {
                                        let (_, ptr) = &staging[drain_slot];
                                        reader.submit(
                                            next as u64,
                                            *ptr,
                                            windows[next].len,
                                            windows[next].file_off,
                                        );
                                    }
                                    Self::stage_fixed_gguf_slot(
                                        &fast_items,
                                        &mut states,
                                        &mut finished.pending_install,
                                        &mut staged_banks,
                                        physical_bytes,
                                    )?;
                                }
                            }
                        }
                        for drain_w in n.saturating_sub(gpu_depth)..n {
                            let drain_slot = drain_w % ring_slots;
                            if let Some(mut finished) = in_flight[drain_slot].take() {
                                Self::wait_fixed_gguf_slot(&mut finished.pending_gpu)?;
                                Self::stage_fixed_gguf_slot(
                                    &fast_items,
                                    &mut states,
                                    &mut finished.pending_install,
                                    &mut staged_banks,
                                    physical_bytes,
                                )?;
                            }
                        }
                        // MLX Metal's `array::wait()` (`eval_arrays_with_context`)
                        // skips `CommandEncoder::error_.check()` when a failed
                        // command buffer already manually signaled its event
                        // before `wait()` runs. `CommandEncoder::error_` keeps
                        // the earliest GPU failure latched until checked, so
                        // one fail-closed sync after draining all windows
                        // catches any mid-stream or final-window GPU failure
                        // before any bank is committed into `self.banks`.
                        crate::array::memory::synchronize_checked(
                            "qwen4::prepare_banks_gguf_parallel::sync",
                        )?;
                        Ok(true)
                    })();

                    if !matches!(run_result, Ok(true)) {
                        reader.stop();
                        reader.wait_all_issued();
                        crate::array::memory::synchronize();
                    }
                    drop(in_flight);
                    run_result
                })?;

                drop(staging);
                drop(_staging_owners);
                if !admitted {
                    return Ok(false);
                }
                for (name, bank, total_bytes) in staged_banks {
                    self.count_bytes_read(total_bytes);
                    self.install_bank(name, bank)?;
                }
            }
        }

        if !fallback_names.is_empty() {
            return self.prepare_banks_gguf_fallback(fallback_names, admit);
        }
        Ok(true)
    }

    fn wait_fixed_gguf_slot(pending_gpu: &mut Vec<MxArray>) -> Result<()> {
        if !pending_gpu.is_empty() {
            let refs: Vec<&MxArray> = pending_gpu.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "Qwen4 prepare resident bank")?;
            pending_gpu.clear();
        }
        Ok(())
    }

    fn stage_fixed_gguf_slot(
        fast_items: &[FixedGgufItem],
        states: &mut [Option<FixedGgufState>],
        pending_install: &mut Vec<usize>,
        staged_banks: &mut Vec<(String, Weight, u64)>,
        physical_bytes: Option<u64>,
    ) -> Result<()> {
        for idx in pending_install.drain(..) {
            let item = &fast_items[idx];
            let state = states[idx].take().ok_or_else(|| {
                err(format!(
                    "Qwen4 fixed bank '{}' missing completed state",
                    item.name
                ))
            })?;
            let bank = match (item.route, state) {
                (_, FixedGgufState::Ready { bank }) => bank,
                (
                    FixedGgufRoute::DenseCopy {
                        cache_bf16,
                        promote_f32,
                        ..
                    },
                    FixedGgufState::DenseMulti { mut chunks },
                ) => {
                    let mut values = if chunks.len() == 1 {
                        chunks.pop().ok_or_else(|| {
                            err(format!(
                                "Qwen4 fixed bank '{}' missing single dense chunk",
                                item.name
                            ))
                        })?
                    } else {
                        MxArray::concatenate_many(chunks.iter().collect(), Some(0))?
                    };
                    if promote_f32 && values.dtype()? != DType::Float32 {
                        values = values.astype(DType::Float32)?;
                    }
                    let dense_bf16 = if cache_bf16 {
                        Some(values.astype(DType::BFloat16)?)
                    } else {
                        None
                    };
                    let eval_refs: Vec<&MxArray> = [Some(&values), dense_bf16.as_ref()]
                        .into_iter()
                        .flatten()
                        .collect();
                    MxArray::eval_arrays_with_context(
                        &eval_refs,
                        "Qwen4 prepare resident dense bank",
                    )?;
                    Weight {
                        values,
                        dense_bf16,
                        scales: None,
                        biases: None,
                        group: 0,
                        bits: 0,
                        mode: String::new(),
                        q8_symmetric_128: false,
                        qlinear: None,
                    }
                }
                _ => {
                    return Err(err(format!(
                        "Qwen4 fixed bank '{}' route/state mismatch",
                        item.name
                    )));
                }
            };
            staged_banks.push((item.name.clone(), bank, item.total_bytes));
        }
        super::super::memory::maintain_freelist(physical_bytes);
        Ok(())
    }

    /// Batched fallback for any fixed tensors on CUDA that cannot use the GPU
    /// repack / zero-copy staging route (e.g. unsupported quant types or
    /// unaligned offsets): skips `concatenate_rows` for single-chunk tensors
    /// and batches GPU promotion + `eval_arrays_with_context` across groups.
    #[cfg(not(target_os = "macos"))]
    fn prepare_banks_cuda_fallback(
        &mut self,
        names: Vec<String>,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        const FALLBACK_BATCH_COUNT: usize = 64;
        const FALLBACK_BATCH_BYTES: u64 = 64 << 20;

        let mut pending: Vec<(String, Weight, Vec<Arc<Weight>>)> = Vec::new();
        let mut pending_bytes = 0u64;
        let mut installed_mxfp8: Vec<String> = Vec::new();

        let is_mxfp8_preswizzle_target = |name: &str, bank: &Weight| -> bool {
            bank.mode == crate::models::quantized_linear::MXFP8_MODE
                && name != "output.weight"
                && !name.ends_with("lm_head.weight")
                && !name.ends_with("token_embd.weight")
                && !name.ends_with("embed_tokens.weight")
        };

        let flush = |store: &mut Self,
                     pending: &mut Vec<(String, Weight, Vec<Arc<Weight>>)>,
                     pending_bytes: &mut u64,
                     installed_mxfp8: &mut Vec<String>|
         -> Result<()> {
            if pending.is_empty() {
                return Ok(());
            }
            {
                let mut arrays: Vec<&MxArray> = Vec::with_capacity(pending.len() * 3);
                for (_, bank, _) in pending.iter() {
                    arrays.push(&bank.values);
                    if let Some(bf16) = &bank.dense_bf16 {
                        arrays.push(bf16);
                    }
                    if let Some(s) = &bank.scales {
                        arrays.push(s);
                    }
                    if let Some(b) = &bank.biases {
                        arrays.push(b);
                    }
                }
                MxArray::eval_arrays_with_context(&arrays, "Qwen4 prepare resident bank")?;
            }
            for (name, mut bank, chunks) in pending.drain(..) {
                let mut promoted = false;
                if let Some(dev_v) = bank.values.ensure_cuda_device()? {
                    bank.values = dev_v;
                    promoted = true;
                }
                if let Some(bf16) = &bank.dense_bf16
                    && let Some(dev_b) = bf16.ensure_cuda_device()?
                {
                    bank.dense_bf16 = Some(dev_b);
                    promoted = true;
                }
                if let Some(s) = &bank.scales
                    && let Some(dev_s) = s.ensure_cuda_device()?
                {
                    bank.scales = Some(dev_s);
                    promoted = true;
                }
                if let Some(b) = &bank.biases
                    && let Some(dev_b) = b.ensure_cuda_device()?
                {
                    bank.biases = Some(dev_b);
                    promoted = true;
                }
                if promoted || (bank.scales.is_some() && bank.qlinear.is_none()) {
                    bank = bank.with_cached_qlinear();
                }
                if is_mxfp8_preswizzle_target(&name, &bank) {
                    installed_mxfp8.push(name.clone());
                }
                store.install_bank(name, bank)?;
                drop(chunks);
            }
            *pending_bytes = 0;
            super::super::memory::maintain_freelist(store.plan.physical_bytes);
            Ok(())
        };

        for name in names {
            let d = self.descriptor(&name)?.clone();
            let bank_bytes = d.bank_bytes(&name)?;
            if admit(bank_bytes.saturating_mul(2) + super::super::memory::WORKING_BYTES).is_err() {
                return Ok(false);
            }
            let staging_rows = (MAX_READ_BYTES as usize / (d.width()? * 4)).clamp(1, 4096);
            let chunk = if d.shape.len() == 3 && name.contains("_exps.") {
                d.shape[1].min(staging_rows)
            } else {
                staging_rows
            };
            let mut chunks = Vec::new();
            let rows = d.rows()?;
            let requests: Vec<_> = (0..rows)
                .step_by(chunk)
                .map(|start| (name.clone(), start, (rows - start).min(chunk)))
                .collect();
            for batch in requests.chunks(8) {
                chunks.extend(self.read_expert_batch(batch)?);
            }
            let mut bank = if chunks.len() == 1 {
                let single = chunks
                    .first()
                    .ok_or_else(|| err("Resident weight chunk list unexpectedly empty"))?;
                single.as_ref().clone()
            } else {
                Weight::concatenate_rows(&chunks)?
            };
            // Promote any settled CUDA host-backed arrays asynchronously via
            // GPU `deep_copy()` so the whole batch lands in device memory in
            // ONE `eval_arrays_with_context` instead of serial H2D syncs.
            let mut promoted_lazy = false;
            if bank.values.is_settled_cuda_host() {
                bank.values = bank.values.deep_copy()?;
                promoted_lazy = true;
            }
            if let Some(s) = bank.scales.as_mut()
                && s.is_settled_cuda_host()
            {
                *s = s.deep_copy()?;
                promoted_lazy = true;
            }
            if let Some(b) = bank.biases.as_mut()
                && b.is_settled_cuda_host()
            {
                *b = b.deep_copy()?;
                promoted_lazy = true;
            }
            if promoted_lazy {
                bank.qlinear = None;
            }
            if self.is_fixed_projection_or_inline_mtp(&name, &d)
                && d.dense_projection_cache_bytes(&name)? != 0
            {
                bank.dense_bf16 = Some(bank.values.astype(DType::BFloat16)?);
            } else if (is_hc_inject_weight(&name) || is_ssm_beta_alpha_bf16_candidate(&name, &d))
                && bank.scales.is_some()
            {
                bank = Weight {
                    values: bank.dense_pending()?,
                    dense_bf16: None,
                    scales: None,
                    biases: None,
                    group: 0,
                    bits: 0,
                    mode: String::new(),
                    q8_symmetric_128: false,
                    qlinear: None,
                };
            } else if promotes_conv_to_f32(&name, &d.encoding)
                && bank.scales.is_none()
                && bank.values.dtype()? != DType::Float32
            {
                bank.values = bank.values.astype(DType::Float32)?;
            }
            pending.push((name, bank, chunks));
            pending_bytes = pending_bytes.saturating_add(bank_bytes);
            if pending.len() >= FALLBACK_BATCH_COUNT || pending_bytes >= FALLBACK_BATCH_BYTES {
                flush(self, &mut pending, &mut pending_bytes, &mut installed_mxfp8)?;
            }
        }
        flush(self, &mut pending, &mut pending_bytes, &mut installed_mxfp8)?;
        // Batch pre-swizzle all resident MXFP8 linear projection scales in ONE
        // GPU eval so the first large-M prefill does not pay ~170 serial
        // `sw.eval()` barriers.
        if !installed_mxfp8.is_empty() {
            let mut to_swizzle: Vec<(
                Arc<crate::models::quantized_linear::QuantizedLinear>,
                MxArray,
            )> = Vec::with_capacity(installed_mxfp8.len());
            for name in &installed_mxfp8 {
                if let Some(bank) = self.banks.get(name)
                    && let Some(ql) = &bank.qlinear
                    && let Some(sw) = ql.prepare_mxfp8_swizzled_scale_lazy()
                {
                    to_swizzle.push((Arc::clone(ql), sw));
                }
            }
            if !to_swizzle.is_empty() {
                let refs: Vec<&MxArray> = to_swizzle.iter().map(|(_, sw)| sw).collect();
                if let Err(err) =
                    MxArray::eval_arrays_with_context(&refs, "Qwen4 pre-swizzle MXFP8 scales")
                {
                    tracing::warn!(
                        "Qwen4 optional MXFP8 scale pre-swizzle failed ({err}); keeping original scales"
                    );
                } else {
                    for (ql, sw) in to_swizzle {
                        ql.set_mxfp8_swizzled_scale(sw);
                    }
                }
            }
        }
        Ok(true)
    }
}

#[derive(Clone, Copy)]
enum FixedGgufRoute {
    GpuRepack {
        ty: GgufTensorType,
        kind: crate::utils::gguf_gpu::GpuRepackKind,
        layout: crate::array::alloc::OutLayout,
        tiled64_q8: bool,
        dequant_bf16: bool,
    },
    DenseCopy {
        dtype: DType,
        cache_bf16: bool,
        promote_f32: bool,
    },
}

struct FixedGgufItem {
    name: String,
    logical_offset: u64,
    rows: usize,
    width: usize,
    row_bytes: u64,
    row_align: usize,
    total_bytes: u64,
    bank_bytes: u64,
    route: FixedGgufRoute,
}

enum FixedGgufState {
    GpuRepack {
        dst: crate::utils::gguf_gpu::RepackDst,
    },
    Ready {
        bank: Weight,
    },
    DenseMulti {
        chunks: Vec<MxArray>,
    },
}

fn build_repacked_weight(
    ty: GgufTensorType,
    layout: crate::array::alloc::OutLayout,
    dst: crate::utils::gguf_gpu::RepackDst,
) -> Weight {
    let (group, bits, mode) =
        if layout == crate::array::alloc::OutLayout::Tiled64 && ty == GgufTensorType::Q6K {
            (16, 6, "q6k@t64")
        } else if let Some(format) = ty.k_quant_format() {
            (
                format.group_size() as i32,
                format.bits() as i32,
                format.mlx_mode(),
            )
        } else if ty == GgufTensorType::NVFP4 {
            (16, 4, "nvfp4")
        } else if ty == GgufTensorType::MXFP4 {
            (32, 4, "mxfp4")
        } else {
            (32, if ty == GgufTensorType::Q5_1 { 5 } else { 8 }, "affine")
        };
    Weight {
        values: dst.weight,
        dense_bf16: None,
        scales: dst.scales,
        biases: dst.biases,
        group,
        bits,
        mode: mode.into(),
        q8_symmetric_128: ty == GgufTensorType::Q8_0,
        qlinear: None,
    }
}

/// Gap-aware sequential read planner for fixed projection tensors: merges
/// adjacent tensors into `ALIGN`-aligned windows up to `slot_bytes` while
/// closing the window across any gap larger than `max_gap` (so skipped expert
/// or embedding blocks sitting between layers are never read into staging).
fn plan_fixed_windows(
    items: &[FixedGgufItem],
    source_len: u64,
    slot_bytes: usize,
    max_gap: u64,
) -> Result<Vec<crate::utils::gguf_read::Window>> {
    use crate::utils::gguf_read::{ALIGN, Band, Window};

    let floor_align = |v: u64| v - v % ALIGN;
    let ceil_align = |v: u64| v.checked_next_multiple_of(ALIGN);
    let slot = slot_bytes as u64;
    let mut windows = Vec::new();
    let mut open: Option<(u64, u64, Vec<Band>)> = None;

    let close_window = |file_off: u64, end: u64, bands: Vec<Band>| -> Result<Window> {
        let end = ceil_align(end)
            .ok_or_else(|| err("Qwen4 fixed-bank read window end overflows u64"))?
            .min(source_len);
        let len = usize::try_from(end - file_off)
            .map_err(|_| err("Qwen4 fixed-bank read window does not fit in memory"))?;
        Ok(Window {
            file_off,
            len,
            bands,
        })
    };

    for (idx, item) in items.iter().enumerate() {
        if item.total_bytes == 0 || item.rows == 0 || item.row_bytes == 0 {
            continue;
        }
        let align = item.row_align.max(1);
        let mut row0 = 0usize;
        while row0 < item.rows {
            let band_start = item.logical_offset + row0 as u64 * item.row_bytes;
            let gap_too_large = open
                .as_ref()
                .is_some_and(|(_, cur_end, _)| band_start.saturating_sub(*cur_end) > max_gap);
            if gap_too_large && let Some((fo, en, bs)) = open.take() {
                windows.push(close_window(fo, en, bs)?);
            }
            let (file_off, end, bands) =
                open.get_or_insert_with(|| (floor_align(band_start), band_start, Vec::new()));
            let limit = file_off.saturating_add(slot);
            let max_end = if source_len <= limit {
                source_len
            } else {
                floor_align(limit)
            };
            let fit = max_end.saturating_sub(band_start) / item.row_bytes;
            let left = item.rows - row0;
            let take = if fit >= left as u64 {
                left
            } else {
                ((fit as usize) / align) * align
            };
            if take == 0 {
                if bands.is_empty() {
                    return Err(err(format!(
                        "Qwen4 fixed tensor '{}' row ({} bytes, align {align}) exceeds {slot_bytes}-byte read slot",
                        item.name, item.row_bytes
                    )));
                }
                if let Some((fo, en, bs)) = open.take() {
                    windows.push(close_window(fo, en, bs)?);
                }
                continue;
            }
            let band_bytes = take as u64 * item.row_bytes;
            bands.push(Band {
                tensor: idx,
                row0,
                rows: take,
                src_off: (band_start - *file_off) as usize,
                bytes: band_bytes as usize,
            });
            *end = (*end).max(band_start + band_bytes);
            row0 += take;
        }
    }
    if let Some((fo, en, bs)) = open.take() {
        windows.push(close_window(fo, en, bs)?);
    }
    Ok(windows)
}

#[cfg(target_os = "macos")]
type FixedStagingOwner = crate::array::purgeable::PurgeableBank;
#[cfg(not(target_os = "macos"))]
type FixedStagingOwner = MxArray;

fn fixed_staging_buffer(
    len: usize,
) -> Result<(FixedStagingOwner, MxArray, crate::array::alloc::SendPtr<u8>)> {
    use crate::array::alloc::SendPtr;
    use crate::utils::gguf_read::ALIGN;
    let allocation = len
        .checked_add(ALIGN as usize)
        .ok_or_else(|| err("Qwen4 fixed-bank staging size overflows usize"))?;
    #[cfg(target_os = "macos")]
    let (owner, array, ptr) = {
        let bank = crate::array::purgeable::PurgeableBank::new(&[allocation as i64], DType::Uint8)?;
        let base = bank.data_ptr();
        let padding = (ALIGN as usize - (base.0 as usize % ALIGN as usize)) % ALIGN as usize;
        let array = bank
            .array()
            .slice_axis(0, padding as i64, (padding + len) as i64)?;
        array.eval();
        let ptr = SendPtr(base.0.wrapping_add(padding));
        (bank, array, ptr)
    };
    #[cfg(not(target_os = "macos"))]
    let (owner, array, ptr) = {
        let (backing, base, _) = MxArray::alloc_uninit(&[allocation as i64], DType::Uint8)?;
        let padding = (ALIGN as usize - (base.0 as usize % ALIGN as usize)) % ALIGN as usize;
        let array = backing.slice_axis(0, padding as i64, (padding + len) as i64)?;
        array.eval();
        let ptr = SendPtr(base.0.wrapping_add(padding));
        (backing, array, ptr)
    };
    if !(ptr.0 as usize).is_multiple_of(ALIGN as usize) {
        return Err(err("Qwen4 fixed-bank staging is not 16 KiB aligned"));
    }
    let settled = unsafe { mlx_sys::mlx_array_data_ptr(array.as_raw_ptr()) };
    if settled != ptr.0.cast() {
        return Err(err(
            "Qwen4 fixed-bank staging view did not share its backing buffer",
        ));
    }
    Ok((owner, array, ptr))
}

pub const MTP_EXPERT_BANKS: [&str; 2] = [
    "mtp.layers.0.mlp.experts.gate_up_proj",
    "mtp.layers.0.mlp.experts.down_proj",
];

/// A draft bank as the admission builds it: name, descriptor, rows, width,
/// Q8 side dtype (none for a dense gather bank or native GGUF quant), bytes.
pub(super) type MtpBankSpec = (String, Tensor, usize, usize, Option<DType>, u64);

impl Weight {
    pub fn quantize_q8(values: &MxArray, sides: DType) -> Result<Self> {
        // Quantize at f16, the GGUF import dtype the affine expert GEMV
        // reads. f32 `sides` hold those same values for a bank it refuses:
        // MLX gather_qmm promotes bf16 x with f16 sides to f32 and would cast
        // the whole bank on every call; an astype to its own dtype is a no-op.
        let source = values.astype(DType::Float16)?;
        let (mut codes, mut scales, mut biases) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                source.as_raw_ptr(),
                32,
                8,
                c"affine".as_ptr(),
                &mut codes,
                &mut scales,
                &mut biases,
            )
        };
        if !ok {
            return Err(err("Qwen4 MTP expert bank quantization failed"));
        }
        let values = MxArray::from_handle(codes, "Qwen4 MTP bank codes")?;
        let scales = MxArray::from_handle(scales, "Qwen4 MTP bank scales")?;
        let biases = MxArray::from_handle(biases, "Qwen4 MTP bank biases")?;
        Ok(Self {
            values,
            dense_bf16: None,
            scales: Some(scales.astype(sides)?),
            biases: Some(biases.astype(sides)?),
            group: 32,
            bits: 8,
            mode: "affine".into(),
            q8_symmetric_128: false,
            qlinear: None,
        })
    }
}

impl Store {
    pub(super) fn mtp_expert_bank_names(&self) -> Vec<String> {
        if let Some(block) = self.inline_mtp_block {
            vec![
                format!("blk.{block}.ffn_gate_exps.weight"),
                format!("blk.{block}.ffn_up_exps.weight"),
                format!("blk.{block}.ffn_down_exps.weight"),
            ]
        } else {
            MTP_EXPERT_BANKS.iter().map(|&n| n.to_owned()).collect()
        }
    }

    /// Sorted names of non-expert fixed weights belonging to the inline MTP
    /// block (`blk.{L}.*`, e.g. `blk.40` projections, HC weights, norms,
    /// router, and shared expert). Empty when MTP is disabled or non-inline.
    pub fn mtp_fixed_bank_names(&self) -> Vec<String> {
        if self.mtp_disabled {
            return Vec::new();
        }
        let Some(block) = self.inline_mtp_block else {
            return Vec::new();
        };
        let expert_names = self.mtp_expert_bank_names();
        let mut names: Vec<String> = self
            .tensors
            .iter()
            .filter(|(name, t)| {
                is_inline_mtp_tensor(name, Some(block))
                    && !expert_names.iter().any(|e| e == *name)
                    && self.is_fixed_projection_or_inline_mtp(name, t)
            })
            .map(|(name, _)| name.clone())
            .collect();
        names.sort();
        names
    }

    /// Estimated resident bytes of inline MTP non-expert fixed weights.
    /// Budgeted beside `hot_bytes()` in `load_inventory` so trunk `hot_bytes()`
    /// stays strictly trunk-only while `blk.{L}` fixed weights get hot banks.
    pub fn mtp_fixed_bank_estimate(&self) -> Result<u64> {
        self.mtp_fixed_bank_names()
            .iter()
            .try_fold(0u64, |acc, name| {
                let d = self.descriptor(name)?;
                acc.checked_add(d.bank_bytes(name)?)
                    .ok_or_else(|| err("Inline MTP fixed weight inventory overflow"))
            })
    }

    pub fn mtp_fixed_bank_bytes(&self) -> Result<u64> {
        if self.mtp_disabled {
            return Ok(0);
        }
        self.mtp_fixed_bank_names()
            .iter()
            .filter_map(|name| self.banks.get(name))
            .try_fold(0u64, |n, w| Ok(n + w.bytes()?))
    }

    /// Prepare hot resident banks for inline MTP non-expert fixed weights
    /// (unlocking BF16 HC inject, BF16 fused router, Tiled64 Q8 projections,
    /// and row-major Q8 shared experts for `blk.40`). Gracefully declines
    /// (returning `Ok(0)`) if cache headroom cannot hold them beside the
    /// planned slots, MTP expert banks, and staging reserve.
    pub fn prepare_mtp_fixed_banks_with(
        &mut self,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<u64> {
        if self.mtp_disabled {
            return Ok(0);
        }
        let names = self.mtp_fixed_bank_names();
        if names.is_empty() {
            return Ok(0);
        }
        let missing: Vec<String> = names
            .into_iter()
            .filter(|name| !self.banks.contains_key(name))
            .collect();
        if missing.is_empty() {
            return self.mtp_fixed_bank_bytes();
        }
        let est = missing.iter().try_fold(0u64, |acc, name| {
            let d = self.descriptor(name)?;
            acc.checked_add(d.bank_bytes(name)?)
                .ok_or_else(|| err("Inline MTP fixed weight inventory overflow"))
        })?;
        let staging = self.import_staging_bytes()?;
        let planned_slots = self.planned_slot_bytes()?;
        let mtp_experts = self.mtp_bank_estimate()?;
        let pinned_live = self.protected_bytes + self.bank_bytes + self.slot_bytes;
        let planned_total = (self.protected_bytes + self.bank_bytes + planned_slots)
            .saturating_add(est)
            .saturating_add(mtp_experts)
            .saturating_add(staging);
        if pinned_live.saturating_add(est).saturating_add(staging) > self.cache_limit
            || planned_total > self.cache_limit
        {
            return Ok(0);
        }
        if !self.prepare_banks(missing, admit)? {
            return Ok(0);
        }
        super::super::memory::maintain_freelist(self.plan.physical_bytes);
        self.mtp_fixed_bank_bytes()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prepare_fixture_mtp_fixed_banks(&mut self) -> Result<u64> {
        self.prepare_mtp_fixed_banks_with(&mut |_| Ok(()))
    }

    pub fn mtp_bank_bytes(&self) -> Result<u64> {
        if self.mtp_disabled {
            return Ok(0);
        }
        self.mtp_expert_bank_names()
            .iter()
            .filter_map(|name| self.banks.get(name))
            .try_fold(0u64, |n, w| Ok(n + w.bytes()?))
    }

    /// The MTP head's routed-expert banks in one layout. `wide` gives a bank
    /// the affine expert GEMV refuses f32 sides. Empty without the head or when
    /// MTP is disabled by an active DFlash2 draft.
    fn mtp_bank_specs(&self, wide: bool) -> Result<Vec<MtpBankSpec>> {
        if self.mtp_disabled {
            return Ok(Vec::new());
        }
        let names = self.mtp_expert_bank_names();
        if names.iter().any(|name| !self.tensors.contains_key(name)) {
            return Ok(Vec::new());
        }
        names
            .into_iter()
            .map(|name| {
                let d = self.descriptor(&name)?.clone();
                let (rows, width) = (d.rows()?, d.width()?);
                if d.is_gguf_quantized() {
                    let bytes = d.runtime_bytes()?;
                    return Ok((name, d, rows, width, None, bytes));
                }
                // MLX affine quantization needs K % 32 == 0; a narrower expert
                // (fixtures) stays a dense gather bank.
                let f32_sides = wide && !Weight::affine_gemv_takes(width);
                let sides = (width % 32 == 0).then_some(if f32_sides {
                    DType::Float32
                } else {
                    DType::Float16
                });
                // Eighths of a byte per weight: a code byte, and a scale and
                // a bias per 32 weights.
                let eighths = match sides {
                    None => {
                        if matches!(d.encoding, Encoding::Gguf(GgufTensorType::F32))
                            || matches!(&d.encoding, Encoding::Safe(t) if t == "F32")
                        {
                            32
                        } else {
                            16
                        }
                    }
                    Some(DType::Float32) => 10,
                    Some(_) => 9,
                };
                let bytes = (rows as u64)
                    .saturating_mul(width as u64)
                    .saturating_mul(eighths)
                    / 8;
                Ok((name, d, rows, width, sides, bytes))
            })
            .collect()
    }

    /// What the draft banks may take: the direct plan's charge for them, or
    /// the partial path's auxiliary allowance.
    fn mtp_bank_allowance(&self) -> Result<u64> {
        if self.draft_bank_budget > 0 {
            Ok(self.draft_bank_budget)
        } else {
            self.auxiliary_cache_allowance()
        }
    }

    /// Anonymous bytes the draft banks take once built: what a direct plan
    /// charges beside the dense banks while the MTP head is attached, so the
    /// live-memory gate and the bank admission see the same number. The f32
    /// sides only when the allowance holds them, as in the admission.
    pub fn mtp_bank_estimate(&self) -> Result<u64> {
        let total = |specs: Vec<MtpBankSpec>| specs.iter().fold(0u64, |n, s| n.saturating_add(s.5));
        let wide = total(self.mtp_bank_specs(true)?);
        if wide <= self.mtp_bank_allowance()? {
            Ok(wide)
        } else {
            Ok(total(self.mtp_bank_specs(false)?))
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prepare_mtp_expert_banks(&mut self) -> Result<u64> {
        self.prepare_mtp_expert_banks_with(&mut super::super::memory::admit)
    }

    /// The draft-bank build without the live host admission: it asks for
    /// `WORKING_BYTES` beside the bank, which a 7 GB CI runner refuses.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prepare_fixture_mtp_expert_banks(&mut self) -> Result<u64> {
        self.prepare_mtp_expert_banks_with(&mut |_| Ok(()))
    }

    /// Build the MTP head's routed experts as resident Q8 (affine, g32) banks
    /// so a draft step gathers them on the device. Runs once, at load; the
    /// whole aux tensor streams through 64 MiB row chunks. Both banks or
    /// none: nothing is installed or charged until both evaluated, and a
    /// cache that cannot stage them keeps the row-reader draft path.
    pub fn prepare_mtp_expert_banks_with(
        &mut self,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<u64> {
        if self.mtp_banks_declined {
            return Ok(0);
        }
        if self.mtp_bank_specs(false)?.is_empty() {
            return Ok(0);
        }
        if self
            .mtp_expert_bank_names()
            .iter()
            .all(|name| self.banks.contains_key(name))
        {
            return self.mtp_bank_bytes();
        }
        let Some(specs) = self.mtp_bank_admission()? else {
            self.mtp_banks_declined = true;
            return Ok(0);
        };
        let mut built = self.build_mtp_expert_banks(&specs, admit);
        // The f32 sides need more live headroom than the f16 layout, which
        // the store admits whenever it admits them.
        if built.is_err() && specs.iter().any(|spec| spec.4 == Some(DType::Float32)) {
            let narrow = self.mtp_bank_specs(false)?;
            built = self.build_mtp_expert_banks(&narrow, admit);
        }
        let built = match built {
            Ok(built) => built,
            Err(error) => {
                self.mtp_banks_declined = true;
                return Err(error);
            }
        };
        for (name, bank) in built {
            self.install_bank(name, bank)?;
        }
        super::super::memory::maintain_freelist(self.plan.physical_bytes);
        self.mtp_bank_bytes()
    }

    /// Whether an MTP routed-expert tensor can be repacked band-by-band into
    /// ONE preallocated `OutLayout::RowMajor` bank (`1x` peak memory +
    /// `<= MAX_READ_BYTES` staging) instead of holding chunk vectors beside
    /// `Weight::concatenate_rows` (`2x` peak memory).
    fn mtp_spec_uses_direct_repack(d: &Tensor) -> bool {
        let Some((ty, _)) = d.direct_kind() else {
            return false;
        };
        let Ok(rows) = d.rows() else {
            return false;
        };
        let Ok(width) = d.width() else {
            return false;
        };
        rows > 0 && width > 0 && width.is_multiple_of(ty.block_size())
    }

    /// The layout the draft banks are built in now: the f32 sides when they
    /// fit, else the f16 ones, else none.
    pub fn mtp_bank_admission(&self) -> Result<Option<Vec<MtpBankSpec>>> {
        if self.mtp_disabled {
            return Ok(None);
        }
        let allowance = self.mtp_bank_allowance()?;
        let pinned = self.protected_bytes + self.bank_bytes + self.slot_bytes;
        let room = self.cache_limit.saturating_sub(pinned);
        let planned_slots = self.planned_slot_bytes()?;
        let staging = self.import_staging_bytes()?;
        for wide in [true, false] {
            let specs = self.mtp_bank_specs(wide)?;
            let (mut total, mut peak) = (0u64, 0u64);
            for (_, d, .., bytes) in &specs {
                // Direct GGUF band-repack writes into ONE preallocated bank
                // through a <=64 MiB read buffer (covered by `staging`), so
                // peak residency stays 1x. Non-direct / BF16 safetensors specs
                // still hold chunks alongside `concatenate_rows` (2x).
                let transient = if Self::mtp_spec_uses_direct_repack(d) {
                    *bytes
                } else {
                    bytes.saturating_mul(2)
                };
                peak = peak.max(total.saturating_add(transient));
                total = total.saturating_add(*bytes);
            }
            // The slot banks a cached capacity has yet to build stay pinned
            // beside the draft banks, and the last one still needs its staging.
            let planned = (self.protected_bytes + self.bank_bytes + planned_slots)
                .saturating_add(total)
                .saturating_add(staging);
            if total <= allowance
                && peak.saturating_add(staging) <= room
                && planned <= self.cache_limit
            {
                return Ok(Some(specs));
            }
        }
        Ok(None)
    }

    /// Stream a GGUF quantized MTP expert bank in `<= MAX_READ_BYTES` bands
    /// directly into ONE preallocated `OutLayout::RowMajor` [`Weight`].
    fn build_mtp_bank_direct(&mut self, name: &str, d: &Tensor, rows: usize) -> Result<Weight> {
        let mut bank = d.direct_weight(name, rows)?;
        let row_bytes = d.row_bytes()?;
        let width = d.width()?;
        if row_bytes == 0 || width == 0 {
            return Err(err(format!("Qwen4 MTP bank {name} has zero row bytes")));
        }
        // `Tensor::range` enforces both `rows * row_bytes <= MAX_READ_BYTES`
        // AND `rows * width * 4 <= MAX_READ_BYTES`; bound `band_rows` by the
        // larger stride so Q4_K / Q5_K banks stream cleanly across bands.
        let max_row_stride = row_bytes.max((width as u64).saturating_mul(4));
        let band_rows = (MAX_READ_BYTES / max_row_stride).clamp(1, rows as u64) as usize;
        let file = File::open(&d.path).map_err(err)?;
        for start in (0..rows).step_by(band_rows) {
            let take = (rows - start).min(band_rows);
            let raw = d.read_rows(&file, start, take)?;
            super::expert_slots::repack_band_into_weight(d, name, &bank, start, take, &raw)?;
            self.count_bytes_read(raw.len() as u64);
        }
        if super::super::cuda_qwen4_fast_enabled() {
            let mut promoted = false;
            if let Some(dev_v) = bank.values.ensure_cuda_device()? {
                bank.values = dev_v;
                promoted = true;
            }
            if let Some(s) = &bank.scales
                && let Some(dev_s) = s.ensure_cuda_device()?
            {
                bank.scales = Some(dev_s);
                promoted = true;
            }
            if let Some(b) = &bank.biases
                && let Some(dev_b) = b.ensure_cuda_device()?
            {
                bank.biases = Some(dev_b);
                promoted = true;
            }
            if promoted {
                bank.qlinear = None;
            }
        }
        Ok(bank)
    }

    fn build_mtp_expert_banks(
        &mut self,
        specs: &[MtpBankSpec],
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<Vec<(String, Weight)>> {
        let staging = self.import_staging_bytes()?;
        let mut built = Vec::with_capacity(specs.len());
        let mut held = 0u64;
        for (name, d, rows, width, sides, bytes) in specs {
            let (rows, width, bytes) = (*rows, *width, *bytes);
            if Self::mtp_spec_uses_direct_repack(d) {
                self.evict_to(self.cache_limit.saturating_sub(held + bytes + staging))?;
                admit(bytes + super::super::memory::WORKING_BYTES)?;
                let bank = self.build_mtp_bank_direct(name, d, rows)?;
                held += bank.bytes()?;
                built.push((name.clone(), bank));
                continue;
            }
            self.evict_to(
                self.cache_limit
                    .saturating_sub(held + bytes.saturating_mul(2) + staging),
            )?;
            admit(bytes.saturating_mul(2) + super::super::memory::WORKING_BYTES)?;
            let chunk = (MAX_READ_BYTES as usize / (width * 4)).clamp(1, rows);
            let mut chunks = Vec::with_capacity(rows.div_ceil(chunk));
            for start in (0..rows).step_by(chunk) {
                let take = (rows - start).min(chunk);
                let weight = if d.is_gguf_quantized() {
                    d.import_rows(start, take)?
                } else {
                    let values = d.import_rows(start, take)?.values;
                    if let Some(sides) = sides {
                        Weight::quantize_q8(&values, *sides)?
                    } else {
                        Weight {
                            values,
                            dense_bf16: None,
                            scales: None,
                            biases: None,
                            group: 0,
                            bits: 0,
                            mode: String::new(),
                            q8_symmetric_128: false,
                            qlinear: None,
                        }
                    }
                };
                let arrays: Vec<_> = [
                    Some(&weight.values),
                    weight.scales.as_ref(),
                    weight.biases.as_ref(),
                ]
                .into_iter()
                .flatten()
                .collect();
                MxArray::eval_arrays_with_context(&arrays, "Qwen4 MTP expert bank chunk")?;
                chunks.push(Arc::new(weight));
            }
            let bank = Weight::concatenate_rows(&chunks)?;
            let arrays: Vec<_> = [
                Some(&bank.values),
                bank.scales.as_ref(),
                bank.biases.as_ref(),
            ]
            .into_iter()
            .flatten()
            .collect();
            MxArray::eval_arrays_with_context(&arrays, "Qwen4 MTP expert bank")?;
            drop(chunks);
            held += bank.bytes()?;
            built.push((name.clone(), bank));
        }
        Ok(built)
    }
}

impl Store {
    /// Share one packed projection for small windows when layouts agree.
    /// Original bank entries become views into that allocation, so persistent
    /// weight bytes do not grow. The reference's shared-expert prefill port
    /// joins only the two 640-row projections with unchanged NAX column tiles.
    pub fn linear_pair(
        &mut self,
        x: &MxArray,
        first: &str,
        second: &str,
    ) -> Result<(MxArray, MxArray)> {
        let shape = x.shape()?;
        let width = shape
            .last()
            .copied()
            .filter(|&width| width > 0)
            .ok_or_else(|| {
                err("Qwen4 paired projection input requires a positive final dimension")
            })?;
        let rows = x.size()? / width as u64;
        // mlxfast TrackFastModel.moeForwardShared, MLXFAST-SHAREDFUSE.
        // Generalize across `H % 64 == 0, I % 64 == 0` (e.g. `2560/640` and
        // `2048/512`): each 64-column NAX tile retains its inputs and
        // accumulation order when gate + up are concatenated.
        let wide_shared = if (512..=4096).contains(&rows)
            && width >= 64
            && width % 64 == 0
            && x.dtype()? == DType::BFloat16
            && first.ends_with(".ffn_gate_shexp.weight")
            && second.ends_with(".ffn_up_shexp.weight")
            && super::super::tf32_enabled()
            && unsafe { mlx_sys::mlx_metal_is_nax_available() }
        {
            let k_words = width / 4;
            let k_groups = width / 32;
            let eligible = |w: &Weight| -> Result<Option<i64>> {
                if w.mode != "affine"
                    || w.bits != 8
                    || w.group != 32
                    || w.values.dtype()? != DType::Uint32
                {
                    return Ok(None);
                }
                let ws = w.values.shape()?;
                if ws.len() != 2 || ws[0] < 64 || ws[0] % 64 != 0 || ws[1] != k_words {
                    return Ok(None);
                }
                let n = ws[0];
                let ok_sides = w.scales.as_ref().is_some_and(|s| {
                    s.dtype().ok() == Some(DType::Float16)
                        && s.shape().is_ok_and(|shape| *shape == [n, k_groups])
                }) && w.biases.as_ref().is_some_and(|b| {
                    b.dtype().ok() == Some(DType::Float16)
                        && b.shape().is_ok_and(|shape| *shape == [n, k_groups])
                });
                Ok(ok_sides.then_some(n))
            };
            match (self.banks.get(first), self.banks.get(second)) {
                (Some(a), Some(b)) => match (eligible(a)?, eligible(b)?) {
                    (Some(na), Some(nb)) => na == nb,
                    _ => false,
                },
                _ => false,
            }
        } else {
            false
        };
        // The reference groups QKV/Z/B/A projections. Here A/B are F32
        // source matrices with cached BF16 compute weights, unlike Q8 QKV/Z.
        // A wider N changes MLX's matrix-multiply schedule for short windows.
        // This must precede the paired-bank cache lookup: a bank prepared by
        // singleton decoding must not opt a later verification window in.
        if first.ends_with(".ssm_alpha.weight") && second.ends_with(".ssm_beta.weight") {
            return Ok((self.linear(first, x)?, self.linear(second, x)?));
        }
        let is_indexer_qk =
            first.ends_with(".indexer.q_proj.weight") && second.ends_with(".indexer.k_proj.weight");
        if rows <= 8
            || wide_shared
            || (is_indexer_qk && (!crate::accelerator::cuda_ops_available() || rows <= 32))
            || (crate::accelerator::cuda_ops_available() && rows <= 16)
            || (super::super::cuda_qwen4_fast_enabled() && rows >= 17)
        {
            let key = (first.to_owned(), second.to_owned());
            if !self.paired_banks.contains_key(&key)
                && let (Some(a), Some(b)) = (
                    self.banks.get(first).cloned(),
                    self.banks.get(second).cloned(),
                )
            {
                let storage_compatible = match (&a.scales, &b.scales) {
                    (Some(a), Some(b)) => a.dtype()? == b.dtype()?,
                    (None, None) => a.bf16_matrix()?.is_some() && b.bf16_matrix()?.is_some(),
                    _ => false,
                };
                let compatible = storage_compatible
                    && a.mode == b.mode
                    && a.bits == b.bits
                    && a.group == b.group
                    && a.values.shape()?[1] == b.values.shape()?[1]
                    && a.values.dtype()? == b.values.dtype()?
                    && a.biases.is_some() == b.biases.is_some();
                let bytes = a.bytes()? + b.bytes()?;
                if compatible && bytes <= MAX_READ_BYTES * 3 {
                    // Pairing is optional; existing projections remain
                    // valid when transient concatenation cannot be admitted.
                    let admitted = if self.plan.direct || self.slot_bank_budget.is_some() {
                        super::super::memory::admit_direct(bytes)
                    } else {
                        super::super::memory::admit(bytes)
                    };
                    if admitted.is_err() {
                        return Ok((self.linear(first, x)?, self.linear(second, x)?));
                    }
                    let joined = Arc::new(
                        Weight::concatenate_rows(&[a.clone(), b.clone()])?.with_cached_qlinear(),
                    );
                    let joined_mxfp8_sw = joined
                        .qlinear()
                        .and_then(|ql| ql.prepare_mxfp8_swizzled_scale_lazy());
                    let arrays: Vec<_> = if let Some(t64) = joined.tiled64_q8()? {
                        vec![t64.plane0, t64.meta, &joined.values]
                    } else {
                        [
                            Some(&joined.values),
                            joined.dense_bf16.as_ref(),
                            joined.scales.as_ref(),
                            joined.biases.as_ref(),
                            joined_mxfp8_sw.as_ref(),
                        ]
                        .into_iter()
                        .flatten()
                        .collect()
                    };
                    MxArray::eval_arrays_with_context(
                        &arrays,
                        "Qwen4 paired projection preparation",
                    )?;
                    if let (Some(ql), Some(sw)) = (joined.qlinear(), joined_mxfp8_sw) {
                        ql.set_mxfp8_swizzled_scale(sw);
                    }
                    let n = a.values.shape()?[0] as usize;
                    self.banks.insert(
                        first.into(),
                        Arc::new(joined.slice_rows(0, n)?.with_cached_qlinear()),
                    );
                    self.banks.insert(
                        second.into(),
                        Arc::new(
                            joined
                                .slice_rows(n, b.values.shape()?[0] as usize)?
                                .with_cached_qlinear(),
                        ),
                    );
                    self.paired_banks.insert(key.clone(), joined);
                }
            }
            if let Some(bank) = self.paired_banks.get(&key) {
                let output = bank.linear(x)?;
                let n = self.descriptor(first)?.rows()? as i64;
                let axis = output.ndim()? as usize - 1;
                return Ok((
                    output.slice_axis(axis, 0, n)?,
                    output.slice_axis(axis, n, output.shape()?[axis])?,
                ));
            }
        }
        Ok((self.linear(first, x)?, self.linear(second, x)?))
    }

    /// Share one packed 3-way projection on CUDA (e.g. QSA `q_proj + k_proj + v_proj`
    /// -> `[N_q + N_k + N_v, K]`) into a single MXFP8/Q8_0/BF16 GEMM when all three
    /// resident banks have compatible storage layouts. Original bank entries become
    /// zero-copy slices into the joined allocation so persistent VRAM does not grow.
    pub fn linear_triple_cuda(
        &mut self,
        x: &MxArray,
        first: &str,
        second: &str,
        third: &str,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(None);
        }
        let key = (first.to_owned(), format!("{second}\0{third}"));
        if !self.paired_banks.contains_key(&key)
            && let (Some(a), Some(b), Some(c)) = (
                self.banks.get(first).cloned(),
                self.banks.get(second).cloned(),
                self.banks.get(third).cloned(),
            )
        {
            let storage_compatible = match (&a.scales, &b.scales, &c.scales) {
                (Some(sa), Some(sb), Some(sc)) => {
                    sa.dtype()? == sb.dtype()? && sa.dtype()? == sc.dtype()?
                }
                (None, None, None) => {
                    a.bf16_matrix()?.is_some()
                        && b.bf16_matrix()?.is_some()
                        && c.bf16_matrix()?.is_some()
                }
                _ => false,
            };
            let shapes_2d = a.values.ndim()? == 2 && b.values.ndim()? == 2 && c.values.ndim()? == 2;
            let compatible = storage_compatible
                && shapes_2d
                && a.mode == b.mode
                && a.mode == c.mode
                && a.bits == b.bits
                && a.bits == c.bits
                && a.group == b.group
                && a.group == c.group
                && a.values.shape_at(1)? == b.values.shape_at(1)?
                && a.values.shape_at(1)? == c.values.shape_at(1)?
                && a.values.dtype()? == b.values.dtype()?
                && a.values.dtype()? == c.values.dtype()?
                && a.biases.is_some() == b.biases.is_some()
                && a.biases.is_some() == c.biases.is_some()
                && a.q8_symmetric_128 == b.q8_symmetric_128
                && a.q8_symmetric_128 == c.q8_symmetric_128;
            let (na, nb, nc) = if compatible {
                (
                    a.values.shape_at(0)? as usize,
                    b.values.shape_at(0)? as usize,
                    c.values.shape_at(0)? as usize,
                )
            } else {
                (0, 0, 0)
            };
            let mxfp8_ok = if compatible
                && na > 0
                && nb > 0
                && nc > 0
                && a.mode == crate::models::quantized_linear::MXFP8_MODE
            {
                let n_total = na.saturating_add(nb).saturating_add(nc);
                let val_cols = a.values.shape_at(1)? as usize;
                let val_aligned = (na * val_cols * 4).is_multiple_of(16)
                    && ((na + nb) * val_cols * 4).is_multiple_of(16);
                let sc_aligned = a.scales.as_ref().is_some_and(|s| {
                    s.ndim().ok() == Some(2)
                        && s.shape_at(1).ok().is_some_and(|sc_cols| {
                            let sc_cols = sc_cols as usize;
                            (na * sc_cols).is_multiple_of(16)
                                && ((na + nb) * sc_cols).is_multiple_of(16)
                        })
                });
                n_total.is_multiple_of(128) && val_aligned && sc_aligned
            } else {
                na > 0 && nb > 0 && nc > 0
            };
            let bytes = a.bytes()? + b.bytes()? + c.bytes()?;
            if compatible && mxfp8_ok && bytes <= MAX_READ_BYTES * 3 {
                let admitted = if self.plan.direct || self.slot_bank_budget.is_some() {
                    super::super::memory::admit_direct(bytes)
                } else {
                    super::super::memory::admit(bytes)
                };
                if admitted.is_err() {
                    return Ok(None);
                }
                let joined = match Weight::concatenate_rows(&[a, b, c]) {
                    Ok(w) => Arc::new(w.with_cached_qlinear()),
                    Err(err) => {
                        tracing::warn!(
                            "Qwen4 optional CUDA triple projection concat failed ({err}); falling back to resident projections"
                        );
                        return Ok(None);
                    }
                };
                let joined_mxfp8_sw = joined
                    .qlinear()
                    .and_then(|ql| ql.prepare_mxfp8_swizzled_scale_lazy());
                let base_arrays: Vec<_> = if let Some(t64) = joined.tiled64_q8()? {
                    vec![t64.plane0, t64.meta, &joined.values]
                } else {
                    [
                        Some(&joined.values),
                        joined.dense_bf16.as_ref(),
                        joined.scales.as_ref(),
                        joined.biases.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    .collect()
                };
                let mut sw_ready = false;
                let eval_ok = if let Some(sw) = joined_mxfp8_sw.as_ref() {
                    let mut all = base_arrays.clone();
                    all.push(sw);
                    if MxArray::eval_arrays_with_context(
                        &all,
                        "Qwen4 CUDA triple projection preparation",
                    )
                    .is_ok()
                    {
                        sw_ready = true;
                        true
                    } else {
                        MxArray::eval_arrays_with_context(
                            &base_arrays,
                            "Qwen4 CUDA triple projection preparation",
                        )
                        .is_ok()
                    }
                } else {
                    MxArray::eval_arrays_with_context(
                        &base_arrays,
                        "Qwen4 CUDA triple projection preparation",
                    )
                    .is_ok()
                };
                if !eval_ok {
                    tracing::warn!(
                        "Qwen4 optional CUDA triple projection eval failed; falling back to resident projections"
                    );
                    return Ok(None);
                }
                if sw_ready && let (Some(ql), Some(sw)) = (joined.qlinear(), joined_mxfp8_sw) {
                    ql.set_mxfp8_swizzled_scale(sw);
                }
                // Stage all sliced replacement views before mutating `self.banks` / `self.paired_banks`.
                let slice_a = match joined.slice_rows(0, na) {
                    Ok(w) => Arc::new(w.with_cached_qlinear()),
                    Err(_) => return Ok(None),
                };
                let slice_b = match joined.slice_rows(na, nb) {
                    Ok(w) => Arc::new(w.with_cached_qlinear()),
                    Err(_) => return Ok(None),
                };
                let slice_c = match joined.slice_rows(na + nb, nc) {
                    Ok(w) => Arc::new(w.with_cached_qlinear()),
                    Err(_) => return Ok(None),
                };
                // Always publish `(second, third)` as a zero-copy slice of `joined`
                // so a subsequent decode/verify `linear_pair(k, v)` never
                // re-materializes a second resident copy of K+V.
                let pair_bc_key = (second.to_owned(), third.to_owned());
                let slice_bc = match joined.slice_rows(na, nb + nc) {
                    Ok(w) => Arc::new(w.with_cached_qlinear()),
                    Err(_) => return Ok(None),
                };
                self.banks.insert(first.into(), slice_a);
                self.banks.insert(second.into(), slice_b);
                self.banks.insert(third.into(), slice_c);
                self.paired_banks.insert(pair_bc_key, slice_bc);
                self.paired_banks.insert(key.clone(), joined);
            }
        }
        if let Some(bank) = self.paired_banks.get(&key) {
            let output = bank.linear(x)?;
            let n0 = self.descriptor(first)?.rows()? as i64;
            let n1 = self.descriptor(second)?.rows()? as i64;
            let axis = output.ndim()? as usize - 1;
            let total = output.shape()?[axis];
            return Ok(Some((
                output.slice_axis(axis, 0, n0)?,
                output.slice_axis(axis, n0, n0 + n1)?,
                output.slice_axis(axis, n0 + n1, total)?,
            )));
        }
        Ok(None)
    }

    /// Pre-build all eligible QSA 3-way fused Splash Tiled64 Q8_0 banks
    /// (`attn_q` + `attn_k` + `attn_v`) right after fixed-bank load completes,
    /// using ONE batched `eval_arrays_with_context` + ONE `synchronize_checked`
    /// instead of 10+ lazy blocking sync drains during Chunk 0 of prefill.
    ///
    /// Respects `MAX_READ_BYTES * 3` and `admit` / `admit_direct` memory
    /// admission identically to [`Self::ensure_tiled64_triple_bank`], flushing
    /// in sub-batches if live headroom cannot hold every triple's temporary
    /// copy simultaneously.
    pub(super) fn prebuild_qsa_triple_banks(&mut self) -> Result<()> {
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return Ok(());
        }
        let mut triples: Vec<(String, String, String)> = Vec::new();
        for name in self.banks.keys() {
            if let Some(prefix) = name.strip_suffix(".attn_q.weight") {
                let k_name = format!("{prefix}.attn_k.weight");
                let v_name = format!("{prefix}.attn_v.weight");
                if self.banks.contains_key(&k_name) && self.banks.contains_key(&v_name) {
                    let key = (name.clone(), format!("{k_name}+{v_name}"));
                    if !self.paired_banks.contains_key(&key) {
                        triples.push((name.clone(), k_name, v_name));
                    }
                }
            }
        }
        if triples.is_empty() {
            return Ok(());
        }
        triples.sort();

        struct StagedTriple {
            first: String,
            second: String,
            third: String,
            key: (String, String),
            na: usize,
            nb: usize,
            nc: usize,
            joined: Arc<Weight>,
        }

        let admit_triple_bytes = |store: &Self, bytes: u64| -> bool {
            if store.plan.direct || store.slot_bank_budget.is_some() {
                super::super::memory::admit_direct(bytes).is_ok()
            } else {
                super::super::memory::admit(bytes).is_ok()
            }
        };

        let flush_batch = |store: &mut Self, batch: &mut Vec<StagedTriple>| -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            {
                let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(batch.len() * 3);
                for item in batch.iter() {
                    if let Some(t64) = item.joined.tiled64_q8()? {
                        eval_refs.push(t64.plane0);
                        eval_refs.push(t64.meta);
                        eval_refs.push(&item.joined.values);
                    }
                }
                if !eval_refs.is_empty() {
                    MxArray::eval_arrays_with_context(
                        &eval_refs,
                        "Qwen4 prebuild paired triple Tiled64 projections",
                    )?;
                    crate::array::memory::synchronize_checked(
                        "qwen4::prebuild_qsa_triple_banks::sync",
                    )?;
                }
            }
            // Stage all replacement views before mutating `store.banks` /
            // `store.paired_banks` so an error leaves existing banks intact.
            let mut replacements = Vec::with_capacity(batch.len());
            for item in batch.drain(..) {
                let slice_a = Arc::new(item.joined.slice_rows(0, item.na)?);
                let slice_b = Arc::new(item.joined.slice_rows(item.na, item.nb)?);
                let slice_c = Arc::new(item.joined.slice_rows(item.na + item.nb, item.nc)?);
                replacements.push((
                    item.first,
                    item.second,
                    item.third,
                    item.key,
                    slice_a,
                    slice_b,
                    slice_c,
                    item.joined,
                ));
            }
            for (first, second, third, key, slice_a, slice_b, slice_c, joined) in replacements {
                store.banks.insert(first, slice_a);
                store.banks.insert(second, slice_b);
                store.banks.insert(third, slice_c);
                store.paired_banks.insert(key, joined);
            }
            super::super::memory::maintain_freelist(store.plan.physical_bytes);
            Ok(())
        };

        let mut batch: Vec<StagedTriple> = Vec::with_capacity(triples.len());
        let mut batch_bytes = 0u64;

        for (first, second, third) in triples {
            let key = (first.clone(), format!("{second}+{third}"));
            if self.paired_banks.contains_key(&key) {
                continue;
            }
            let (Some(a), Some(b), Some(c)) = (
                self.banks.get(&first).cloned(),
                self.banks.get(&second).cloned(),
                self.banks.get(&third).cloned(),
            ) else {
                continue;
            };
            let (Some(ta), Some(tb), Some(tc)) =
                (a.tiled64_q8()?, b.tiled64_q8()?, c.tiled64_q8()?)
            else {
                continue;
            };
            if ta.k != tb.k || ta.k != tc.k {
                continue;
            }
            let bytes = a.bytes()? + b.bytes()? + c.bytes()?;
            if bytes > MAX_READ_BYTES * 3 {
                continue;
            }
            let next_batch_bytes = batch_bytes.saturating_add(bytes);
            if !admit_triple_bytes(self, next_batch_bytes) {
                if !batch.is_empty() {
                    flush_batch(self, &mut batch)?;
                    batch_bytes = 0;
                }
                if !admit_triple_bytes(self, bytes) {
                    continue;
                }
            }
            let (na, nb, nc) = (ta.n, tb.n, tc.n);
            let joined = Arc::new(Weight::concatenate_rows(&[a, b, c])?);
            batch_bytes = batch_bytes.saturating_add(bytes);
            batch.push(StagedTriple {
                first,
                second,
                third,
                key,
                na,
                nb,
                nc,
                joined,
            });
        }

        flush_batch(self, &mut batch)
    }

    /// Prepare or fetch a 3-way fused Splash Tiled64 Q8_0 bank (e.g. QSA
    /// `attn_q` + `attn_k` + `attn_v` -> `[N_q + N_k + N_v, H]`). Original
    /// bank entries become zero-copy 64-row-aligned slices into the joined
    /// allocation so persistent weight bytes do not grow.
    pub(super) fn ensure_tiled64_triple_bank(
        &mut self,
        first: &str,
        second: &str,
        third: &str,
    ) -> Result<Option<Arc<Weight>>> {
        let key = (first.to_owned(), format!("{second}+{third}"));
        if let Some(bank) = self.paired_banks.get(&key) {
            return Ok(Some(bank.clone()));
        }
        let (Some(a), Some(b), Some(c)) = (
            self.banks.get(first).cloned(),
            self.banks.get(second).cloned(),
            self.banks.get(third).cloned(),
        ) else {
            return Ok(None);
        };
        let (Some(ta), Some(tb), Some(tc)) = (a.tiled64_q8()?, b.tiled64_q8()?, c.tiled64_q8()?)
        else {
            return Ok(None);
        };
        if ta.k != tb.k || ta.k != tc.k {
            return Ok(None);
        }
        let bytes = a.bytes()? + b.bytes()? + c.bytes()?;
        if bytes > MAX_READ_BYTES * 3 {
            return Ok(None);
        }
        let admitted = if self.plan.direct || self.slot_bank_budget.is_some() {
            super::super::memory::admit_direct(bytes)
        } else {
            super::super::memory::admit(bytes)
        };
        if admitted.is_err() {
            return Ok(None);
        }
        let (na, nb, nc) = (ta.n, tb.n, tc.n);
        let joined = Arc::new(Weight::concatenate_rows(&[a, b, c])?);
        if let Some(t64) = joined.tiled64_q8()? {
            MxArray::eval_arrays_with_context(
                &[t64.plane0, t64.meta, &joined.values],
                "Qwen4 paired triple Tiled64 projection preparation",
            )?;
            crate::array::memory::synchronize_checked("qwen4::ensure_tiled64_triple_bank::sync")?;
        }
        let slice_a = Arc::new(joined.slice_rows(0, na)?);
        let slice_b = Arc::new(joined.slice_rows(na, nb)?);
        let slice_c = Arc::new(joined.slice_rows(na + nb, nc)?);
        self.banks.insert(first.into(), slice_a);
        self.banks.insert(second.into(), slice_b);
        self.banks.insert(third.into(), slice_c);
        self.paired_banks.insert(key, joined.clone());
        Ok(Some(joined))
    }

    /// 3-way fused Splash Tiled64 Q8_0 projection using a shared pre-quantized
    /// INT8-activation prefill input (e.g. QSA `attn_q` + `attn_k` + `attn_v` ->
    /// `[N_q + N_k + N_v, H]`), avoiding 2 extra GEMM dispatches, 2 barriers,
    /// and 2 redundant reads of `(xq, x_sa)` per QSA layer.
    pub(in crate::models::qwen4_exp) fn try_tiled64_triple_quantized(
        &mut self,
        q: &crate::kernels::qwen4::metal::QuantizedPrefillInput,
        first: &str,
        second: &str,
        third: &str,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return Ok(None);
        }
        let Some(bank) = self.ensure_tiled64_triple_bank(first, second, third)? else {
            return Ok(None);
        };
        let Some(output) =
            bank.linear_int8_quantized(q, None, crate::kernels::qwen4::metal::TILED64_EP_NONE)?
        else {
            return Ok(None);
        };
        let n0 = self.descriptor(first)?.rows()? as i64;
        let n1 = self.descriptor(second)?.rows()? as i64;
        let axis = output.ndim()? as usize - 1;
        let total = output.shape()?[axis];
        Ok(Some((
            output.slice_axis(axis, 0, n0)?,
            output.slice_axis(axis, n0, n0 + n1)?,
            output.slice_axis(axis, n0 + n1, total)?,
        )))
    }
}

impl Weight {
    /// The input widths the affine expert GEMV takes: the generic fast path
    /// uses a different accumulation for K%512=0.
    fn affine_gemv_takes(k: usize) -> bool {
        !k.is_multiple_of(512)
    }

    pub fn expert_rows(
        &self,
        x: &MxArray,
        ids: &MxArray,
        experts: usize,
        sorted: bool,
    ) -> Result<MxArray> {
        if self.mode == "affine"
            && matches!(self.bits, 5 | 8)
            && self.group == 32
            && let (Some(scales), Some(biases)) = (&self.scales, &self.biases)
            && scales.dtype().ok() == Some(DType::Float16)
            && ids.size()? <= 80
            && x.shape()?
                .last()
                .is_some_and(|&k| Self::affine_gemv_takes(k as usize))
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            return crate::kernels::qwen4::metal::affine_expert_gemv(
                x,
                ids,
                &self.values,
                scales,
                biases,
                experts,
                self.group,
                self.bits,
            );
        }
        if self.mode != "affine"
            && ids.size()? <= 80
            && let (Some(scales), Some(biases)) = (&self.scales, &self.biases)
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            return crate::kernels::qwen4::metal::expert_gemv(
                x,
                ids,
                &self.values,
                scales,
                biases,
                experts,
                self.group,
                self.bits,
                &self.mode,
            );
        }
        self.gather_rows(x, ids, experts, sorted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::gguf::{GgufMetaValue, GgufTensorType};
    use crate::utils::gguf_test_fixtures::build_minimal_gguf;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!("{label}-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn prepare_banks_gguf_parallel_refuses_install_on_final_window_gpu_sync_error() {
        let dir = TempDirGuard::new("qwen4-parallel-sync-fail");
        let path = dir.0.join("model.gguf");
        let rows = 8u32;
        let width = 32u32;
        let q5_1_bytes: Vec<u8> = (0..rows)
            .flat_map(|row| {
                let [d, m] = [0.015625f32, -0.25].map(|v| half::f16::from_f32(v).to_le_bytes());
                d.into_iter()
                    .chain(m)
                    .chain(row.wrapping_mul(7919).to_le_bytes())
                    .chain([row as u8; 16])
            })
            .collect();
        let f32_bytes: Vec<u8> = (0..(rows * width))
            .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
            .collect();
        let gguf = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("qwen4exp".into()),
            )],
            &[
                (
                    "blk.0.attn_q.weight",
                    &[u64::from(width), u64::from(rows)],
                    GgufTensorType::Q5_1,
                    &q5_1_bytes,
                ),
                (
                    "blk.0.attn_v.weight",
                    &[u64::from(width), u64::from(rows)],
                    GgufTensorType::F32,
                    &f32_bytes,
                ),
            ],
        );
        std::fs::write(&path, &gguf).unwrap();

        let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();
        let names = vec![
            "blk.0.attn_q.weight".to_owned(),
            "blk.0.attn_v.weight".to_owned(),
        ];

        {
            let _fail = crate::array::fail_native_call_at(
                "qwen4::prepare_banks_gguf_parallel::sync",
                "simulated Metal final-window command buffer failure",
            );
            let err = store
                .prepare_banks_gguf_parallel(names.clone(), &mut |_| Ok(()))
                .expect_err("final-window GPU sync failure must abort bank installation");
            assert!(
                err.to_string()
                    .contains("qwen4::prepare_banks_gguf_parallel::sync"),
                "unexpected error: {err}"
            );
        }

        // Fail-closed invariant: no bank from any window may be installed.
        assert!(
            store.banks.is_empty(),
            "failed parallel prepare must not install any bank"
        );
        assert_eq!(store.bank_bytes, 0);
        assert_eq!(store.bytes_read, 0);

        // Without the injected GPU failure, retrying installs both banks cleanly.
        assert!(
            store
                .prepare_banks_gguf_parallel(names.clone(), &mut |_| Ok(()))
                .unwrap()
        );
        for name in &names {
            assert!(
                store.banks.contains_key(name),
                "expected bank {name} installed after clean sync"
            );
        }
    }

    #[test]
    fn try_linear_ple_pair_metal_leaves_resident_banks_intact_on_sync_failure() {
        if crate::accelerator::cuda_ops_available()
            || crate::accelerator::active_backend() != crate::accelerator::ActiveBackend::MetalGpu
            || !crate::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        let dir = TempDirGuard::new("qwen4-ple-pair-sync-fail");
        let path = dir.0.join("model.gguf");
        let rows = 8u32;
        let width = 64u32;
        let make_bf16_bytes = |bias: f32| -> Vec<u8> {
            (0..(rows * width))
                .flat_map(|i| {
                    let v = ((i as f32) * 0.01 + bias).sin();
                    half::bf16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let key_name = "blk.0.ple.k_proj.weight";
        let val_name = "blk.0.ple.v_proj.weight";
        let gguf = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("qwen4exp".into()),
            )],
            &[
                (
                    key_name,
                    &[u64::from(width), u64::from(rows)],
                    GgufTensorType::BF16,
                    &make_bf16_bytes(0.1),
                ),
                (
                    val_name,
                    &[u64::from(width), u64::from(rows)],
                    GgufTensorType::BF16,
                    &make_bf16_bytes(0.7),
                ),
            ],
        );
        std::fs::write(&path, &gguf).unwrap();

        let mut store = Store::open_fixture(&path, Some(&dir.0)).unwrap();
        let names = vec![key_name.to_owned(), val_name.to_owned()];
        assert!(
            store
                .prepare_banks_gguf_parallel(names, &mut |_| Ok(()))
                .unwrap()
        );
        let orig_k = Arc::clone(store.banks.get(key_name).expect("resident key bank"));
        let orig_v = Arc::clone(store.banks.get(val_name).expect("resident value bank"));
        assert!(store.paired_banks.is_empty());

        let x_bf16: Vec<u16> = (0..(2 * width))
            .map(|i| half::bf16::from_f32(((i as f32) * 0.03 + 0.2).cos()).to_bits())
            .collect();
        let x = MxArray::from_bfloat16(&x_bf16, &[1, 2, i64::from(width)]).unwrap();

        {
            let _fail = crate::array::fail_native_call_at(
                "qwen4::try_linear_ple_pair_metal::sync",
                "simulated Metal paired PLE concat sync failure",
            );
            let err = match store.try_linear_ple_pair_metal(&x, key_name, val_name) {
                Ok(_) => panic!("sync failure must abort paired PLE bank replacement"),
                Err(err) => err,
            };
            assert!(
                err.to_string()
                    .contains("qwen4::try_linear_ple_pair_metal::sync"),
                "unexpected error: {err}"
            );
        }

        // Fail-closed invariant: original resident banks retain exact Arc
        // identity and remain usable; `paired_banks` stays empty.
        assert!(
            Arc::ptr_eq(
                store.banks.get(key_name).expect("original key bank intact"),
                &orig_k
            ),
            "key bank Arc identity must be unchanged after sync failure"
        );
        assert!(
            Arc::ptr_eq(
                store
                    .banks
                    .get(val_name)
                    .expect("original value bank intact"),
                &orig_v
            ),
            "value bank Arc identity must be unchanged after sync failure"
        );
        assert!(
            store.paired_banks.is_empty(),
            "paired_banks must remain empty after sync failure"
        );

        let ref_k = store.linear_ple_window(key_name, &x).unwrap();
        let ref_v = store.linear_ple_window(val_name, &x).unwrap();

        // Retrying without fault injection succeeds and installs the paired bank.
        let (pair_k, pair_v) = store
            .try_linear_ple_pair_metal(&x, key_name, val_name)
            .unwrap()
            .expect("retry without fault injection must succeed");
        assert!(
            store
                .paired_banks
                .contains_key(&(key_name.to_owned(), val_name.to_owned()))
        );
        assert_eq!(
            pair_k.shape().unwrap().to_vec(),
            vec![1, 2, i64::from(rows)]
        );
        assert_eq!(
            pair_v.shape().unwrap().to_vec(),
            vec![1, 2, i64::from(rows)]
        );
        assert_eq!(
            pair_k
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
            ref_k
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
        );
        assert_eq!(
            pair_v
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
            ref_v
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
        );
    }
}
