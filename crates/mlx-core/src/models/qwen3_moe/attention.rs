//! Qwen3-MoE grouped-query attention with per-head Q/K RMSNorm and full RoPE.
//!
//! Uses [`PagedAttentionCore`] directly for flat, single-sequence paged, and
//! batched paged decode paths, getting:
//! - Fused Q/K RMSNorm + transpose + non-traditional RoPE (`qk_norm_rope_offsets`)
//!   whenever unscaled RoPE is active and `head_dim % 128 == 0` (e.g. `head_dim = 128`).
//! - `PagedDecodeRouteHint::ForceD128` for the grouped striped decode kernel on
//!   `(32, 4)` / `(64, 4)` GQA geometries (falling back cleanly to generic V2
//!   when ineligible).
//! - Standard direct-convention RMSNorm (NO Qwen3.5 `+1` shift).

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::models::attention_core::{
    BatchedDecodeLabels, CacheHitPrefillRoute, PagedAttentionCore,
};
use crate::models::quant_dispatch::KQUANT_TILE_ROWS;
use crate::models::quantized_linear::{LinearProj, MixerResidual};
use crate::nn::Linear;
use crate::nn::rope_scaling::RopeScaling;
use crate::nn::{RMSNorm, RoPE};
use crate::transformer::KVCache;
use crate::transformer::paged_kv_cache_adapter::{
    PagedDecodeRouteHint, PagedKVCacheAdapter, SeqId,
};

use super::config::Qwen3MoeYarnScaling;

/// Build a Qwen3-MoE [`RoPE`] layer (unscaled `RoPE::new` by default so the
/// fused `qk_norm_rope_offsets` fast path activates, or YaRN when configured).
fn build_rope(head_dim: i32, rope_theta: f64, yarn: Option<Qwen3MoeYarnScaling>) -> Result<RoPE> {
    let Some(yarn) = yarn else {
        return Ok(RoPE::new(head_dim, Some(false), Some(rope_theta), None));
    };

    // Standard Splash/HF YaRN defaults -> reuse crate::nn::RoPE::yarn directly.
    if (yarn.beta_fast - 32.0).abs() < 1e-9
        && (yarn.beta_slow - 1.0).abs() < 1e-9
        && (yarn.mscale - 1.0).abs() < 1e-9
        && yarn.mscale_all_dim.abs() < 1e-9
    {
        return RoPE::yarn(
            head_dim,
            head_dim,
            rope_theta,
            &RopeScaling {
                factor: yarn.factor,
                original_context_tokens: yarn.original_max_position_embeddings,
            },
        );
    }

    // Parameterized HF/mlx-lm YaRN with custom beta_fast / beta_slow / mscale.
    let half = (head_dim / 2) as usize;
    let dim_f = f64::from(head_dim);
    let log_theta = rope_theta.ln();
    let orig = f64::from(yarn.original_max_position_embeddings);
    let corr_dim = |rotations: f64| {
        dim_f * (orig / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * log_theta)
    };
    let low = corr_dim(yarn.beta_fast).floor().max(0.0);
    let mut high = corr_dim(yarn.beta_slow).ceil().min(dim_f - 1.0);
    if (high - low).abs() < f64::EPSILON {
        high += 0.001;
    }

    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let freq_extra = rope_theta.powf((2 * i) as f64 / dim_f);
        let freq_inter = yarn.factor * freq_extra;
        let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
        let mask = 1.0 - ramp;
        let period = (freq_inter * freq_extra) / (freq_inter * mask + freq_extra * (1.0 - mask));
        freqs.push(period as f32);
    }
    let get_mscale = |scale: f64, mscale: f64| -> f64 {
        if scale <= 1.0 || mscale == 0.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    };
    let attn_factor =
        get_mscale(yarn.factor, yarn.mscale) / get_mscale(yarn.factor, yarn.mscale_all_dim);
    let freqs_arr = MxArray::from_float32(&freqs, &[half as i64])?;
    Ok(RoPE::with_freqs(
        head_dim,
        false,
        freqs_arr,
        Some(attn_factor),
    ))
}

fn kquant_tile_aligned(proj: &LinearProj, widths: &[i64]) -> bool {
    match proj {
        LinearProj::Quantized(ql) => {
            !ql.is_kquant_tiled() || widths.iter().all(|w| w % KQUANT_TILE_ROWS == 0)
        }
        LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => true,
    }
}

/// Concatenate compatible dense (`LinearProj::Standard`, non-quantized) linear
/// projections along axis 0 (rows), preserving matching biases if present.
/// Returns `(merged_proj, merged_weight, merged_bias)` after materializing the
/// concatenated tensors so callers can replace the originals with zero-copy
/// row-slice views.
fn concat_standard_linears(
    linears: &[&Linear],
) -> Result<Option<(LinearProj, MxArray, Option<MxArray>)>> {
    if linears.len() < 2 || linears.iter().any(|l| l.is_quantized()) {
        return Ok(None);
    }
    let weights: Vec<MxArray> = linears.iter().map(|l| l.get_weight()).collect();
    let w0_dtype = weights[0].dtype()?;
    let w0_shape = weights[0].shape()?;
    if w0_shape.len() != 2 {
        return Ok(None);
    }
    let k = w0_shape[1];
    for w in &weights[1..] {
        let s = w.shape()?;
        if w.dtype()? != w0_dtype || s.len() != 2 || s[1] != k {
            return Ok(None);
        }
    }
    let biases_opt: Vec<Option<MxArray>> = linears.iter().map(|l| l.get_bias()).collect();
    let any_bias = biases_opt.iter().any(Option::is_some);
    let all_bias = biases_opt.iter().all(Option::is_some);
    if any_bias && !all_bias {
        return Ok(None);
    }
    let merged_b = if all_bias {
        let biases: Vec<MxArray> = biases_opt.into_iter().map(Option::unwrap).collect();
        let b0_dtype = biases[0].dtype()?;
        for (b, w) in biases.iter().zip(weights.iter()) {
            let bs = b.shape()?;
            if b.dtype()? != b0_dtype || bs.len() != 1 || bs[0] != w.shape_at(0)? {
                return Ok(None);
            }
        }
        let b_refs: Vec<&MxArray> = biases.iter().collect();
        let combined_b = MxArray::concatenate_many(b_refs, Some(0))?;
        Some(combined_b)
    } else {
        None
    };

    let w_refs: Vec<&MxArray> = weights.iter().collect();
    let merged_w = MxArray::concatenate_many(w_refs, Some(0))?;
    if let Some(ref b) = merged_b {
        MxArray::eval_arrays(&[&merged_w, b])?;
    } else {
        merged_w.eval();
    }
    let merged = LinearProj::Standard(Linear::from_weights(&merged_w, merged_b.as_ref())?);
    Ok(Some((merged, merged_w, merged_b)))
}

fn slice_standard_linear(
    weight: &MxArray,
    bias: Option<&MxArray>,
    start: i64,
    end: i64,
) -> Result<LinearProj> {
    let w = weight.slice_axis(0, start, end)?;
    let b = bias.map(|b| b.slice_axis(0, start, end)).transpose()?;
    Ok(LinearProj::Standard(Linear::from_weights(&w, b.as_ref())?))
}

/// Qwen3-MoE attention block (dense-or-quantized projections + optional Q/K RMSNorm + RoPE).
pub struct Qwen3MoeAttention {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) q_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub q_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) k_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub k_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) v_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub v_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) o_proj: LinearProj,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub o_proj: LinearProj,
    /// Optional 3-way row-merged `Q|K|V` projection (`[q_dim + 2*kv_dim, H]`),
    /// installed by [`Self::finalize_qkv_proj`]. Originals become zero-copy
    /// row-slice views over this buffer (zero extra resident weight RAM).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) qkv_proj: Option<LinearProj>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub qkv_proj: Option<LinearProj>,
    /// Optional 2-way row-merged `Q|K` projection (`[q_dim + kv_dim, H]`),
    /// installed by [`Self::finalize_qkv_proj`] when `v_proj` is
    /// format-incompatible with `q_proj`/`k_proj` (e.g. mixed-quant GGUF where
    /// `v_proj` is upgraded to Q6_K while `q_proj`/`k_proj` share Q4_K).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) qk_proj: Option<LinearProj>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub qk_proj: Option<LinearProj>,
    /// Optional 2-way row-merged `K|V` projection (`[2*kv_dim, H]`), installed
    /// by [`Self::finalize_qkv_proj`] when `q_proj` is format-incompatible with
    /// `k_proj`/`v_proj` (e.g. mixed-quant GGUF where `q_proj` is Q5_K and
    /// `k_proj`/`v_proj` are Q4_K).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) kv_proj: Option<LinearProj>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub kv_proj: Option<LinearProj>,
    pub(crate) q_norm: Option<RMSNorm>,
    pub(crate) k_norm: Option<RMSNorm>,
    rope: RoPE,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f64,
}

impl Qwen3MoeAttention {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rms_norm_eps: f64,
        rope_theta: f64,
        yarn: Option<Qwen3MoeYarnScaling>,
        attention_bias: bool,
        use_qk_norm: bool,
    ) -> Result<Self> {
        let h = hidden_size as u32;
        let q_dim = (num_heads * head_dim) as u32;
        let kv_dim = (num_kv_heads * head_dim) as u32;

        let q_proj = LinearProj::Standard(Linear::new(h, q_dim, Some(attention_bias))?);
        let k_proj = LinearProj::Standard(Linear::new(h, kv_dim, Some(attention_bias))?);
        let v_proj = LinearProj::Standard(Linear::new(h, kv_dim, Some(attention_bias))?);
        let o_proj = LinearProj::Standard(Linear::new(q_dim, h, Some(attention_bias))?);

        let (q_norm, k_norm) = if use_qk_norm {
            (
                Some(RMSNorm::new(head_dim as u32, Some(rms_norm_eps))?),
                Some(RMSNorm::new(head_dim as u32, Some(rms_norm_eps))?),
            )
        } else {
            (None, None)
        };
        let rope = build_rope(head_dim, rope_theta, yarn)?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            qkv_proj: None,
            qk_proj: None,
            kv_proj: None,
            q_norm,
            k_norm,
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    /// Construct directly from loaded projections and optional Q/K norms
    /// without allocating throwaway random weight graphs.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_loaded(
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        q_norm: Option<RMSNorm>,
        k_norm: Option<RMSNorm>,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rope_theta: f64,
        yarn: Option<Qwen3MoeYarnScaling>,
    ) -> Result<Self> {
        Self::from_loaded_inner(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            yarn,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_loaded(
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        q_norm: Option<RMSNorm>,
        k_norm: Option<RMSNorm>,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rope_theta: f64,
        yarn: Option<Qwen3MoeYarnScaling>,
    ) -> Result<Self> {
        Self::from_loaded_inner(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            yarn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_loaded_inner(
        q_proj: LinearProj,
        k_proj: LinearProj,
        v_proj: LinearProj,
        o_proj: LinearProj,
        q_norm: Option<RMSNorm>,
        k_norm: Option<RMSNorm>,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rope_theta: f64,
        yarn: Option<Qwen3MoeYarnScaling>,
    ) -> Result<Self> {
        let rope = build_rope(head_dim, rope_theta, yarn)?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            qkv_proj: None,
            qk_proj: None,
            kv_proj: None,
            q_norm,
            k_norm,
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    /// Merge `q_proj + k_proj + v_proj` into one `qkv_proj`, falling back to
    /// 2-way `q_proj + k_proj` into `qk_proj` (e.g. mixed-quant GGUF where
    /// `v_proj` is Q6_K while `q_proj`/`k_proj` are Q4_K), and then to 2-way
    /// `k_proj + v_proj` into `kv_proj` (e.g. `q_proj` Q5_K and
    /// `k_proj`/`v_proj` Q4_K). Replaces the merged source projections with
    /// zero-copy row-slice views so zero extra resident weight memory is
    /// retained. Idempotent.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn finalize_qkv_proj(&mut self) -> Result<()> {
        self.finalize_qkv_proj_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn finalize_qkv_proj(&mut self) -> Result<()> {
        self.finalize_qkv_proj_inner()
    }

    fn finalize_qkv_proj_inner(&mut self) -> Result<()> {
        if self.qkv_proj.is_some() || self.qk_proj.is_some() || self.kv_proj.is_some() {
            return Ok(());
        }
        if self.q_proj.has_settled_cuda_host_storage()
            || self.k_proj.has_settled_cuda_host_storage()
            || self.v_proj.has_settled_cuda_host_storage()
        {
            return Ok(());
        }
        let expected_q = i64::from(self.num_heads * self.head_dim);
        let expected_kv = i64::from(self.num_kv_heads * self.head_dim);
        let q_rows = self.q_proj.packed_out_features()?;
        let k_rows = self.k_proj.packed_out_features()?;
        let v_rows = self.v_proj.packed_out_features()?;
        if q_rows != expected_q || k_rows != expected_kv || v_rows != expected_kv {
            return Ok(());
        }

        // 1. Try 3-way Q|K|V merge (dense Standard or compatible Quantized),
        //    reusing an intermediate quantized Q|K merge as the 2-way Q|K
        //    fallback when `v_proj` is incompatible so we never double-concat.
        if let (LinearProj::Standard(ql), LinearProj::Standard(kl), LinearProj::Standard(vl)) =
            (&self.q_proj, &self.k_proj, &self.v_proj)
            && let Some((merged, w, b)) = concat_standard_linears(&[ql, kl, vl])?
        {
            self.q_proj = slice_standard_linear(&w, b.as_ref(), 0, q_rows)?;
            self.k_proj = slice_standard_linear(&w, b.as_ref(), q_rows, q_rows + k_rows)?;
            self.v_proj =
                slice_standard_linear(&w, b.as_ref(), q_rows + k_rows, q_rows + k_rows + v_rows)?;
            self.qkv_proj = Some(merged);
            return Ok(());
        }
        if kquant_tile_aligned(&self.q_proj, &[q_rows, k_rows])
            && let Some(qk) = self.q_proj.concat_rows(&self.k_proj)?
        {
            let q_key = self.q_proj.amax_key().map(str::to_owned);
            let k_key = self.k_proj.amax_key().map(str::to_owned);
            if kquant_tile_aligned(&qk, &[v_rows])
                && let Some(qkv) = qk.concat_rows(&self.v_proj)?
            {
                let v_key = self.v_proj.amax_key().map(str::to_owned);
                self.q_proj = qkv.slice_rows(0, q_rows)?.with_amax_key(q_key);
                self.k_proj = qkv
                    .slice_rows(q_rows, q_rows + k_rows)?
                    .with_amax_key(k_key);
                self.v_proj = qkv
                    .slice_rows(q_rows + k_rows, q_rows + k_rows + v_rows)?
                    .with_amax_key(v_key);
                self.qkv_proj = Some(qkv);
                return Ok(());
            }
            self.q_proj = qk.slice_rows(0, q_rows)?.with_amax_key(q_key);
            self.k_proj = qk.slice_rows(q_rows, q_rows + k_rows)?.with_amax_key(k_key);
            self.qk_proj = Some(qk);
            return Ok(());
        }

        // 2. Fallback: 2-way Q|K merge (dense Standard; quantized handled above).
        if let (LinearProj::Standard(ql), LinearProj::Standard(kl)) = (&self.q_proj, &self.k_proj)
            && let Some((merged, w, b)) = concat_standard_linears(&[ql, kl])?
        {
            self.q_proj = slice_standard_linear(&w, b.as_ref(), 0, q_rows)?;
            self.k_proj = slice_standard_linear(&w, b.as_ref(), q_rows, q_rows + k_rows)?;
            self.qk_proj = Some(merged);
            return Ok(());
        }

        // 3. Fallback: 2-way K|V merge.
        if let (LinearProj::Standard(kl), LinearProj::Standard(vl)) = (&self.k_proj, &self.v_proj)
            && let Some((merged, w, b)) = concat_standard_linears(&[kl, vl])?
        {
            self.k_proj = slice_standard_linear(&w, b.as_ref(), 0, k_rows)?;
            self.v_proj = slice_standard_linear(&w, b.as_ref(), k_rows, k_rows + v_rows)?;
            self.kv_proj = Some(merged);
            return Ok(());
        }
        if kquant_tile_aligned(&self.k_proj, &[k_rows, v_rows])
            && let Some(kv) = self.k_proj.concat_rows(&self.v_proj)?
        {
            let k_key = self.k_proj.amax_key().map(str::to_owned);
            let v_key = self.v_proj.amax_key().map(str::to_owned);
            self.k_proj = kv.slice_rows(0, k_rows)?.with_amax_key(k_key);
            self.v_proj = kv.slice_rows(k_rows, k_rows + v_rows)?.with_amax_key(v_key);
            self.kv_proj = Some(kv);
        }
        Ok(())
    }

    /// Whether `o_proj` on `rows` rows takes the Tiled64 store-residual
    /// epilogue GEMM.
    pub(crate) fn o_proj_store_route(&self, rows: i64) -> Result<bool> {
        self.o_proj
            .store_epilogue_route(rows, i64::from(self.num_heads * self.head_dim))
    }

    fn paged_core<'a>(
        &'a self,
        prebuilt_rope_offset: Option<&'a MxArray>,
    ) -> PagedAttentionCore<'a> {
        PagedAttentionCore {
            q_proj: &self.q_proj,
            k_proj: &self.k_proj,
            v_proj: &self.v_proj,
            o_proj: &self.o_proj,
            fused_qkv: self.qkv_proj.as_ref(),
            fused_qk: self.qk_proj.as_ref(),
            fused_kv: self.kv_proj.as_ref(),
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
            qk_norm: self.q_norm.as_ref().zip(self.k_norm.as_ref()),
            rope: Some(&self.rope),
            prebuilt_rope_offset,
            kv_io_dtype: None,
            decode_route_hint: PagedDecodeRouteHint::ForceD128,
            cache_hit_prefill: CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa,
            family: "qwen3_moe",
        }
    }

    /// Flat forward: `x: [B, T, hidden_size]` -> `[B, T, hidden_size]`.
    #[allow(dead_code)]
    pub fn forward(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
    ) -> Result<MxArray> {
        self.paged_core(None).forward_flat(x, mask, cache)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn q_proj_amax_key(&self) -> Option<&str> {
        self.q_proj.amax_key()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn k_proj_amax_key(&self) -> Option<&str> {
        self.k_proj.amax_key()
    }

    /// Flat forward with optional `o_proj` store-residual epilogue, optional
    /// INT8-activation NAX prefill, and optional prebuilt `[1]` RoPE offset.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_options(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        residual: Option<MixerResidual<'_>>,
        int8_prefill: bool,
        prebuilt_rope_offset: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_with_options_inner(
            x,
            mask,
            cache,
            residual,
            int8_prefill,
            prebuilt_rope_offset,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_options(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        residual: Option<MixerResidual<'_>>,
        int8_prefill: bool,
        prebuilt_rope_offset: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_with_options_inner(
            x,
            mask,
            cache,
            residual,
            int8_prefill,
            prebuilt_rope_offset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_options_inner(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        residual: Option<MixerResidual<'_>>,
        int8_prefill: bool,
        prebuilt_rope_offset: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.paged_core(prebuilt_rope_offset)
            .forward_flat_with_options(x, mask, cache, residual, int8_prefill)
    }

    /// Single-sequence paged forward driven by [`PagedKVCacheAdapter`].
    #[allow(dead_code)]
    pub fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
    ) -> Result<MxArray> {
        self.paged_core(None).forward_paged(
            x,
            adapter,
            attn_layer_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            None,
        )
    }

    /// Single-sequence paged forward with optional `o_proj` store-residual
    /// epilogue, optional INT8-activation NAX prefill, and optional prebuilt
    /// `[1]` RoPE offset.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_with_options(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        residual: Option<MixerResidual<'_>>,
        int8_prefill: bool,
        prebuilt_rope_offset: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.paged_core(prebuilt_rope_offset)
            .forward_paged_with_options(
                x,
                adapter,
                attn_layer_idx,
                first_logical_position,
                cached_prefix_len,
                is_prefill,
                None,
                residual,
                int8_prefill,
            )
    }

    /// Batched paged decode: `[N, 1, hidden]` rows, per-row RoPE offsets.
    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        self.paged_core(None).forward_paged_batched(
            x,
            adapter,
            attn_layer_idx,
            rows,
            &BatchedDecodeLabels {
                type_name: "Qwen3MoeAttention",
                family: "Qwen3Moe",
            },
        )
    }
}
