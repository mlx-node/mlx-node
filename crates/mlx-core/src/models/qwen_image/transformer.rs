//! Qwen-Image 2D Dual-Stream MMDiT Transformer (`QwenImageTransformer2DModel`).
//!
//! Implements the 60-block 20.4B double-stream diffusion transformer shared by:
//! - `Qwen-Image-2512` (text-to-image, `zero_cond_t = false`)
//! - `Qwen-Image-Edit-2511` (multi-image editing, `zero_cond_t = true` for reference tokens)
//! - LightX2V Lightning 4-step / 8-step LoRAs via dynamic [`LoraLinear`] attachment
//!
//! Weights load via [`crate::utils::gguf_import::read_gguf_tensors_consuming`] with
//! parallel aligned window reads, GPU K-quant / affine repacking straight into
//! device memory, batched dtype/bias finalization, and backend-aware K-quant tiling
//! (`Tiled64` on CUDA and Metal NAX; `RowMajor` on non-NAX Apple Silicon so
//! `portable_kquant_matmul` fires on large image-token GEMMs).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use tracing::info;

use crate::accelerator::{HostGpuBackend, caps, cuda_ops_available};
use crate::array::{DType, MxArray, clear_cache, scaled_dot_product_attention};
use crate::cold_tier::ShardIdentity;
use crate::models::quant_dispatch::{kquant_mode_tiled_enabled, kquant_tileable};
use crate::models::quantized_linear::{
    DEFAULT_QUANT_MODE, KQuantLayout, MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE, MXFP8_BITS,
    MXFP8_GROUP_SIZE, MXFP8_MODE, NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, PerLayerMode,
    QuantizedLinear, try_build_kquant_quantized_linear,
};
use crate::nn::{Activations, Linear, RMSNorm, layer_norm_no_affine};
use crate::utils::gguf::{
    GgufFile, GgufTensorInfo, GgufTensorType, parse_gguf_reader, source_file_identity_digest,
    symmetric_zero_point,
};
use crate::utils::gguf_gpu::CudaDeviceBudget;
use crate::utils::gguf_import::{
    ImportProbe, ReadConfig, RepackBackend, read_gguf_tensors_consuming,
};
use crate::utils::gguf_plan::{ImportPlan, OutputRole};
use crate::utils::gguf_read::{PageCacheMode, open_file};
use crate::utils::gguf_source::{GgufFileHandle, GgufFileIdentity, check_tensor_bounds};

use super::config::QwenImageTransformerConfig;
use super::lora::{LoraCollection, LoraLinear, LoraWeights};
use super::rope::{QwenEmbedRope, QwenRopeEmbeddings, apply_qwen_rope_5d};

/// Epsilon for RMSNorm (`txt_norm`, `norm_q`, `norm_k`, `norm_added_q`, `norm_added_k`)
/// and elementwise-affine-free LayerNorm (`img_norm1/2`, `txt_norm1/2`, `norm_out`).
const NORM_EPS: f32 = 1e-6;
const NORM_EPS_F64: f64 = 1e-6;

/// RoPE base frequency used by Qwen-Image.
const ROPE_THETA: f64 = 10000.0;

/// Timestep sinusoidal embedding dimensionality (matches `Timesteps(num_channels=256)`).
const TIMESTEP_EMBED_DIM: usize = 256;

/// Timestep scaling factor applied to `sigma in [0.0, 1.0]` inside `QwenTimestepProjEmbeddings`.
const TIMESTEP_SCALE: f64 = 1000.0;

/// Sinusoidal frequency period (`max_period = 10000`).
const TIMESTEP_MAX_PERIOD: f64 = 10000.0;

/// Sentinel tensor present in Qwen-Image-Edit-2511 GGUF files to indicate `zero_cond_t = true`.
const ZERO_COND_T_SENTINEL: &str = "__index_timestep_zero__";

/// Asynchronously flush `(img, txt)` every N transformer blocks so the CPU graph builder
/// stays ahead of the GPU without stalling across 60 layers of a 20.4B DiT.
const EVAL_BLOCK_INTERVAL: usize = 6;

/// Maximum lazy output bytes per batched eval chunk during GGUF finalization (512 MiB).
const LOAD_EVAL_BATCH_BYTES: usize = 512 << 20;

/// Promoted CUDA byte threshold before clearing MLX's host buffer cache during GGUF load (256 MiB).
const CUDA_PROMOTE_FLUSH_BYTES: usize = 256 << 20;

/// Six AdaLN modulation vectors `(shift1, scale1 + 1, gate1, shift2, scale2 + 1, gate2)`
/// unpacked from a `[1, 6 * inner_dim]` modulation projection, each shaped `[1, 1, inner_dim]`.
///
/// Pre-adding `1.0` to `scale1` / `scale2` avoids 240 scalar-add graph nodes per forward pass.
#[derive(Clone)]
struct Mod6Params {
    shift1: MxArray,
    scale1_plus_1: MxArray,
    gate1: MxArray,
    shift2: MxArray,
    scale2_plus_1: MxArray,
    gate2: MxArray,
}

fn split_mod6(mod_params: &MxArray, inner_dim: i64) -> Result<Mod6Params> {
    let chunks = mod_params.split(6, Some(-1))?;
    if chunks.len() != 6 {
        return Err(Error::from_reason(format!(
            "Expected 6 AdaLN modulation chunks, got {}",
            chunks.len()
        )));
    }
    let batch = mod_params.shape_at(0)?;
    let target_shape = [batch, 1, inner_dim];
    Ok(Mod6Params {
        shift1: chunks[0].reshape(&target_shape)?,
        scale1_plus_1: chunks[1].reshape(&target_shape)?.add_scalar(1.0)?,
        gate1: chunks[2].reshape(&target_shape)?,
        shift2: chunks[3].reshape(&target_shape)?,
        scale2_plus_1: chunks[4].reshape(&target_shape)?.add_scalar(1.0)?,
        gate2: chunks[5].reshape(&target_shape)?,
    })
}

/// Cached `t = 0.0` image AdaLN modulation parameters (`Mod6Params`) for all blocks,
/// keyed by the compute `DType` in which they were materialized.
///
/// In `Qwen-Image-Edit-2511` (`zero_cond_t = true`), conditioning image tokens always
/// use `t = 0.0`, which depends only on the weights and attached LoRA. Caching the
/// 60 × 6 × 3072 vectors (~2.2 MiB in BF16) eliminates 3.4B weight reads per pass.
struct ImgMod0Cache {
    dtype: DType,
    mods: Vec<Mod6Params>,
}

/// Precomputed per-denoising-step tensors shared across both conditional and unconditional
/// (CFG) passes of [`QwenImageTransformer::forward_prepared`].
///
/// Computing `img_in`, timestep embeddings, all 60 blocks' AdaLN modulations (`txt_mod`
/// and `img_mod` for `t`), and `norm_out` scale/shift once per step eliminates 50% of all
/// `M = 1` AdaLN weight reads (~6.8B weights/step) during CFG inference.
pub struct StepSharedContext {
    img_in_hidden: MxArray,
    #[allow(dead_code)]
    temb_t_silu: MxArray,
    block_txt_mods: Vec<Mod6Params>,
    block_img_mods_t: Vec<Mod6Params>,
    norm_out_scale_plus_1: MxArray,
    norm_out_shift: MxArray,
    batch: i64,
    s_img: i64,
    compute_dtype: DType,
}

/// Apply standard AdaLN modulation: `normed * scale_plus_1 + shift`.
#[inline]
fn modulate_stream(normed: &MxArray, shift: &MxArray, scale_plus_1: &MxArray) -> Result<MxArray> {
    normed.mul(scale_plus_1)?.add(shift)
}

/// Apply AdaLN modulation to the image stream, optionally modulating conditioning tokens
/// `[target_len..total_len]` with `t = 0` parameters (`zero_cond_t` for Edit-2511).
fn modulate_img(
    normed: &MxArray,
    shift_t: &MxArray,
    scale_t_plus_1: &MxArray,
    mod_0: Option<(&MxArray, &MxArray)>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    if let Some((shift_0, scale_0_plus_1)) = mod_0 {
        let target = normed.slice_axis(1, 0, target_len)?;
        let cond = normed.slice_axis(1, target_len, total_len)?;
        let target_mod = modulate_stream(&target, shift_t, scale_t_plus_1)?;
        let cond_mod = modulate_stream(&cond, shift_0, scale_0_plus_1)?;
        MxArray::concatenate(&target_mod, &cond_mod, 1)
    } else {
        modulate_stream(normed, shift_t, scale_t_plus_1)
    }
}

/// Apply AdaLN residual gating to the image stream, optionally gating conditioning tokens
/// `[target_len..total_len]` with `t = 0` gate (`zero_cond_t` for Edit-2511).
fn gate_img(
    delta: &MxArray,
    gate_t: &MxArray,
    gate_0: Option<&MxArray>,
    target_len: i64,
    total_len: i64,
) -> Result<MxArray> {
    if let Some(g0) = gate_0 {
        let target = delta.slice_axis(1, 0, target_len)?.mul(gate_t)?;
        let cond = delta.slice_axis(1, target_len, total_len)?.mul(g0)?;
        MxArray::concatenate(&target, &cond, 1)
    } else {
        delta.mul(gate_t)
    }
}

/// Compute raw 256-dim sinusoidal timestep embedding in FP32 matching `diffusers`
/// `Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)`.
///
/// `t_scalar` is `sigma` in `[0.0, 1.0]` (i.e. `timestep / 1000.0`).
/// First 128 elements are `cos(emb_i)`, next 128 elements are `sin(emb_i)`.
fn sinusoidal_timestep_embedding_f32(t_scalar: f32) -> [f32; TIMESTEP_EMBED_DIM] {
    const HALF: usize = TIMESTEP_EMBED_DIM / 2;
    let scaled_t = TIMESTEP_SCALE * f64::from(t_scalar);
    let neg_log_max_period = -TIMESTEP_MAX_PERIOD.ln();

    let mut emb = [0.0_f32; TIMESTEP_EMBED_DIM];
    for i in 0..HALF {
        let freq = (neg_log_max_period * (i as f64) / (HALF as f64)).exp();
        let angle = scaled_t * freq;
        emb[i] = angle.cos() as f32;
        emb[HALF + i] = angle.sin() as f32;
    }
    emb
}

/// Single double-stream MMDiT block (`QwenImageTransformerBlock`).
///
/// Processes parallel image and text token streams with separate AdaLN modulations,
/// joint dual-stream attention over `[txt, img]` with per-head QK RMSNorm + 3D RoPE,
/// and separate GELU-tanh feed-forward MLPs.
pub struct QwenImageTransformerBlock {
    num_heads: i64,
    head_dim: i64,
    // AdaLN-Zero modulations (`3072 -> 18432`)
    img_mod: LoraLinear,
    txt_mod: LoraLinear,
    // Image stream attention projections + QK RMSNorm
    to_q: LoraLinear,
    to_k: LoraLinear,
    to_v: LoraLinear,
    to_out: LoraLinear,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    // Text stream attention projections + QK RMSNorm
    add_q_proj: LoraLinear,
    add_k_proj: LoraLinear,
    add_v_proj: LoraLinear,
    to_add_out: LoraLinear,
    norm_added_q: RMSNorm,
    norm_added_k: RMSNorm,
    // Image and text GELU-tanh MLPs (`3072 -> 12288 -> 3072`)
    img_mlp_fc1: LoraLinear,
    img_mlp_fc2: LoraLinear,
    txt_mlp_fc1: LoraLinear,
    txt_mlp_fc2: LoraLinear,
}

impl QwenImageTransformerBlock {
    /// Forward pass taking raw timestep embeddings `(temb_t, temb_0)` before `SiLU`.
    pub fn forward(
        &self,
        img: &MxArray,
        txt: &MxArray,
        temb_t: &MxArray,
        temb_0: Option<&MxArray>,
        rope: &QwenRopeEmbeddings,
        target_img_tokens: usize,
    ) -> Result<(MxArray, MxArray)> {
        let batch = img.shape_at(0)?;
        let s_img = img.shape_at(1)?;
        let s_txt = txt.shape_at(1)?;
        let inner_dim = self.num_heads * self.head_dim;
        let target_len = target_img_tokens as i64;
        let use_zero_cond = temb_0.is_some() && target_len > 0 && target_len < s_img;

        let temb_t_silu = Activations::silu(temb_t)?;
        let txt_mod = split_mod6(&self.txt_mod.forward(&temb_t_silu)?, inner_dim)?;
        let img_mod_t = split_mod6(&self.img_mod.forward(&temb_t_silu)?, inner_dim)?;
        let img_mod_0 = if let Some(t0) = temb_0.filter(|_| use_zero_cond) {
            let temb_0_silu = Activations::silu(t0)?;
            Some(split_mod6(&self.img_mod.forward(&temb_0_silu)?, inner_dim)?)
        } else {
            None
        };

        self.forward_with_mods(
            img,
            txt,
            &txt_mod,
            &img_mod_t,
            img_mod_0.as_ref(),
            rope,
            batch,
            s_img,
            s_txt,
            target_len,
        )
    }

    /// Forward pass using precomputed AdaLN modulation vectors (`txt_mod`, `img_mod_t`,
    /// and optional cached `img_mod_0` for Edit-2511 conditioning tokens).
    #[allow(clippy::too_many_arguments)]
    fn forward_with_mods(
        &self,
        img: &MxArray,
        txt: &MxArray,
        txt_mod: &Mod6Params,
        img_mod_t: &Mod6Params,
        img_mod_0: Option<&Mod6Params>,
        rope: &QwenRopeEmbeddings,
        batch: i64,
        s_img: i64,
        s_txt: i64,
        target_len: i64,
    ) -> Result<(MxArray, MxArray)> {
        let inner_dim = self.num_heads * self.head_dim;
        let active_mod_0 = img_mod_0.filter(|_| target_len > 0 && target_len < s_img);

        // 1. Pre-attention LayerNorm (no affine) + AdaLN modulation
        let img_n1 = layer_norm_no_affine(img, NORM_EPS)?;
        let img_m1 = modulate_img(
            &img_n1,
            &img_mod_t.shift1,
            &img_mod_t.scale1_plus_1,
            active_mod_0.map(|m| (&m.shift1, &m.scale1_plus_1)),
            target_len,
            s_img,
        )?;
        let txt_n1 = layer_norm_no_affine(txt, NORM_EPS)?;
        let txt_m1 = modulate_stream(&txt_n1, &txt_mod.shift1, &txt_mod.scale1_plus_1)?;

        // 2. Joint Dual-Stream Attention (concat order: [txt, img])
        let img_q =
            self.to_q
                .forward(&img_m1)?
                .reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
        let img_k =
            self.to_k
                .forward(&img_m1)?
                .reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
        let img_v =
            self.to_v
                .forward(&img_m1)?
                .reshape(&[batch, s_img, self.num_heads, self.head_dim])?;
        let img_q = self.norm_q.forward(&img_q)?;
        let img_k = self.norm_k.forward(&img_k)?;
        let img_q = apply_qwen_rope_5d(
            &img_q,
            &rope.img_cos_5d,
            &rope.img_sin_5d,
            batch,
            s_img,
            self.num_heads,
            self.head_dim,
        )?;
        let img_k = apply_qwen_rope_5d(
            &img_k,
            &rope.img_cos_5d,
            &rope.img_sin_5d,
            batch,
            s_img,
            self.num_heads,
            self.head_dim,
        )?;

        let txt_q = self.add_q_proj.forward(&txt_m1)?.reshape(&[
            batch,
            s_txt,
            self.num_heads,
            self.head_dim,
        ])?;
        let txt_k = self.add_k_proj.forward(&txt_m1)?.reshape(&[
            batch,
            s_txt,
            self.num_heads,
            self.head_dim,
        ])?;
        let txt_v = self.add_v_proj.forward(&txt_m1)?.reshape(&[
            batch,
            s_txt,
            self.num_heads,
            self.head_dim,
        ])?;
        let txt_q = self.norm_added_q.forward(&txt_q)?;
        let txt_k = self.norm_added_k.forward(&txt_k)?;
        let txt_q = apply_qwen_rope_5d(
            &txt_q,
            &rope.txt_cos_5d,
            &rope.txt_sin_5d,
            batch,
            s_txt,
            self.num_heads,
            self.head_dim,
        )?;
        let txt_k = apply_qwen_rope_5d(
            &txt_k,
            &rope.txt_cos_5d,
            &rope.txt_sin_5d,
            batch,
            s_txt,
            self.num_heads,
            self.head_dim,
        )?;

        // Concatenate [txt, img] along sequence axis 1, then transpose [B, S, H, D] -> [B, H, S, D].
        let q = MxArray::concatenate(&txt_q, &img_q, 1)?.transpose(Some(&[0, 2, 1, 3]))?;
        let k = MxArray::concatenate(&txt_k, &img_k, 1)?.transpose(Some(&[0, 2, 1, 3]))?;
        let v = MxArray::concatenate(&txt_v, &img_v, 1)?.transpose(Some(&[0, 2, 1, 3]))?;

        let attn_scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn_out = scaled_dot_product_attention(&q, &k, &v, attn_scale, None)?;
        let s_total = s_txt + s_img;
        let attn_out = attn_out
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[batch, s_total, inner_dim])?;

        // Split joint attention output back into text [:S_txt] and image [S_txt:].
        let txt_attn = attn_out.slice_axis(1, 0, s_txt)?;
        let img_attn = attn_out.slice_axis(1, s_txt, s_total)?;

        let img_attn = self.to_out.forward(&img_attn)?;
        let txt_attn = self.to_add_out.forward(&txt_attn)?;

        // 3. Attention residual connection with AdaLN gate1
        let img_gated = gate_img(
            &img_attn,
            &img_mod_t.gate1,
            active_mod_0.map(|m| &m.gate1),
            target_len,
            s_img,
        )?;
        let img = img.add(&img_gated)?;
        let txt = txt.add(&txt_attn.mul(&txt_mod.gate1)?)?;

        // 4. Pre-MLP LayerNorm (no affine) + AdaLN modulation
        let img_n2 = layer_norm_no_affine(&img, NORM_EPS)?;
        let img_m2 = modulate_img(
            &img_n2,
            &img_mod_t.shift2,
            &img_mod_t.scale2_plus_1,
            active_mod_0.map(|m| (&m.shift2, &m.scale2_plus_1)),
            target_len,
            s_img,
        )?;
        let txt_n2 = layer_norm_no_affine(&txt, NORM_EPS)?;
        let txt_m2 = modulate_stream(&txt_n2, &txt_mod.shift2, &txt_mod.scale2_plus_1)?;

        // 5. Feed-forward MLPs (GELU tanh approximation)
        let img_mlp = self
            .img_mlp_fc2
            .forward(&Activations::gelu(&self.img_mlp_fc1.forward(&img_m2)?)?)?;
        let txt_mlp = self
            .txt_mlp_fc2
            .forward(&Activations::gelu(&self.txt_mlp_fc1.forward(&txt_m2)?)?)?;

        // 6. MLP residual connection with AdaLN gate2
        let img_mlp_gated = gate_img(
            &img_mlp,
            &img_mod_t.gate2,
            active_mod_0.map(|m| &m.gate2),
            target_len,
            s_img,
        )?;
        let img = img.add(&img_mlp_gated)?;
        let txt = txt.add(&txt_mlp.mul(&txt_mod.gate2)?)?;

        Ok((img, txt))
    }

    /// Attach matching LoRA adapters for block `block_idx` from `lora`, returning the count attached.
    fn apply_lora(&mut self, block_idx: usize, lora: &LoraCollection) -> usize {
        let prefix = format!("transformer_blocks.{block_idx}");
        let targets: [(&str, &mut LoraLinear); 14] = [
            ("img_mod.1", &mut self.img_mod),
            ("txt_mod.1", &mut self.txt_mod),
            ("attn.to_q", &mut self.to_q),
            ("attn.to_k", &mut self.to_k),
            ("attn.to_v", &mut self.to_v),
            ("attn.to_out.0", &mut self.to_out),
            ("attn.add_q_proj", &mut self.add_q_proj),
            ("attn.add_k_proj", &mut self.add_k_proj),
            ("attn.add_v_proj", &mut self.add_v_proj),
            ("attn.to_add_out", &mut self.to_add_out),
            ("img_mlp.net.0.proj", &mut self.img_mlp_fc1),
            ("img_mlp.net.2", &mut self.img_mlp_fc2),
            ("txt_mlp.net.0.proj", &mut self.txt_mlp_fc1),
            ("txt_mlp.net.2", &mut self.txt_mlp_fc2),
        ];

        let mut attached = 0usize;
        for (suffix, layer) in targets {
            let key = format!("{prefix}.{suffix}");
            if let Some(weights) = lora.get(&key) {
                layer.attach_lora(weights.clone());
                attached += 1;
            }
        }
        attached
    }

    /// Clear all LoRA adapters attached to this block.
    fn clear_lora(&mut self) {
        self.img_mod.clear_lora();
        self.txt_mod.clear_lora();
        self.to_q.clear_lora();
        self.to_k.clear_lora();
        self.to_v.clear_lora();
        self.to_out.clear_lora();
        self.add_q_proj.clear_lora();
        self.add_k_proj.clear_lora();
        self.add_v_proj.clear_lora();
        self.to_add_out.clear_lora();
        self.img_mlp_fc1.clear_lora();
        self.img_mlp_fc2.clear_lora();
        self.txt_mlp_fc1.clear_lora();
        self.txt_mlp_fc2.clear_lora();
    }

    /// Snapshot the currently attached `Option<LoraWeights>` for all 14 projections
    /// in this block (O(1) `MxArray` handle clones).
    fn snapshot_lora(&self) -> [Option<LoraWeights>; 14] {
        [
            self.img_mod.lora().cloned(),
            self.txt_mod.lora().cloned(),
            self.to_q.lora().cloned(),
            self.to_k.lora().cloned(),
            self.to_v.lora().cloned(),
            self.to_out.lora().cloned(),
            self.add_q_proj.lora().cloned(),
            self.add_k_proj.lora().cloned(),
            self.add_v_proj.lora().cloned(),
            self.to_add_out.lora().cloned(),
            self.img_mlp_fc1.lora().cloned(),
            self.img_mlp_fc2.lora().cloned(),
            self.txt_mlp_fc1.lora().cloned(),
            self.txt_mlp_fc2.lora().cloned(),
        ]
    }

    /// Restore previously snapshotted `Option<LoraWeights>` onto all 14 projections.
    fn restore_lora(&mut self, snapshot: [Option<LoraWeights>; 14]) {
        let [
            img_mod,
            txt_mod,
            to_q,
            to_k,
            to_v,
            to_out,
            add_q_proj,
            add_k_proj,
            add_v_proj,
            to_add_out,
            img_mlp_fc1,
            img_mlp_fc2,
            txt_mlp_fc1,
            txt_mlp_fc2,
        ] = snapshot;
        let pairs: [(&mut LoraLinear, Option<LoraWeights>); 14] = [
            (&mut self.img_mod, img_mod),
            (&mut self.txt_mod, txt_mod),
            (&mut self.to_q, to_q),
            (&mut self.to_k, to_k),
            (&mut self.to_v, to_v),
            (&mut self.to_out, to_out),
            (&mut self.add_q_proj, add_q_proj),
            (&mut self.add_k_proj, add_k_proj),
            (&mut self.add_v_proj, add_v_proj),
            (&mut self.to_add_out, to_add_out),
            (&mut self.img_mlp_fc1, img_mlp_fc1),
            (&mut self.img_mlp_fc2, img_mlp_fc2),
            (&mut self.txt_mlp_fc1, txt_mlp_fc1),
            (&mut self.txt_mlp_fc2, txt_mlp_fc2),
        ];
        for (layer, adapter) in pairs {
            match adapter {
                Some(weights) => layer.attach_lora(weights),
                None => layer.clear_lora(),
            }
        }
    }
}

/// Top-level 60-block Dual-Stream MMDiT transformer (`QwenImageTransformer2DModel`).
pub struct QwenImageTransformer {
    config: QwenImageTransformerConfig,
    img_in: LoraLinear,
    txt_norm: RMSNorm,
    txt_in: LoraLinear,
    time_linear_1: LoraLinear,
    time_linear_2: LoraLinear,
    pos_embed: QwenEmbedRope,
    blocks: Vec<QwenImageTransformerBlock>,
    norm_out_linear: LoraLinear,
    proj_out: LoraLinear,
    /// Cached `t = 0.0` `img_mod` parameters across all blocks when `config.zero_cond_t == true`.
    img_mod_0_cache: Option<ImgMod0Cache>,
}

impl QwenImageTransformer {
    /// Borrow the transformer configuration.
    pub fn config(&self) -> &QwenImageTransformerConfig {
        &self.config
    }

    /// Number of loaded MMDiT transformer blocks.
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow the 3D multi-axis RoPE generator.
    pub fn pos_embed(&self) -> &QwenEmbedRope {
        &self.pos_embed
    }

    /// Precompute 3D multi-axis RoPE tables for `img_shapes` and `txt_seq_len`.
    pub fn compute_rope(
        &self,
        img_shapes: &[(usize, usize, usize)],
        txt_seq_len: usize,
    ) -> Result<QwenRopeEmbeddings> {
        self.pos_embed.forward(img_shapes, txt_seq_len)
    }

    /// Compute timestep conditioning embedding `[1, inner_dim]` from `t_scalar = sigma in [0.0, 1.0]`.
    pub fn embed_timestep(&self, t_scalar: f32, compute_dtype: DType) -> Result<MxArray> {
        let sin_cos = sinusoidal_timestep_embedding_f32(t_scalar);
        let emb_f32 = MxArray::from_float32(&sin_cos, &[1, TIMESTEP_EMBED_DIM as i64])?;
        let emb = if compute_dtype == DType::Float32 {
            emb_f32
        } else {
            emb_f32.astype(compute_dtype)?
        };
        let h = self.time_linear_1.forward(&emb)?;
        let h = Activations::silu(&h)?;
        self.time_linear_2.forward(&h)
    }

    /// Build and materialize the cached `t = 0.0` image AdaLN modulation table for all blocks
    /// in a single batched `eval_arrays_with_context`.
    fn build_img_mod_0_cache(&self, compute_dtype: DType) -> Result<ImgMod0Cache> {
        let inner_dim = i64::from(self.config.inner_dim());
        let temb_0 = self.embed_timestep(0.0, compute_dtype)?;
        let temb_0_silu = Activations::silu(&temb_0)?;

        let mut mods = Vec::with_capacity(self.blocks.len());
        let mut to_eval: Vec<MxArray> = Vec::with_capacity(self.blocks.len() * 6);
        for block in &self.blocks {
            let raw_0 = block.img_mod.forward(&temb_0_silu)?;
            let mod6 = split_mod6(&raw_0, inner_dim)?;
            to_eval.push(mod6.shift1.clone());
            to_eval.push(mod6.scale1_plus_1.clone());
            to_eval.push(mod6.gate1.clone());
            to_eval.push(mod6.shift2.clone());
            to_eval.push(mod6.scale2_plus_1.clone());
            to_eval.push(mod6.gate2.clone());
            mods.push(mod6);
        }

        let refs: Vec<&MxArray> = to_eval.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "qwen_image_img_mod_0_cache")?;

        Ok(ImgMod0Cache {
            dtype: compute_dtype,
            mods,
        })
    }

    /// Project Qwen2.5-VL prompt embeddings through `txt_norm` + `txt_in` ONCE before the
    /// denoising step loop (`[B, S_txt, joint_attention_dim] -> [B, S_txt, inner_dim]`).
    pub fn prepare_text(&self, encoder_hidden_states: &MxArray) -> Result<MxArray> {
        let txt_shape = encoder_hidden_states.shape()?;
        if txt_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: encoder_hidden_states must be 3D [B, S_txt, C_txt], got {:?}",
                txt_shape.as_ref()
            )));
        }
        let (_b_txt, s_txt, c_txt) = (txt_shape[0], txt_shape[1], txt_shape[2]);
        if s_txt <= 0 {
            return Err(Error::from_reason(
                "QwenImageTransformer: encoder_hidden_states must have non-zero sequence length",
            ));
        }
        if c_txt != i64::from(self.config.joint_attention_dim) {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: encoder_hidden_states dim {c_txt} != config.joint_attention_dim {}",
                self.config.joint_attention_dim
            )));
        }
        let txt_normed = self.txt_norm.forward(encoder_hidden_states)?;
        self.txt_in.forward(&txt_normed)
    }

    /// Precompute all step-level tensors (`img_in`, timestep embedding, all 60 blocks'
    /// AdaLN `txt_mod` & `img_mod(t)` projections, and `norm_out` scale/shift) ONCE per
    /// denoising step so they can be shared across both conditional and unconditional (CFG)
    /// calls to [`Self::forward_prepared`].
    pub fn prepare_step_context(
        &self,
        hidden_states: &MxArray,
        timestep_sigma: f32,
    ) -> Result<StepSharedContext> {
        let img_shape = hidden_states.shape()?;
        if img_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: hidden_states must be 3D [B, S_img, C], got {:?}",
                img_shape.as_ref()
            )));
        }
        let (batch, s_img, c_in) = (img_shape[0], img_shape[1], img_shape[2]);
        if s_img <= 0 {
            return Err(Error::from_reason(
                "QwenImageTransformer: hidden_states must have non-zero sequence length",
            ));
        }
        if c_in != i64::from(self.config.in_channels) {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: hidden_states channel dim {c_in} != config.in_channels {}",
                self.config.in_channels
            )));
        }

        let compute_dtype = hidden_states.dtype()?;
        let inner_dim = i64::from(self.config.inner_dim());

        let img_in_hidden = self.img_in.forward(hidden_states)?;
        let temb_t = self.embed_timestep(timestep_sigma, compute_dtype)?;
        let temb_t_silu = Activations::silu(&temb_t)?;

        let mut block_txt_mods = Vec::with_capacity(self.blocks.len());
        let mut block_img_mods_t = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let txt_mod_raw = block.txt_mod.forward(&temb_t_silu)?;
            block_txt_mods.push(split_mod6(&txt_mod_raw, inner_dim)?);
            let img_mod_t_raw = block.img_mod.forward(&temb_t_silu)?;
            block_img_mods_t.push(split_mod6(&img_mod_t_raw, inner_dim)?);
        }

        // CRITICAL: in `norm_out`, `scale` is the FIRST half (0..inner_dim) and `shift` is
        // the SECOND half (inner_dim..2*inner_dim).
        let norm_out_params = self.norm_out_linear.forward(&temb_t_silu)?;
        let norm_out_chunks = norm_out_params.split(2, Some(-1))?;
        if norm_out_chunks.len() != 2 {
            return Err(Error::from_reason(format!(
                "Expected 2 norm_out modulation chunks, got {}",
                norm_out_chunks.len()
            )));
        }
        let norm_out_scale_plus_1 = norm_out_chunks[0]
            .reshape(&[1, 1, inner_dim])?
            .add_scalar(1.0)?;
        let norm_out_shift = norm_out_chunks[1].reshape(&[1, 1, inner_dim])?;

        Ok(StepSharedContext {
            img_in_hidden,
            temb_t_silu,
            block_txt_mods,
            block_img_mods_t,
            norm_out_scale_plus_1,
            norm_out_shift,
            batch,
            s_img,
            compute_dtype,
        })
    }

    /// Run the 60-block Dual-Stream MMDiT backbone and output head using precomputed
    /// `step_ctx` ([`Self::prepare_step_context`]), pre-projected text embeddings
    /// `txt_projected` ([`Self::prepare_text`]), and precomputed 3D RoPE tables `rope`
    /// ([`Self::compute_rope`]).
    pub fn forward_prepared(
        &self,
        step_ctx: &StepSharedContext,
        txt_projected: &MxArray,
        rope: &QwenRopeEmbeddings,
        target_img_tokens: usize,
    ) -> Result<MxArray> {
        let inner_dim = i64::from(self.config.inner_dim());
        let s_img = step_ctx.s_img;
        if target_img_tokens == 0 || target_img_tokens > s_img as usize {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: target_img_tokens {target_img_tokens} out of range 1..={s_img}"
            )));
        }

        let txt_shape = txt_projected.shape()?;
        if txt_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: txt_projected must be 3D [B, S_txt, inner_dim], got {:?}",
                txt_shape.as_ref()
            )));
        }
        let (b_txt, s_txt, c_txt) = (txt_shape[0], txt_shape[1], txt_shape[2]);
        if b_txt != step_ctx.batch {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: batch mismatch between hidden_states ({}) and txt_projected ({b_txt})",
                step_ctx.batch
            )));
        }
        if s_txt <= 0 {
            return Err(Error::from_reason(
                "QwenImageTransformer: txt_projected must have non-zero sequence length",
            ));
        }
        if c_txt != inner_dim {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: txt_projected dim {c_txt} != inner_dim {inner_dim}"
            )));
        }
        if rope.img_cos.shape_at(1)? != s_img {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: rope.img_cos seq_len {} != hidden_states seq_len {s_img}",
                rope.img_cos.shape_at(1)?
            )));
        }
        if rope.txt_cos.shape_at(1)? != s_txt {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: rope.txt_cos seq_len {} != txt_projected seq_len {s_txt}",
                rope.txt_cos.shape_at(1)?
            )));
        }

        let use_zero_cond_t = self.config.zero_cond_t && target_img_tokens < s_img as usize;
        let fallback_img_mod_0: Option<Vec<Mod6Params>> = if use_zero_cond_t
            && !self.img_mod_0_cache.as_ref().is_some_and(|cache| {
                cache.dtype == step_ctx.compute_dtype && cache.mods.len() == self.blocks.len()
            }) {
            let temb_0 = self.embed_timestep(0.0, step_ctx.compute_dtype)?;
            let temb_0_silu = Activations::silu(&temb_0)?;
            let mut mods = Vec::with_capacity(self.blocks.len());
            for block in &self.blocks {
                let raw_0 = block.img_mod.forward(&temb_0_silu)?;
                mods.push(split_mod6(&raw_0, inner_dim)?);
            }
            Some(mods)
        } else {
            None
        };
        let img_mod_0_slice: Option<&[Mod6Params]> = if use_zero_cond_t {
            if let Some(ref mods) = fallback_img_mod_0 {
                Some(mods.as_slice())
            } else {
                self.img_mod_0_cache.as_ref().map(|c| c.mods.as_slice())
            }
        } else {
            None
        };

        let mut img = step_ctx.img_in_hidden.clone();
        let mut txt = if txt_projected.dtype()? == step_ctx.compute_dtype {
            txt_projected.clone()
        } else {
            txt_projected.astype(step_ctx.compute_dtype)?
        };
        let target_len = target_img_tokens as i64;

        for (i, block) in self.blocks.iter().enumerate() {
            let (next_img, next_txt) = block.forward_with_mods(
                &img,
                &txt,
                &step_ctx.block_txt_mods[i],
                &step_ctx.block_img_mods_t[i],
                img_mod_0_slice.map(|s| &s[i]),
                rope,
                step_ctx.batch,
                s_img,
                s_txt,
                target_len,
            )?;
            img = next_img;
            txt = next_txt;

            if (i + 1) % EVAL_BLOCK_INTERVAL == 0 && (i + 1) < self.blocks.len() {
                MxArray::async_eval_arrays_with_context(
                    &[&img, &txt],
                    "qwen_image_transformer_block",
                )?;
            }
        }

        // Output head (`AdaLayerNormContinuous` + `proj_out`)
        let img_normed = layer_norm_no_affine(&img, NORM_EPS)?;
        let img_modulated = img_normed
            .mul(&step_ctx.norm_out_scale_plus_1)?
            .add(&step_ctx.norm_out_shift)?;
        self.proj_out.forward(&img_modulated)
    }

    /// Run a single denoising velocity prediction through the 60-block Dual-Stream MMDiT.
    ///
    /// # Arguments
    /// * `hidden_states` - Patchified noisy latent tokens `[B, S_img_total, in_channels]` (BF16).
    ///   For Edit-2511 with reference images, target image tokens occupy `[:target_img_tokens]`
    ///   followed by reference image tokens `[target_img_tokens:]`.
    /// * `encoder_hidden_states` - Qwen2.5-VL prompt embeddings `[B, S_txt, joint_attention_dim]` (BF16).
    /// * `timestep_sigma` - Diffusion sigma in `[0.0, 1.0]` (`timestep / 1000.0`).
    /// * `img_shapes` - Per-image `(frames, height_patches, width_patches)` tuples;
    ///   `img_shapes[0]` is the target image being denoised.
    pub fn forward(
        &self,
        hidden_states: &MxArray,
        encoder_hidden_states: &MxArray,
        timestep_sigma: f32,
        img_shapes: &[(usize, usize, usize)],
    ) -> Result<MxArray> {
        if img_shapes.is_empty() {
            return Err(Error::from_reason(
                "QwenImageTransformer::forward requires at least one entry in img_shapes",
            ));
        }

        let target_img_tokens = img_shapes[0]
            .0
            .checked_mul(img_shapes[0].1)
            .and_then(|fh| fh.checked_mul(img_shapes[0].2))
            .ok_or_else(|| {
                Error::from_reason("QwenImageTransformer: target_img_tokens overflow")
            })?;
        if target_img_tokens == 0 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: target img_shapes[0] {:?} has zero tokens",
                img_shapes[0]
            )));
        }

        let expected_img_tokens: usize = img_shapes
            .iter()
            .try_fold(0usize, |acc, &(f, h, w)| {
                f.checked_mul(h)
                    .and_then(|fh| fh.checked_mul(w))
                    .and_then(|n| acc.checked_add(n))
            })
            .ok_or_else(|| {
                Error::from_reason("QwenImageTransformer: total image token count overflow")
            })?;

        let step_ctx = self.prepare_step_context(hidden_states, timestep_sigma)?;
        if step_ctx.s_img as usize != expected_img_tokens {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: hidden_states seq_len {} does not match img_shapes total tokens {expected_img_tokens}",
                step_ctx.s_img
            )));
        }

        let txt_shape = encoder_hidden_states.shape()?;
        if txt_shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: encoder_hidden_states must be 3D [B, S_txt, C_txt], got {:?}",
                txt_shape.as_ref()
            )));
        }
        let (b_txt, s_txt) = (txt_shape[0], txt_shape[1]);
        if b_txt != step_ctx.batch {
            return Err(Error::from_reason(format!(
                "QwenImageTransformer: batch mismatch between hidden_states ({}) and encoder_hidden_states ({b_txt})",
                step_ctx.batch
            )));
        }

        let enc_owned;
        let enc_in = if encoder_hidden_states.dtype()? == step_ctx.compute_dtype {
            encoder_hidden_states
        } else {
            enc_owned = encoder_hidden_states.astype(step_ctx.compute_dtype)?;
            &enc_owned
        };

        let txt_projected = self.prepare_text(enc_in)?;
        let rope = self.compute_rope(img_shapes, s_txt as usize)?;
        self.forward_prepared(&step_ctx, &txt_projected, &rope, target_img_tokens)
    }

    /// Detach LoRA adapters from every linear layer without rebuilding `img_mod_0_cache`.
    fn clear_lora_layers(&mut self) {
        self.img_in.clear_lora();
        self.txt_in.clear_lora();
        self.time_linear_1.clear_lora();
        self.time_linear_2.clear_lora();
        self.norm_out_linear.clear_lora();
        self.proj_out.clear_lora();
        for block in &mut self.blocks {
            block.clear_lora();
        }
    }

    /// Validate and attach LoRA adapters to every matching layer without touching `img_mod_0_cache`.
    fn apply_lora_layers(&mut self, lora: &LoraCollection) -> Result<usize> {
        let validated = validate_lora_collection(&self.config, lora)?;
        self.clear_lora_layers();

        let mut attached = 0usize;
        let top_level: [(&str, &mut LoraLinear); 6] = [
            ("img_in", &mut self.img_in),
            ("txt_in", &mut self.txt_in),
            (
                "time_text_embed.timestep_embedder.linear_1",
                &mut self.time_linear_1,
            ),
            (
                "time_text_embed.timestep_embedder.linear_2",
                &mut self.time_linear_2,
            ),
            ("norm_out.linear", &mut self.norm_out_linear),
            ("proj_out", &mut self.proj_out),
        ];
        for (key, layer) in top_level {
            if let Some(weights) = lora.get(key) {
                layer.attach_lora(weights.clone());
                attached += 1;
            }
        }

        for (i, block) in self.blocks.iter_mut().enumerate() {
            attached += block.apply_lora(i, lora);
        }

        if attached == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "No LoRA adapters matched QwenImageTransformer ({} available in collection)",
                    lora.len()
                ),
            ));
        }
        debug_assert_eq!(attached, validated);
        Ok(attached)
    }

    /// Snapshot every layer's currently attached `Option<LoraWeights>` (O(1) handle clones).
    fn snapshot_lora_layers(&self) -> ([Option<LoraWeights>; 6], Vec<[Option<LoraWeights>; 14]>) {
        let top = [
            self.img_in.lora().cloned(),
            self.txt_in.lora().cloned(),
            self.time_linear_1.lora().cloned(),
            self.time_linear_2.lora().cloned(),
            self.norm_out_linear.lora().cloned(),
            self.proj_out.lora().cloned(),
        ];
        let blocks = self.blocks.iter().map(|b| b.snapshot_lora()).collect();
        (top, blocks)
    }

    /// Restore a previously snapshotted set of per-layer `Option<LoraWeights>`.
    fn restore_lora_layers(
        &mut self,
        snapshot: ([Option<LoraWeights>; 6], Vec<[Option<LoraWeights>; 14]>),
    ) {
        let (
            [
                img_in,
                txt_in,
                time_linear_1,
                time_linear_2,
                norm_out_linear,
                proj_out,
            ],
            block_snapshots,
        ) = snapshot;
        let top: [(&mut LoraLinear, Option<LoraWeights>); 6] = [
            (&mut self.img_in, img_in),
            (&mut self.txt_in, txt_in),
            (&mut self.time_linear_1, time_linear_1),
            (&mut self.time_linear_2, time_linear_2),
            (&mut self.norm_out_linear, norm_out_linear),
            (&mut self.proj_out, proj_out),
        ];
        for (layer, adapter) in top {
            match adapter {
                Some(weights) => layer.attach_lora(weights),
                None => layer.clear_lora(),
            }
        }
        for (block, snap) in self.blocks.iter_mut().zip(block_snapshots) {
            block.restore_lora(snap);
        }
    }

    /// Attach all matching LoRA adapters from `lora` across the transformer, replacing any
    /// previously attached LoRA and refreshing the cached `img_mod_0` table if active.
    ///
    /// Validates every matching adapter's `(out_features, in_features)` dimensions against
    /// `self.config` and is atomic on failure: if validation, layer attachment, or rebuilding
    /// `img_mod_0_cache` returns an error, the previous layer adapters and `img_mod_0_cache`
    /// are restored untouched before returning `Err`.
    ///
    /// Returns the number of linear projections that received an adapter (e.g. `720` for
    /// LightX2V Lightning 4-step / 8-step LoRAs).
    pub fn apply_lora(&mut self, lora: &LoraCollection) -> Result<usize> {
        validate_lora_collection(&self.config, lora)?;

        let prev_cache_dtype = self.img_mod_0_cache.as_ref().map(|c| c.dtype);
        let prev_lora = self.snapshot_lora_layers();

        let attached = match self.apply_lora_layers(lora) {
            Ok(attached) => attached,
            Err(err) => {
                self.restore_lora_layers(prev_lora);
                return Err(err);
            }
        };

        if self.config.zero_cond_t {
            if let Some(dtype) = prev_cache_dtype {
                match self.build_img_mod_0_cache(dtype) {
                    Ok(new_cache) => self.img_mod_0_cache = Some(new_cache),
                    Err(err) => {
                        self.restore_lora_layers(prev_lora);
                        return Err(err);
                    }
                }
            } else {
                self.img_mod_0_cache = None;
            }
        }

        info!(
            "Attached {attached} LoRA adapters to QwenImageTransformer ({} available in collection)",
            lora.len()
        );
        Ok(attached)
    }

    /// Detach all active LoRA adapters from every linear projection in the transformer
    /// and refresh the cached `img_mod_0` table if active.
    pub fn clear_lora(&mut self) {
        self.clear_lora_layers();
        if self.config.zero_cond_t
            && let Some(prev) = self.img_mod_0_cache.take()
        {
            self.img_mod_0_cache = self.build_img_mod_0_cache(prev.dtype).ok();
        }
    }

    /// Load a `QwenImageTransformer` directly from a `.gguf` checkpoint file.
    ///
    /// Supports mixed-precision Unsloth / llama.cpp GGUFs containing `Q5_K`, `Q6_K`, `Q8_0`,
    /// `Q4_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `BF16`, `F16`, `F32`, and other MLX-supported
    /// GGUF quantization formats. Automatically enables `config.zero_cond_t = true` when the
    /// `__index_timestep_zero__` sentinel tensor is present (Qwen-Image-Edit-2511).
    pub fn from_gguf<P: AsRef<Path>>(
        gguf_path: P,
        config: Option<QwenImageTransformerConfig>,
    ) -> Result<Self> {
        Self::from_gguf_with_lora(gguf_path.as_ref(), config, None)
    }

    /// Load a `QwenImageTransformer` from a `.gguf` checkpoint file and attach an optional
    /// [`LoraCollection`] before computing the cached `img_mod_0` (`t = 0.0`) table.
    ///
    /// Opens the GGUF file once via `gguf_read::open_file`, parses its header and validates
    /// tensor bounds against that exact open handle, then reads all tensors from the same
    /// handle (no reopen TOCTOU window).
    pub(crate) fn from_gguf_with_lora(
        gguf_path: &Path,
        config: Option<QwenImageTransformerConfig>,
        lora: Option<&LoraCollection>,
    ) -> Result<Self> {
        let file = open_file(gguf_path).map_err(|e| {
            Error::from_reason(format!(
                "Failed to open Qwen-Image GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        let meta = file.metadata().map_err(|e| {
            Error::from_reason(format!(
                "Failed to stat Qwen-Image GGUF {}: {e}",
                gguf_path.display()
            ))
        })?;
        let file_len = meta.len();
        let mut gguf = parse_gguf_reader(BufReader::with_capacity(64 * 1024, &file))?;

        // Detect `zero_cond_t` from the 0-dim `__index_timestep_zero__` sentinel tensor
        // BEFORE filtering out empty sentinel descriptors.
        let has_zero_cond_t = gguf.tensors.iter().any(|t| t.name == ZERO_COND_T_SENTINEL);

        let mut cfg = config.unwrap_or_else(|| {
            let mut default_cfg = QwenImageTransformerConfig::default();
            if let Some(inferred_layers) = infer_num_layers_from_gguf(&gguf) {
                default_cfg.num_layers = inferred_layers;
            }
            default_cfg
        });
        if has_zero_cond_t {
            cfg.zero_cond_t = true;
        }

        // Validate optional LoRA up front before reading 14–17 GB of transformer weights.
        if let Some(lora_collection) = lora {
            validate_lora_collection(&cfg, lora_collection)?;
        }

        let compute_dtype = DType::BFloat16;

        // Filter out zero-element sentinel tensors (e.g. `__index_timestep_zero__`) so
        // `read_gguf_tensors_consuming` only plans non-empty tensor bands.
        gguf.tensors.retain(|t| !t.is_empty_sentinel());
        gguf.tensor_count = gguf.tensors.len() as u64;
        check_tensor_bounds(&gguf, file_len, gguf_path)?;

        // Plan backend-optimal K-quant Tiled64 layout:
        // - CUDA (6 native K-quant modes) & Metal NAX (M5+): Tiled64
        // - Non-NAX Apple Silicon (M1–M4) & CPU: RowMajor (`portable_kquant_matmul` 64x64x32 MMA)
        let mut tiled_gguf_names = BTreeSet::new();
        for t in &gguf.tensors {
            if t.name.ends_with(".weight")
                && let Some(mode) = gguf_kquant_per_layer_mode(t.tensor_type)
                && should_tile_kquant_for_dit(mode)
            {
                let shape = t.mlx_shape();
                if shape.len() == 2 && kquant_tileable(shape[0], shape[1]) {
                    tiled_gguf_names.insert(t.name.clone());
                }
            }
        }

        let handle = GgufFileHandle {
            path: gguf_path.to_path_buf(),
            file,
            header: Arc::new(gguf),
            len: file_len,
            stat: ShardIdentity::from_metadata(&meta),
            identity: GgufFileIdentity {
                path: gguf_path.to_path_buf(),
                source_identity: source_file_identity_digest(gguf_path, &meta),
                header_digest: [0u8; 32],
            },
        };

        let plan = ImportPlan {
            role: OutputRole::Primary,
            import_k_quants: true,
            native_qwen35_layout: false,
            prism: false,
            tie_word_embeddings: false,
            preserve_dtype_keys: HashSet::new(),
            tiled_gguf_names,
            tiled_prefixes: BTreeSet::new(),
            config: None,
            clef_head_config: None,
            asset_copies: Vec::new(),
            strict_asset_copies: false,
            muse_secondary: false,
            ple_shard: None,
            stop_token_ids: Vec::new(),
        };

        let page_cache_mode = PageCacheMode::from_env()?;
        let budget = CudaDeviceBudget::for_current_device();

        info!(
            "Loading QwenImageTransformer from {} ({} tensors, {} layers, zero_cond_t={}, tiled_kquants={})",
            gguf_path.display(),
            handle.header.tensors.len(),
            cfg.num_layers,
            cfg.zero_cond_t,
            plan.tiled_gguf_names.len()
        );

        let raw = read_gguf_tensors_consuming(
            &handle.file,
            &handle,
            &plan,
            RepackBackend::Auto,
            page_cache_mode,
            &ReadConfig::default(),
            &ImportProbe::default(),
            None,
            &budget,
        )?;
        let mut raw_map = raw.map;

        info!(
            "Read QwenImageTransformer GGUF in {:.2}s (gpu_tensors={}, cpu_tensors={}, read_secs={:.2}s)",
            raw.stats.preload_secs,
            raw.stats.gpu_tensors,
            raw.stats.cpu_tensors,
            raw.stats.read_secs
        );

        // Batch-prepare all dense F32/F16 -> BF16 casts and symmetric affine (`Q8_0`/`Q4_0`/`Q5_0`)
        // `-zero_point * scales` bias derivations lazily, then evaluate everything in one batched
        // GPU submission instead of ~1,087 individual syncs.
        let header = &handle.header;
        for t in &header.tensors {
            if matches!(
                t.tensor_type,
                GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32
            ) {
                if let Some(arr) = raw_map.get(&t.name)
                    && arr.dtype()? != compute_dtype
                {
                    let cast = arr.astype(compute_dtype)?;
                    raw_map.insert(t.name.clone(), cast);
                }
            } else if t.tensor_type.is_mlx_affine_quantized()
                && let Some(zp) = symmetric_zero_point(t.tensor_type)
            {
                let prefix = t.name.strip_suffix(".weight").unwrap_or(&t.name);
                let biases_key = format!("{prefix}.biases");
                if !raw_map.contains_key(&biases_key)
                    && let Some(scales) = raw_map.get(&format!("{prefix}.scales"))
                {
                    let s_dtype = scales.dtype()?;
                    let derived = scales
                        .astype(DType::Float32)?
                        .mul_scalar(-f64::from(zp))?
                        .astype(s_dtype)?;
                    raw_map.insert(biases_key, derived);
                }
            }
        }

        eval_lazy_batched(&raw_map, "qwen_image_gguf_finalize")?;

        // On CUDA, promote any remaining settled pinned-host arrays (e.g. already-BF16 dense
        // weights/biases/norms from `Route::Dense` that did not require a GPU cast) into
        // CUDA device memory so zero weights stay stuck in host-pinned storage.
        if cuda_ops_available() {
            budget.refresh_from_free();
            let mut promoted_bytes = 0usize;
            for arr in raw_map.values_mut() {
                if !promote_array_with_budget(arr, &mut promoted_bytes, &budget)? {
                    break;
                }
            }
        }

        let tensor_map: HashMap<&str, &GgufTensorInfo> = header
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();

        // Top-level input & conditioning projections
        let img_in =
            take_gguf_lora_linear(&mut raw_map, &tensor_map, &plan.tiled_gguf_names, "img_in")?;
        let txt_norm = take_gguf_rmsnorm(&mut raw_map, "txt_norm.weight", NORM_EPS_F64)?;
        let txt_in =
            take_gguf_lora_linear(&mut raw_map, &tensor_map, &plan.tiled_gguf_names, "txt_in")?;
        let time_linear_1 = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "time_text_embed.timestep_embedder.linear_1",
        )?;
        let time_linear_2 = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "time_text_embed.timestep_embedder.linear_2",
        )?;

        // 60 double-stream MMDiT blocks
        let num_heads = i64::from(cfg.num_attention_heads);
        let head_dim = i64::from(cfg.attention_head_dim);
        let mut blocks = Vec::with_capacity(cfg.num_layers);

        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            let block = QwenImageTransformerBlock {
                num_heads,
                head_dim,
                img_mod: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.img_mod.1"),
                )?,
                txt_mod: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.txt_mod.1"),
                )?,
                to_q: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_q"),
                )?,
                to_k: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_k"),
                )?,
                to_v: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_v"),
                )?,
                to_out: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_out.0"),
                )?,
                norm_q: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_q.weight"),
                    NORM_EPS_F64,
                )?,
                norm_k: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_k.weight"),
                    NORM_EPS_F64,
                )?,
                add_q_proj: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.add_q_proj"),
                )?,
                add_k_proj: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.add_k_proj"),
                )?,
                add_v_proj: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.add_v_proj"),
                )?,
                to_add_out: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.attn.to_add_out"),
                )?,
                norm_added_q: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_added_q.weight"),
                    NORM_EPS_F64,
                )?,
                norm_added_k: take_gguf_rmsnorm(
                    &mut raw_map,
                    &format!("{p}.attn.norm_added_k.weight"),
                    NORM_EPS_F64,
                )?,
                img_mlp_fc1: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.img_mlp.net.0.proj"),
                )?,
                img_mlp_fc2: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.img_mlp.net.2"),
                )?,
                txt_mlp_fc1: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.txt_mlp.net.0.proj"),
                )?,
                txt_mlp_fc2: take_gguf_lora_linear(
                    &mut raw_map,
                    &tensor_map,
                    &plan.tiled_gguf_names,
                    &format!("{p}.txt_mlp.net.2"),
                )?,
            };
            blocks.push(block);
        }

        // Output head
        let norm_out_linear = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "norm_out.linear",
        )?;
        let proj_out = take_gguf_lora_linear(
            &mut raw_map,
            &tensor_map,
            &plan.tiled_gguf_names,
            "proj_out",
        )?;

        drop(raw_map);
        clear_cache();

        let pos_embed = QwenEmbedRope::new(ROPE_THETA, cfg.axes_dims_rope, true);

        let mut model = Self {
            config: cfg,
            img_in,
            txt_norm,
            txt_in,
            time_linear_1,
            time_linear_2,
            pos_embed,
            blocks,
            norm_out_linear,
            proj_out,
            img_mod_0_cache: None,
        };

        if let Some(lora_collection) = lora {
            let attached = model.apply_lora_layers(lora_collection)?;
            info!(
                "Attached {attached} LoRA adapters during QwenImageTransformer load ({} available)",
                lora_collection.len()
            );
        }

        if model.config.zero_cond_t {
            model.img_mod_0_cache = Some(model.build_img_mod_0_cache(compute_dtype)?);
        }

        Ok(model)
    }
}

// ── LoRA Target Introspection & Validation ──────────────────────────────────

/// Return the map of every LoRA-attachable linear projection name in [`QwenImageTransformer`]
/// to its expected `(out_features, in_features)` weight shape.
pub fn known_lora_target_dims(config: &QwenImageTransformerConfig) -> HashMap<String, (i64, i64)> {
    let inner = i64::from(config.inner_dim());
    let in_ch = i64::from(config.in_channels);
    let out_ch = i64::from(config.out_channels)
        * i64::from(config.patch_size)
        * i64::from(config.patch_size);
    let txt_dim = i64::from(config.joint_attention_dim);
    let mlp_hidden = inner * 4;

    let mut dims = HashMap::with_capacity(6 + config.num_layers * 14);
    dims.insert("img_in".to_string(), (inner, in_ch));
    dims.insert("txt_in".to_string(), (inner, txt_dim));
    dims.insert(
        "time_text_embed.timestep_embedder.linear_1".to_string(),
        (inner, TIMESTEP_EMBED_DIM as i64),
    );
    dims.insert(
        "time_text_embed.timestep_embedder.linear_2".to_string(),
        (inner, inner),
    );
    dims.insert("norm_out.linear".to_string(), (inner * 2, inner));
    dims.insert("proj_out".to_string(), (out_ch, inner));

    for i in 0..config.num_layers {
        let p = format!("transformer_blocks.{i}");
        dims.insert(format!("{p}.img_mod.1"), (inner * 6, inner));
        dims.insert(format!("{p}.txt_mod.1"), (inner * 6, inner));
        dims.insert(format!("{p}.attn.to_q"), (inner, inner));
        dims.insert(format!("{p}.attn.to_k"), (inner, inner));
        dims.insert(format!("{p}.attn.to_v"), (inner, inner));
        dims.insert(format!("{p}.attn.to_out.0"), (inner, inner));
        dims.insert(format!("{p}.attn.add_q_proj"), (inner, inner));
        dims.insert(format!("{p}.attn.add_k_proj"), (inner, inner));
        dims.insert(format!("{p}.attn.add_v_proj"), (inner, inner));
        dims.insert(format!("{p}.attn.to_add_out"), (inner, inner));
        dims.insert(format!("{p}.img_mlp.net.0.proj"), (mlp_hidden, inner));
        dims.insert(format!("{p}.img_mlp.net.2"), (inner, mlp_hidden));
        dims.insert(format!("{p}.txt_mlp.net.0.proj"), (mlp_hidden, inner));
        dims.insert(format!("{p}.txt_mlp.net.2"), (inner, mlp_hidden));
    }

    dims
}

/// Validate a [`LoraCollection`] against a [`QwenImageTransformerConfig`].
///
/// Checks that:
/// - Every adapter has valid 2D `down` `[rank, in_features]` and `up` `[out_features, rank]`
///   matrices with matching positive `rank`.
/// - Every adapter targets a known transformer projection (unknown/misspelled keys are rejected).
/// - Every adapter has exact `(out_features, in_features)` dimensions matching the transformer
///   configuration (`up.shape[0] == out_features` and `down.shape[1] == in_features`).
/// - At least one adapter matches a known projection in the transformer (`matched > 0`).
pub fn validate_lora_collection(
    config: &QwenImageTransformerConfig,
    lora: &LoraCollection,
) -> Result<usize> {
    if lora.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "LoRA collection contains no adapters",
        ));
    }

    let target_dims = known_lora_target_dims(config);
    let mut matched = 0usize;
    let mut unknown_keys: Vec<&str> = Vec::new();

    for (key, weights) in &lora.adapters {
        let down_shape = weights.down.shape()?;
        let up_shape = weights.up.shape()?;
        if down_shape.len() != 2 || up_shape.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "LoRA adapter '{key}' expects 2D down/up matrices, got down={:?}, up={:?}",
                    down_shape.as_ref(),
                    up_shape.as_ref()
                ),
            ));
        }
        if down_shape[0] <= 0 || down_shape[0] != up_shape[1] {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "LoRA adapter '{key}' has invalid rank: down={:?}, up={:?}",
                    down_shape.as_ref(),
                    up_shape.as_ref()
                ),
            ));
        }

        if let Some(&(expected_out, expected_in)) = target_dims.get(key) {
            if up_shape[0] != expected_out || down_shape[1] != expected_in {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "LoRA adapter '{key}' shape mismatch: expected out={expected_out}, in={expected_in}, got up={:?}, down={:?}",
                        up_shape.as_ref(),
                        down_shape.as_ref()
                    ),
                ));
            }
            matched += 1;
        } else {
            unknown_keys.push(key.as_str());
        }
    }

    if !unknown_keys.is_empty() {
        unknown_keys.sort_unstable();
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "LoRA collection contains {} unknown projection(s) not present in QwenImageTransformer (first unknown: '{}')",
                unknown_keys.len(),
                unknown_keys[0]
            ),
        ));
    }

    if matched == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "LoRA collection matched 0 projections in QwenImageTransformer ({} adapters present)",
                lora.len()
            ),
        ));
    }

    Ok(matched)
}

// ── GGUF Parallel Loader Helpers ────────────────────────────────────────────

/// Infer `num_layers` by scanning `transformer_blocks.<idx>.*` names in the GGUF header.
pub(crate) fn infer_num_layers_from_gguf(gguf: &GgufFile) -> Option<usize> {
    let mut max_idx: Option<usize> = None;
    for tensor in &gguf.tensors {
        if let Some(rest) = tensor.name.strip_prefix("transformer_blocks.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_idx = Some(max_idx.map_or(idx, |m| m.max(idx)));
        }
    }
    max_idx.map(|m| m + 1)
}

/// Map a ggml K/IQ tensor type to its corresponding MLX [`PerLayerMode`].
fn gguf_kquant_per_layer_mode(ty: GgufTensorType) -> Option<PerLayerMode> {
    match ty {
        GgufTensorType::Q2K => Some(PerLayerMode::Q2K),
        GgufTensorType::Q3K => Some(PerLayerMode::Q3K),
        GgufTensorType::Q4K => Some(PerLayerMode::Q4K),
        GgufTensorType::Q5K => Some(PerLayerMode::Q5K),
        GgufTensorType::Q6K => Some(PerLayerMode::Q6K),
        GgufTensorType::IQ4NL => Some(PerLayerMode::IQ4NL),
        GgufTensorType::IQ4XS => Some(PerLayerMode::IQ4XS),
        GgufTensorType::IQ3S => Some(PerLayerMode::IQ3S),
        GgufTensorType::IQ2XXS => Some(PerLayerMode::IQ2XXS),
        GgufTensorType::IQ2XS => Some(PerLayerMode::IQ2XS),
        GgufTensorType::IQ2S => Some(PerLayerMode::IQ2S),
        GgufTensorType::IQ3XXS => Some(PerLayerMode::IQ3XXS),
        GgufTensorType::IQ1S => Some(PerLayerMode::IQ1S),
        GgufTensorType::IQ1M => Some(PerLayerMode::IQ1M),
        _ => None,
    }
}

/// Whether a 2-D K-quant linear weight in Qwen-Image DiT should be repacked to `Tiled64`.
///
/// - On CUDA: tiles the 6 native K-quant modes (`q3k`, `q4k`, `q5k`, `q6k`, `iq4nl`, `iq4xs`)
///   backed by CUDA Tensor-Core `Tiled64` kernels.
/// - On Metal NAX (M5+): tiles all K-quant modes for the NAX `Tiled64` kernels.
/// - On non-NAX Apple Silicon (M1–M4) and CPU: keeps `RowMajor` so `portable_kquant_matmul`
///   (64×64×32 16-bit MMA) fires for image-token GEMMs (`M = 1024..8192`).
#[inline]
fn should_tile_kquant_for_dit(mode: PerLayerMode) -> bool {
    let c = caps();
    match c.host_gpu {
        HostGpuBackend::Cuda => kquant_mode_tiled_enabled(mode),
        HostGpuBackend::Metal => c.metal_nax,
        HostGpuBackend::None => false,
    }
}

/// Evaluate all unevaluated arrays in `map` in bounded batches (`<= 512 MiB` output per batch).
fn eval_lazy_batched(map: &HashMap<String, MxArray>, context: &str) -> Result<()> {
    let mut batch: Vec<&MxArray> = Vec::new();
    let mut bytes = 0usize;
    for arr in map.values() {
        if arr.is_available() {
            continue;
        }
        bytes = bytes.saturating_add(arr.nbytes());
        batch.push(arr);
        if bytes >= LOAD_EVAL_BATCH_BYTES {
            MxArray::eval_arrays_with_context(&batch, context)?;
            batch.clear();
            bytes = 0;
        }
    }
    if !batch.is_empty() {
        MxArray::eval_arrays_with_context(&batch, context)?;
    }
    Ok(())
}

/// Promote a settled `device < 0` CUDA pinned-host array into GPU device memory (`device >= 0`)
/// within `budget`, clearing MLX's host buffer cache every 256 MiB promoted.
fn promote_array_with_budget(
    arr: &mut MxArray,
    promoted_bytes: &mut usize,
    budget: &CudaDeviceBudget,
) -> Result<bool> {
    if budget.is_exhausted() {
        return Ok(false);
    }
    let host_bytes = arr.cuda_host_bytes();
    if host_bytes == 0 {
        return Ok(true);
    }
    let host_bytes_u64 = host_bytes as u64;
    if !budget.try_reserve(host_bytes_u64) {
        return Ok(!budget.is_exhausted());
    }
    match arr.ensure_cuda_device() {
        Ok(Some(dev)) => {
            *arr = dev;
            *promoted_bytes = promoted_bytes.saturating_add(host_bytes);
            if *promoted_bytes >= CUDA_PROMOTE_FLUSH_BYTES {
                clear_cache();
                *promoted_bytes = 0;
                budget.refresh_from_free();
            }
            Ok(!budget.is_exhausted())
        }
        Ok(None) => {
            budget.mark_exhausted();
            Ok(false)
        }
        Err(err) => {
            budget.release(host_bytes_u64);
            Err(err)
        }
    }
}

/// Extract an already-cast [`RMSNorm`] weight from the preloaded GGUF tensor map.
fn take_gguf_rmsnorm(
    raw_map: &mut HashMap<String, MxArray>,
    weight_key: &str,
    eps: f64,
) -> Result<RMSNorm> {
    let weight = raw_map.remove(weight_key).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen-Image GGUF is missing required RMSNorm tensor '{weight_key}'"
        ))
    })?;
    RMSNorm::from_weight(&weight, Some(eps))
}

/// Assemble a linear projection (`{prefix}.weight` + optional `{prefix}.bias`) from the
/// preloaded GGUF tensor map into a [`LoraLinear`].
fn take_gguf_lora_linear(
    raw_map: &mut HashMap<String, MxArray>,
    tensor_map: &HashMap<&str, &GgufTensorInfo>,
    tiled_gguf_names: &BTreeSet<String>,
    prefix: &str,
) -> Result<LoraLinear> {
    let weight_key = format!("{prefix}.weight");
    let bias_key = format!("{prefix}.bias");

    let w_info = tensor_map.get(weight_key.as_str()).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen-Image GGUF is missing required linear weight '{weight_key}'"
        ))
    })?;

    let bias_opt = raw_map.remove(&bias_key);

    // 1. K-quant / IQ-quant (`Q5_K`, `Q6_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ*`)
    if let Some(mode) = gguf_kquant_per_layer_mode(w_info.tensor_type) {
        let layout = if tiled_gguf_names.contains(&weight_key) {
            KQuantLayout::Tiled64
        } else {
            KQuantLayout::RowMajor
        };
        let mut ql =
            try_build_kquant_quantized_linear(raw_map, prefix, mode, layout, "qwen_image")?
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "Failed to build K-quant QuantizedLinear for '{prefix}' ({})",
                        w_info.tensor_type.name()
                    ))
                })?;
        raw_map.remove(&weight_key);
        raw_map.remove(&format!("{prefix}.scales"));
        raw_map.remove(&format!("{prefix}.biases"));
        ql.set_bias(bias_opt);
        return Ok(LoraLinear::from_quantized(ql));
    }

    // 2. MLX affine block quantization (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`)
    if w_info.tensor_type.is_mlx_affine_quantized() {
        let (bits, group_size) = match w_info.tensor_type {
            GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (4, 32),
            GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (5, 32),
            GgufTensorType::Q8_0 => (8, 32),
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported affine GGUF type {} for '{weight_key}'",
                    other.name()
                )));
            }
        };

        let weight = raw_map.remove(&weight_key).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF affine load for '{weight_key}' missing weight array"
            ))
        })?;
        let scales = raw_map.remove(&format!("{prefix}.scales")).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF affine load for '{weight_key}' missing scales array"
            ))
        })?;
        let quant_biases = raw_map.remove(&format!("{prefix}.biases")).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF affine load for '{weight_key}' missing biases sidecar"
            ))
        })?;

        let mut ql = QuantizedLinear::new(
            weight,
            scales,
            Some(quant_biases),
            bias_opt,
            group_size,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        );
        // GGUF Q8_0 is strictly symmetric with zero-point 128 (`biases == -128 * scales`).
        // Set the flag directly instead of running GPU reductions + CPU readbacks per layer.
        if w_info.tensor_type == GgufTensorType::Q8_0 {
            ql = ql.with_q8_symmetric_128(true);
        }
        return Ok(LoraLinear::from_quantized(ql));
    }

    // 3. Microscaling block quantization (`MXFP4`, `NVFP4`, `MXFP8`)
    if w_info.tensor_type.is_mlx_mxfp4_quantized()
        || w_info.tensor_type.is_mlx_nvfp4_quantized()
        || w_info.tensor_type.is_mlx_mxfp8_quantized()
    {
        let (bits, group_size, mode) = match w_info.tensor_type {
            GgufTensorType::MXFP4 => (MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_MODE),
            GgufTensorType::NVFP4 => (NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE),
            GgufTensorType::MXFP8 => (MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE),
            _ => unreachable!(),
        };
        let weight = raw_map.remove(&weight_key).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF microscaling load for '{weight_key}' missing weight array"
            ))
        })?;
        let scales = raw_map.remove(&format!("{prefix}.scales")).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF microscaling load for '{weight_key}' missing scales array"
            ))
        })?;
        let ql = QuantizedLinear::new(
            weight,
            scales,
            None,
            bias_opt,
            group_size,
            bits,
            mode.to_string(),
        );
        return Ok(LoraLinear::from_quantized(ql));
    }

    // 4. Unquantized dense weights (`BF16`, `F16`, `F32` — already cast to `compute_dtype`)
    match w_info.tensor_type {
        GgufTensorType::BF16 | GgufTensorType::F16 | GgufTensorType::F32 => {
            let weight = raw_map.remove(&weight_key).ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF dense load for '{weight_key}' missing weight array"
                ))
            })?;
            let linear = Linear::from_weights(&weight, bias_opt.as_ref())?;
            Ok(LoraLinear::from_linear(linear))
        }
        other => Err(Error::from_reason(format!(
            "Unsupported GGUF tensor type {} for Qwen-Image linear '{weight_key}'",
            other.name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_deterministic_linear(out_dim: i64, in_dim: i64, seed: f32) -> LoraLinear {
        let w_len = (out_dim * in_dim) as usize;
        let w_data: Vec<f32> = (0..w_len)
            .map(|i| ((i as f32 * 0.037 + seed).sin()) * 0.05)
            .collect();
        let b_data: Vec<f32> = (0..out_dim as usize)
            .map(|i| ((i as f32 * 0.11 + seed).cos()) * 0.01)
            .collect();
        let w = MxArray::from_float32(&w_data, &[out_dim, in_dim]).unwrap();
        let b = MxArray::from_float32(&b_data, &[out_dim]).unwrap();
        LoraLinear::from_linear(Linear::from_weights(&w, Some(&b)).unwrap())
    }

    fn make_tiny_transformer(zero_cond_t: bool) -> QwenImageTransformer {
        let config = QwenImageTransformerConfig {
            in_channels: 8,
            out_channels: 2,
            patch_size: 2,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 16,
            joint_attention_dim: 12,
            axes_dims_rope: [4, 6, 6],
            guidance_embeds: false,
            zero_cond_t,
        };
        let inner = i64::from(config.inner_dim()); // 32
        let head_dim = i64::from(config.attention_head_dim); // 16
        let num_heads = i64::from(config.num_attention_heads); // 2
        let txt_dim = i64::from(config.joint_attention_dim); // 12
        let in_ch = i64::from(config.in_channels); // 8
        let mlp_hidden = inner * 4; // 128

        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let s = (i as f32 + 1.0) * 1.7;
            blocks.push(QwenImageTransformerBlock {
                num_heads,
                head_dim,
                img_mod: make_deterministic_linear(inner * 6, inner, s + 0.1),
                txt_mod: make_deterministic_linear(inner * 6, inner, s + 0.2),
                to_q: make_deterministic_linear(inner, inner, s + 0.3),
                to_k: make_deterministic_linear(inner, inner, s + 0.4),
                to_v: make_deterministic_linear(inner, inner, s + 0.5),
                to_out: make_deterministic_linear(inner, inner, s + 0.6),
                norm_q: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                norm_k: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                add_q_proj: make_deterministic_linear(inner, inner, s + 0.7),
                add_k_proj: make_deterministic_linear(inner, inner, s + 0.8),
                add_v_proj: make_deterministic_linear(inner, inner, s + 0.9),
                to_add_out: make_deterministic_linear(inner, inner, s + 1.0),
                norm_added_q: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                norm_added_k: RMSNorm::new(head_dim as u32, Some(NORM_EPS_F64)).unwrap(),
                img_mlp_fc1: make_deterministic_linear(mlp_hidden, inner, s + 1.1),
                img_mlp_fc2: make_deterministic_linear(inner, mlp_hidden, s + 1.2),
                txt_mlp_fc1: make_deterministic_linear(mlp_hidden, inner, s + 1.3),
                txt_mlp_fc2: make_deterministic_linear(inner, mlp_hidden, s + 1.4),
            });
        }

        let mut model = QwenImageTransformer {
            pos_embed: QwenEmbedRope::new(ROPE_THETA, config.axes_dims_rope, true),
            img_in: make_deterministic_linear(inner, in_ch, 0.1),
            txt_norm: RMSNorm::new(txt_dim as u32, Some(NORM_EPS_F64)).unwrap(),
            txt_in: make_deterministic_linear(inner, txt_dim, 0.2),
            time_linear_1: make_deterministic_linear(inner, TIMESTEP_EMBED_DIM as i64, 0.3),
            time_linear_2: make_deterministic_linear(inner, inner, 0.4),
            blocks,
            norm_out_linear: make_deterministic_linear(inner * 2, inner, 0.5),
            proj_out: make_deterministic_linear(in_ch, inner, 0.6),
            img_mod_0_cache: None,
            config,
        };
        if zero_cond_t {
            model.img_mod_0_cache = Some(model.build_img_mod_0_cache(DType::Float32).unwrap());
        }
        model
    }

    #[test]
    fn test_sinusoidal_timestep_embedding_matches_diffusers() {
        // t = 0 -> cos(0) = 1 for first 128, sin(0) = 0 for last 128.
        let emb0 = sinusoidal_timestep_embedding_f32(0.0);
        for i in 0..128 {
            assert!((emb0[i] - 1.0).abs() < 1e-6);
            assert!(emb0[128 + i].abs() < 1e-6);
        }

        // t = 0.5 -> scaled_t = 500.0
        let emb = sinusoidal_timestep_embedding_f32(0.5);
        for &i in &[0usize, 1, 17, 64, 127] {
            let expected_angle = 500.0_f64 * (-(10000.0_f64.ln()) * (i as f64) / 128.0).exp();
            assert!((emb[i] - expected_angle.cos() as f32).abs() < 1e-5);
            assert!((emb[128 + i] - expected_angle.sin() as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn test_tiny_transformer_forward_and_zero_cond_t() {
        let model_standard = make_tiny_transformer(false);
        let model_zero_cond = make_tiny_transformer(true);

        // Single image (1, 2, 2) -> 4 tokens
        let img_single = MxArray::from_float32(
            &(0..4 * 8)
                .map(|i| (i as f32 * 0.17).sin())
                .collect::<Vec<_>>(),
            &[1, 4, 8],
        )
        .unwrap();
        let txt = MxArray::from_float32(
            &(0..5 * 12)
                .map(|i| (i as f32 * 0.23).cos())
                .collect::<Vec<_>>(),
            &[1, 5, 12],
        )
        .unwrap();

        let out_single = model_standard
            .forward(&img_single, &txt, 0.5, &[(1, 2, 2)])
            .unwrap();
        assert_eq!(out_single.shape().unwrap().as_ref(), &[1, 4, 8]);
        let vals = out_single.to_float32_vec().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));

        // Multi-image (target + reference) -> 8 tokens; zero_cond_t should alter output vs false.
        let img_multi = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.13).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let out_no_zct = model_standard
            .forward(&img_multi, &txt, 0.75, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let out_zct = model_zero_cond
            .forward(&img_multi, &txt, 0.75, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        assert_eq!(out_zct.len(), 8 * 8);
        assert!(out_zct.iter().all(|v| v.is_finite()));
        let max_diff = out_no_zct
            .iter()
            .zip(out_zct.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "zero_cond_t=true with ref image should diverge from zero_cond_t=false, got max_diff={max_diff}"
        );
    }

    #[test]
    fn test_prepared_step_context_shared_across_cfg_matches_forward() {
        let model = make_tiny_transformer(true);
        let img = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.13).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let txt_cond = MxArray::from_float32(
            &(0..5 * 12)
                .map(|i| (i as f32 * 0.23).cos())
                .collect::<Vec<_>>(),
            &[1, 5, 12],
        )
        .unwrap();
        let txt_neg = MxArray::from_float32(
            &(0..3 * 12)
                .map(|i| (i as f32 * 0.31).sin())
                .collect::<Vec<_>>(),
            &[1, 3, 12],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let ref_cond = model
            .forward(&img, &txt_cond, 0.6, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let ref_neg = model
            .forward(&img, &txt_neg, 0.6, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        let prepared_cond = model.prepare_text(&txt_cond).unwrap();
        let prepared_neg = model.prepare_text(&txt_neg).unwrap();
        let rope_cond = model.compute_rope(&shapes, 5).unwrap();
        let rope_neg = model.compute_rope(&shapes, 3).unwrap();
        let step_ctx = model.prepare_step_context(&img, 0.6).unwrap();

        let got_cond = model
            .forward_prepared(&step_ctx, &prepared_cond, &rope_cond, 4)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let got_neg = model
            .forward_prepared(&step_ctx, &prepared_neg, &rope_neg, 4)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        for (a, b) in ref_cond.iter().zip(got_cond.iter()) {
            assert!((a - b).abs() < 1e-6, "cond mismatch: {a} vs {b}");
        }
        for (a, b) in ref_neg.iter().zip(got_neg.iter()) {
            assert!((a - b).abs() < 1e-6, "neg mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_apply_and_clear_lora() {
        let mut model = make_tiny_transformer(true);
        let img = MxArray::from_float32(
            &(0..8 * 8)
                .map(|i| (i as f32 * 0.19).sin())
                .collect::<Vec<_>>(),
            &[1, 8, 8],
        )
        .unwrap();
        let txt = MxArray::from_float32(
            &(0..3 * 12)
                .map(|i| (i as f32 * 0.29).cos())
                .collect::<Vec<_>>(),
            &[1, 3, 12],
        )
        .unwrap();
        let shapes = [(1, 2, 2), (1, 2, 2)];

        let base_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        let down = MxArray::from_float32(&vec![0.25_f32; 4 * 32], &[4, 32]).unwrap();
        let up = MxArray::from_float32(&vec![0.25_f32; 32 * 4], &[32, 4]).unwrap();
        let adapter = LoraWeights::new(down, up, 1.0).unwrap();

        let mod_down = MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap();
        let mod_up = MxArray::from_float32(&vec![0.1_f32; 192 * 4], &[192, 4]).unwrap();
        let mod_adapter = LoraWeights::new(mod_down, mod_up, 1.0).unwrap();

        let mut adapters = HashMap::new();
        adapters.insert(
            "transformer_blocks.0.attn.to_q".to_string(),
            adapter.clone(),
        );
        adapters.insert("transformer_blocks.0.img_mod.1".to_string(), mod_adapter);
        adapters.insert("transformer_blocks.1.attn.to_out.0".to_string(), adapter);
        let collection = LoraCollection { adapters };

        let count = model.apply_lora(&collection).unwrap();
        assert_eq!(count, 3);

        // Unmatched LoRA keys must be rejected without clobbering attached LoRA.
        let mut unmatched_map = HashMap::new();
        unmatched_map.insert(
            "nonexistent.layer.proj".to_string(),
            LoraWeights::new(
                MxArray::from_float32(&vec![0.1_f32; 4 * 32], &[4, 32]).unwrap(),
                MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
                1.0,
            )
            .unwrap(),
        );
        assert!(
            model
                .apply_lora(&LoraCollection {
                    adapters: unmatched_map
                })
                .is_err()
        );

        // Wrong projection shape must be rejected.
        let mut wrong_shape_map = HashMap::new();
        wrong_shape_map.insert(
            "transformer_blocks.0.attn.to_q".to_string(),
            LoraWeights::new(
                MxArray::from_float32(&vec![0.1_f32; 4 * 16], &[4, 16]).unwrap(),
                MxArray::from_float32(&vec![0.1_f32; 32 * 4], &[32, 4]).unwrap(),
                1.0,
            )
            .unwrap(),
        );
        assert!(
            model
                .apply_lora(&LoraCollection {
                    adapters: wrong_shape_map
                })
                .is_err()
        );

        let lora_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let diff_with_lora = base_out
            .iter()
            .zip(lora_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_with_lora > 1e-4,
            "LoRA should affect transformer output, got max_diff={diff_with_lora}"
        );

        // Cached img_mod_0 after apply_lora must match uncached computation exactly.
        let saved_cache = model.img_mod_0_cache.take();
        let uncached_lora_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        model.img_mod_0_cache = saved_cache;
        for (a, b) in lora_out.iter().zip(uncached_lora_out.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "Cached vs uncached img_mod_0 mismatch with LoRA: {a} vs {b}"
            );
        }

        model.clear_lora();
        let cleared_out = model
            .forward(&img, &txt, 0.5, &shapes)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (a, b) in base_out.iter().zip(cleared_out.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "Cleared LoRA output mismatch: {a} vs {b}"
            );
        }
    }
}
