//! Comprehensive tests for Mistral 5 / NemoChonk core model:
//! - Config & `hybrid_layer_pattern` parsing (Nano 72->40, Flash 92->52, HF config.json)
//! - Recurrent state binary codec + batch stack/scatter
//! - Flat vs Paged parity (BF16 & INT8 KV pools, dense <= topk & sparse > topk, Full & Shared DSA,
//!   chunked prefill, and real SafeTensors loader roundtrip for BF16 & MXFP8)
//! - Batched multi-lane `[B=3, K=1]` decode == serial decode parity (mixed dense + sparse lanes!)
//! - Multi-row `[B=2, K=4]` MTP verify with GDP state tape rollback == sequential decode parity
//! - Vision preprocessing + channel-major `PatchMerger` + ViT encoder + `[IMG]` merge
//! - `#[ignore]` Real-95B-weights parity & benchmark tests against golden PyTorch oracle JSONs!

#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};
use mlx_core::array::memory::{get_active_memory, synchronize_and_clear_cache};
use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::nemochonk::{lm_head_f32, moe_router, quantize_mxfp4_lm_head};
use mlx_core::models::nemochonk::cache::{
    FLAT_DSA_CACHE_STEP, NemoChonkFlatCache, NemoChonkFlatDsaLayerCache,
    NemoChonkGdpDeferredLayerTape, NemoChonkGdpDeferredTape, NemoChonkRecurrentState,
    create_nemochonk_paged_adapter,
};
use mlx_core::models::nemochonk::config::{
    DsaConfig, DsaMode, FfnKind, GdpConfig, GdpDecayConfig, MixerKind, MoeConfig, MtpConfig,
    NEMOCHONK_PAGE_TOKENS, NemoChonkConfig, ResidualConfig, VisionEncoderConfig,
    WideResidualConfig, WideResidualRetentionConfig, load_config_from_dir, parse_hybrid_pattern,
};
use mlx_core::models::nemochonk::forward::{
    LmHeadMode, begin_prefill_paged_pass, forward_decode_paged_batched,
    forward_decode_paged_batched_device, forward_decode_paged_batched_greedy, forward_flat,
    forward_moe_routed_and_shared, forward_prefill_paged, step_prefill_paged_pass,
};
use mlx_core::models::nemochonk::mtp::{
    MtpBatchProposalLane, NemoChonkMtpState, forward_mtp_draft_step_greedy, forward_mtp_kv_only,
    forward_mtp_kv_only_batched, forward_mtp_step, forward_mtp_trunk_batched, propose_draft_tokens,
    propose_mtp_batch_lazy,
};
use mlx_core::models::nemochonk::vision::{
    MISTRAL_IMAGE_MEAN, MISTRAL_IMAGE_STD, encode_images, merge_image_embeddings,
    preprocess_mistral_dynamic_image,
};
use mlx_core::models::nemochonk::weights::{
    NemoChonkBlockFfn, NemoChonkBlockMixer, NemoChonkBlockWeights, NemoChonkDenseFfnWeights,
    NemoChonkDsaIndexerWeights, NemoChonkDsaWeights, NemoChonkGdpWeights, NemoChonkLinear,
    NemoChonkMoeWeights, NemoChonkMtpFfn, NemoChonkMtpLayerWeights, NemoChonkMtpWeights,
    NemoChonkVisionLayerWeights, NemoChonkVisionWeights, NemoChonkWeightLoadOptions,
    NemoChonkWeights, NemoChonkWideConnWeights,
};
use mlx_core::sampling::SamplingConfig;
use mlx_core::transformer::KvFormat;
use mlx_core::utils::safetensors::save_safetensors;
use rand::{RngExt, SeedableRng};

// ============================================================================
// Deterministic RNG & Helpers
// ============================================================================

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        (lo as f64 + u * ((hi - lo) as f64)) as f32
    }
    fn vec_f32(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(lo, hi)).collect()
    }
    fn bf16(&mut self, shape: &[i64], scale: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals = self.vec_f32(n, -scale, scale);
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }
    fn f32(&mut self, shape: &[i64], lo: f32, hi: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals = self.vec_f32(n, lo, hi);
        MxArray::from_float32(&vals, shape).unwrap()
    }
    fn mxfp4_pair(&mut self, e: usize, out: usize, in_dim: usize) -> (MxArray, MxArray) {
        let q_words = e * out * (in_dim / 8);
        let s_bytes = e * out * (in_dim / 32);
        let q: Vec<u32> = (0..q_words).map(|_| self.next_u32()).collect();
        // Moderate UE8M0 scales (2^-7 .. 2^-5 -> exponent 120..122) to keep activations well-scaled.
        let s: Vec<u8> = (0..s_bytes)
            .map(|_| 120u8 + (self.next_u32() % 3) as u8)
            .collect();
        (
            MxArray::from_uint32(&q, &[e as i64, out as i64, (in_dim / 8) as i64]).unwrap(),
            MxArray::from_uint8(&s, &[e as i64, out as i64, (in_dim / 32) as i64]).unwrap(),
        )
    }
}

fn eval_f32(arr: &MxArray) -> Vec<f32> {
    arr.astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

fn make_synthetic_config(topk: usize, residual_in_fp32: bool) -> NemoChonkConfig {
    // 8 sublayers -> 5 blocks:
    //   block 0: M- (GDP 0 + Dense)       sublayers 0, 1
    //   block 1: M  (GDP 1 + None)        sublayer 2
    //   block 2: *E (DSA 0 [Full] + MoE)  sublayers 3, 4
    //   block 3: ME (GDP 2 + MoE)         sublayers 5, 6
    //   block 4: *E (DSA 1 [Shared->0] + MoE) sublayers 7, 8
    // Total 9 sublayers -> 5 blocks (3 GDP, 2 DSA [1 Full, 1 Shared], 1 Dense, 3 MoE, 1 None).
    let pattern = "M-M*EME*E".to_string();
    let sharing = "off,off,off,full,off,off,off,shared,off".to_string();
    let mut cfg = NemoChonkConfig {
        dim: 64,
        n_layers: pattern.len(),
        head_dim: 256,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 1,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        vocab_size: 128,
        tied_embeddings: false,
        max_position_embeddings: 4096,
        nope: Some("nope".to_string()),
        hybrid_layer_pattern: pattern,
        layer_naming_convention: "megatron".to_string(),
        ffn_type: "squared_relu".to_string(),
        squared_relu_tanh_clamp_scale: 16.0,
        unemb_logits_in_fp32: true,
        residual_in_fp32,
        dsa: Some(DsaConfig {
            topk,
            n_heads: 4,
            head_dim: 128,
            rope_head_dim: 0,
            match_nope: true,
            ssmax_scaling: false,
            norm_eps: 1e-6,
            sharing: Some(sharing),
            fp8_indexer: true,
            fp8_kv_cache: false,
        }),
        moe: Some(MoeConfig {
            num_experts: 16,
            num_experts_per_tok: 4,
            num_expert_groups: 1,
            num_expert_groups_per_tok: 1,
            routed_scale: 2.0,
            expert_hidden_dim: 64,
            num_shared_experts: 1,
            expert_latent_dim: 64,
            expert_latent_rms_norm: true,
            shortcut_moe_pos1: true,
            experts_fake_quant: Some("mxfp4".to_string()),
            renorm_strategy: "NORMALIZED_SIGMOID".to_string(),
            use_load_balancing_bias: true,
            router_bias_space: "score".to_string(),
        }),
        gdp: GdpConfig {
            n_qk_heads: 2,
            n_v_heads: 2,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            output_gate: "mamba2".to_string(),
            decay: GdpDecayConfig {
                activation: "softplus".to_string(),
                lower_bound: None,
            },
            num_householder: 3,
        },
        residual: ResidualConfig {
            residual_discount: None,
            wide_residual: WideResidualConfig {
                num_residuals: 3,
                wide_embedding: false,
                write_init_scale: 0.01,
                retention: WideResidualRetentionConfig {
                    init: 0.999,
                    max_forget: 0.1,
                },
            },
        },
        vision_encoder: None,
        mtp: Some(MtpConfig {
            n_layers: 1,
            depth: 3,
            target_activation_layers: Some("-1".to_string()),
            norm_strategy: "megatron".to_string(),
            is_moe: true,
            nope: Some("nope".to_string()),
            shortcut_moe: true,
            dsa: Some(DsaConfig {
                topk,
                n_heads: 4,
                head_dim: 128,
                rope_head_dim: 0,
                match_nope: true,
                ssmax_scaling: false,
                norm_eps: 1e-6,
                sharing: None,
                fp8_indexer: true,
                fp8_kv_cache: false,
            }),
        }),
        quantization: None,
        converted: None,
        blocks: Vec::new(),
    };
    cfg.finalize_and_validate().unwrap();
    cfg
}

fn make_synthetic_weights(cfg: &NemoChonkConfig, seed: u64) -> NemoChonkWeights {
    let mut rng = Lcg::new(seed);
    let d = cfg.dim as i64;
    let v = cfg.vocab_size as i64;
    let s = cfg.num_residual_streams() as i64;
    let hd = cfg.head_dim as i64;
    let n_heads = cfg.n_heads as i64;
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let dsa_cfg = cfg.dsa.as_ref().unwrap();

    let make_conn = |rng: &mut Lcg| NemoChonkWideConnWeights {
        read_logit: rng.f32(&[s], -0.5, 0.5),
        write_logit: rng.f32(&[s], -1.0, 0.0),
        retention_logit: rng.f32(&[s], 1.0, 4.0),
    };

    let make_dsa = |rng: &mut Lcg, has_indexer: bool| {
        let qkv_out = (n_heads + 2) * hd;
        let wqkv = NemoChonkLinear::Bf16(rng.bf16(&[qkv_out, d], 0.08));
        let wo = NemoChonkLinear::Bf16(rng.bf16(&[d, n_heads * hd], 0.04));
        let indexer = if has_indexer {
            let idx_d = dsa_cfg.head_dim as i64;
            let idx_h = dsa_cfg.n_heads as i64;
            Some(NemoChonkDsaIndexerWeights {
                q_input_norm_w: rng
                    .bf16(&[d], 0.2)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                q_input_norm_b: rng.bf16(&[d], 0.05),
                wq_b: NemoChonkLinear::Bf16(rng.bf16(&[idx_h * idx_d, d], 0.08)),
                wk_wproj: rng.bf16(&[idx_d + idx_h, d], 0.08),
                k_norm_w: rng
                    .bf16(&[idx_d], 0.2)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                k_norm_b: rng.bf16(&[idx_d], 0.05),
            })
        } else {
            None
        };
        NemoChonkDsaWeights { wqkv, wo, indexer }
    };

    let make_moe = |rng: &mut Lcg, wide: bool| {
        let (w1_q, w1_s) = rng.mxfp4_pair(
            moe_cfg.num_experts,
            moe_cfg.expert_hidden_dim,
            moe_cfg.expert_latent_dim,
        );
        let (w2_q, w2_s) = rng.mxfp4_pair(
            moe_cfg.num_experts,
            moe_cfg.expert_latent_dim,
            moe_cfg.expert_hidden_dim,
        );
        let d_lat = moe_cfg.expert_latent_dim as i64;
        let i_sh = (moe_cfg.expert_hidden_dim * moe_cfg.num_shared_experts) as i64;
        NemoChonkMoeWeights {
            ffn_conn: if wide { Some(make_conn(rng)) } else { None },
            ffn_norm_w: rng
                .bf16(&[d], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
            shortcut_read_logit: if wide {
                Some(rng.f32(&[s], -0.5, 0.5))
            } else {
                None
            },
            shortcut_pre_norm_w: Some(
                rng.bf16(&[d], 0.1)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            ),
            gate_w: rng.bf16(&[moe_cfg.num_experts as i64, d], 0.15),
            router_biases: Some(rng.f32(&[moe_cfg.num_experts as i64], -0.1, 0.1)),
            down_proj_w: rng.bf16(&[d_lat, d], 0.08),
            latent_norm_w: rng
                .bf16(&[d_lat], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
            up_proj_w: rng.bf16(&[d, d_lat], 0.08),
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            shared_w1: NemoChonkLinear::Bf16(rng.bf16(&[i_sh, d], 0.08)),
            shared_w2: NemoChonkLinear::Bf16(rng.bf16(&[d, i_sh], 0.08)),
        }
    };

    let tok_embeddings = rng.bf16(&[v, d], 0.25);
    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for &spec in &cfg.blocks {
        let attn_conn = make_conn(&mut rng);
        let attention_norm_w = rng
            .bf16(&[d], 0.1)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let mixer = match spec.mixer {
            MixerKind::Gdp => {
                let c_all = cfg.gdp.qkv_gate_dim() as i64;
                let c_conv = cfg.gdp.conv_channels() as i64;
                let c_db = cfg.gdp.decay_beta_dim() as i64;
                let h = cfg.gdp.n_qk_heads as i64;
                let h_dv = (cfg.gdp.n_v_heads * cfg.gdp.v_head_dim) as i64;
                NemoChonkBlockMixer::Gdp(
                    NemoChonkGdpWeights::from_parts(
                        rng.bf16(&[c_all, d], 0.06),
                        rng.bf16(&[c_db, d], 0.08),
                        rng.bf16(&[c_conv, 4], 0.15),
                        rng.f32(&[h], -1.0, 0.5),
                        rng.f32(&[h], -0.5, 0.5),
                        rng.bf16(&[h_dv], 0.1)
                            .add_scalar(1.0)
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap(),
                        rng.bf16(&[d, h_dv], 0.06),
                    )
                    .unwrap(),
                )
            }
            MixerKind::Dsa => NemoChonkBlockMixer::Dsa(make_dsa(&mut rng, spec.has_indexer())),
        };
        let ffn = match spec.ffn {
            FfnKind::None => NemoChonkBlockFfn::None,
            FfnKind::Dense => NemoChonkBlockFfn::Dense(NemoChonkDenseFfnWeights {
                ffn_conn: make_conn(&mut rng),
                ffn_norm_w: rng
                    .bf16(&[d], 0.1)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                w1: NemoChonkLinear::Bf16(rng.bf16(&[cfg.hidden_dim as i64, d], 0.08)),
                w2: NemoChonkLinear::Bf16(rng.bf16(&[d, cfg.hidden_dim as i64], 0.08)),
            }),
            FfnKind::Moe => NemoChonkBlockFfn::Moe(make_moe(&mut rng, true)),
        };
        blocks.push(NemoChonkBlockWeights {
            spec,
            attn_conn,
            attention_norm_w,
            mixer,
            ffn,
        });
    }

    let mtp = Some(NemoChonkMtpWeights {
        norm_e_w: Some(
            rng.bf16(&[d], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
        norm_h_w: Some(
            rng.bf16(&[d], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
        mtp_linear: NemoChonkLinear::Bf16(rng.bf16(&[d, 2 * d], 0.06)),
        norm_w: rng
            .bf16(&[d], 0.1)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
        layers: vec![
            NemoChonkMtpLayerWeights::new(
                rng.bf16(&[d], 0.1)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                make_dsa(&mut rng, true),
                NemoChonkMtpFfn::Moe(make_moe(&mut rng, false)),
                cfg,
            )
            .unwrap(),
        ],
    });

    let wide_readout_logit = rng.f32(&[s], -0.2, 0.4);
    let norm_w = rng
        .bf16(&[d], 0.1)
        .add_scalar(1.0)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let lm_head_w = rng.bf16(&[v, d], 0.15);
    let draft_lm_head_mxfp4 = if mtp.is_some() && cfg.dim >= 32 && cfg.dim.is_multiple_of(32) {
        let (q, sc) = quantize_mxfp4_lm_head(&lm_head_w).unwrap();
        q.eval();
        sc.eval();
        Some((q, sc))
    } else {
        None
    };

    NemoChonkWeights {
        config: cfg.clone(),
        tok_embeddings,
        blocks,
        wide_readout_logit,
        norm_w,
        lm_head_w,
        draft_lm_head_mxfp4,
        mtp,
        vision: None,
        resident_bytes: 0,
        checkpoint_fingerprint: [0u8; 32],
        trunk_mxfp8: false,
    }
}

// ============================================================================
// Test 1: Config & Hybrid Layer Pattern Parsing (Nano 72->40 + Flash 92->52 + HF)
// ============================================================================

#[test]
fn test_config_and_hybrid_pattern_parsing() {
    // 1. Exact Nano 95B pattern (72 sublayers -> 40 blocks)
    let nano_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    assert_eq!(nano_pattern.len(), 72);
    let nano_sharing = "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";
    let nano_blocks = parse_hybrid_pattern(nano_pattern, Some(nano_sharing)).unwrap();
    assert_eq!(nano_blocks.len(), 40);
    assert_eq!(
        nano_blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count(),
        32
    );
    assert_eq!(
        nano_blocks
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .count(),
        8
    );
    assert_eq!(
        nano_blocks
            .iter()
            .filter(|b| b.ffn == FfnKind::Dense)
            .count(),
        4
    );
    assert_eq!(
        nano_blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(),
        28
    );
    assert_eq!(
        nano_blocks
            .iter()
            .filter(|b| b.ffn == FfnKind::None)
            .count(),
        8
    );
    for b in &nano_blocks {
        if b.mixer == MixerKind::Dsa {
            assert_eq!(b.dsa_mode, DsaMode::Full);
            assert!(b.dsa_layer_idx.is_some());
            assert!(b.gdp_layer_idx.is_none());
        } else {
            assert_eq!(b.dsa_mode, DsaMode::Off);
            assert!(b.gdp_layer_idx.is_some());
            assert!(b.dsa_layer_idx.is_none());
        }
    }

    // 2. Flash-style 92-sublayer -> 52-block config (`logit` bias space, lower_bound -20, residual_in_fp32, Shared DSA)
    // Exact 92 -> 52: 40 pairs (80 chars) + 12 singles (12 chars):
    let flash_pat = format!(
        "{}{}{}",
        "M-".repeat(4),     // 8 chars -> 4 blocks (4 GDP + 4 Dense)
        "M*EMEM".repeat(6), // 36 chars -> 24 blocks (M, *E, ME, M repeated 6x)
        "ME".repeat(24)     // 48 chars -> 24 blocks -> total 92 chars, 52 blocks!
    );
    assert_eq!(flash_pat.len(), 92);
    // Mark first DSA as "full", second as "shared", repeating every 2 DSAs.
    let mut flash_sharing_tokens = Vec::with_capacity(92);
    let mut dsa_seen = 0usize;
    for ch in flash_pat.chars() {
        if ch == '*' {
            flash_sharing_tokens.push(if dsa_seen.is_multiple_of(2) {
                "full"
            } else {
                "shared"
            });
            dsa_seen += 1;
        } else {
            flash_sharing_tokens.push("off");
        }
    }
    let flash_json = serde_json::json!({
        "dim": 4096,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 16384,
        "n_heads": 32,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "hybrid_layer_pattern": flash_pat,
        "residual_in_fp32": true,
        "unemb_logits_in_fp32": true,
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "norm_eps": 1e-6,
            "sharing": flash_sharing_tokens.join(","),
            "fp8_indexer": true
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "routed_scale": 3.16,
            "expert_hidden_dim": 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "router_bias_space": "logit"
        },
        "gdp": {
            "n_qk_heads": 32,
            "n_v_heads": 32,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": -20.0 },
            "num_householder": 3
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        }
    });
    let flash_cfg = NemoChonkConfig::from_json_value(&flash_json).unwrap();
    assert_eq!(flash_cfg.num_blocks(), 52);
    assert!(flash_cfg.residual_in_fp32);
    assert!(flash_cfg.moe.as_ref().unwrap().bias_in_logit_space());
    assert_eq!(flash_cfg.gdp.decay.lower_bound, Some(-20.0));
    assert_eq!(flash_cfg.gdp.kernel_decay_lower_bound(), -20.0);
    let dsa_blocks: Vec<_> = flash_cfg
        .blocks
        .iter()
        .filter(|b| b.mixer == MixerKind::Dsa)
        .collect();
    assert_eq!(dsa_blocks.len(), 6);
    assert_eq!(dsa_blocks[0].dsa_mode, DsaMode::Full);
    assert_eq!(
        dsa_blocks[1].dsa_mode,
        DsaMode::Shared { anchor_dsa_idx: 0 }
    );
    assert_eq!(dsa_blocks[2].dsa_mode, DsaMode::Full);
    assert_eq!(
        dsa_blocks[3].dsa_mode,
        DsaMode::Shared { anchor_dsa_idx: 2 }
    );

    // 3. HF-style config.json (nested text_config + vision_config)
    let hf_json = serde_json::json!({
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
            "hidden_size": 3072,
            "num_hidden_layers": 5,
            "intermediate_size": 12288,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "vocab_size": 262144,
            "rms_norm_eps": 1e-5,
            "hybrid_layer_pattern": "M-M*EME*E",
            "linear_num_key_heads": 24,
            "linear_num_value_heads": 24,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "num_residual_streams": 3,
            "wide_residual_max_forget": 0.1,
            "n_routed_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 4096,
            "moe_latent_size": 768,
            "routed_scaling_factor": 3.16,
            "index_topk": 2048,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk_pattern": ["D", "D", "F", "D", "S"]
        },
        "vision_config": {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "patch_size": 14,
            "image_size": 1540,
            "spatial_merge_size": 2
        }
    });
    let hf_cfg = NemoChonkConfig::from_json_value(&hf_json).unwrap();
    assert_eq!(hf_cfg.num_blocks(), 5);
    assert_eq!(hf_cfg.blocks[2].dsa_mode, DsaMode::Full);
    assert_eq!(
        hf_cfg.blocks[4].dsa_mode,
        DsaMode::Shared { anchor_dsa_idx: 0 }
    );
    assert!(hf_cfg.vision_encoder.is_some());

    // 4. Error cases
    assert!(parse_hybrid_pattern("-M", None).is_err());
    assert!(parse_hybrid_pattern("M--", None).is_err());
    assert!(parse_hybrid_pattern("M*E", Some("off,shared,off")).is_err());
}

// ============================================================================
// Test 2: Recurrent State Binary Codec + Batch Stack/Scatter
// ============================================================================

#[test]
fn test_recurrent_state_binary_codec_and_batch_stack_scatter() {
    let cfg = make_synthetic_config(16, false);
    let mut rng = Lcg::new(77);

    let mut st = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    st.seq_len = 42;
    for l in &mut st.layers {
        l.rec_state = rng.f32(
            &[
                cfg.gdp.n_qk_heads as i64,
                cfg.gdp.v_head_dim as i64,
                cfg.gdp.qk_head_dim as i64,
            ],
            -2.0,
            2.0,
        );
        l.conv_state = rng.bf16(&[3, cfg.gdp.conv_channels() as i64], 1.5);
    }

    let encoded = st.encode_binary().unwrap();
    let decoded = NemoChonkRecurrentState::decode_binary(&encoded, &cfg).unwrap();
    assert_eq!(decoded.seq_len, 42);
    assert_eq!(decoded.layers.len(), st.layers.len());
    for (a, b) in st.layers.iter().zip(decoded.layers.iter()) {
        assert_eq!(
            max_abs_diff(&eval_f32(&a.rec_state), &eval_f32(&b.rec_state)),
            0.0
        );
        assert_eq!(
            max_abs_diff(&eval_f32(&a.conv_state), &eval_f32(&b.conv_state)),
            0.0
        );
    }

    // Truncated bytes must error cleanly.
    assert!(NemoChonkRecurrentState::decode_binary(&encoded[..encoded.len() - 4], &cfg).is_err());

    // Stack & scatter 3 lanes.
    let s0 = st.clone_detached();
    let mut s1 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    s1.seq_len = 10;
    let mut s2 = st.clone_detached();
    s2.seq_len = 99;
    let (conv_b, rec_b) = NemoChonkRecurrentState::stack_batch(&[&s0, &s1, &s2]).unwrap();
    let mut d0 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let mut d1 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let mut d2 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    NemoChonkRecurrentState::scatter_batch(
        &mut [&mut d0, &mut d1, &mut d2],
        &conv_b,
        &rec_b,
        &[43, 11, 100],
    )
    .unwrap();
    assert_eq!((d0.seq_len, d1.seq_len, d2.seq_len), (43, 11, 100));
    assert_eq!(
        max_abs_diff(
            &eval_f32(&d0.layers[0].rec_state),
            &eval_f32(&s0.layers[0].rec_state)
        ),
        0.0
    );
    assert_eq!(
        max_abs_diff(
            &eval_f32(&d1.layers[0].rec_state),
            &eval_f32(&s1.layers[0].rec_state)
        ),
        0.0
    );
}

// ============================================================================
// Test 3: Flat vs Paged Parity (BF16 & INT8, Dense <= topk & Sparse > topk,
//         Chunked Prefill, + Real SafeTensors Loader Roundtrip BF16 & MXFP8)
// ============================================================================

#[test]
fn test_flat_vs_paged_parity_bf16_and_int8_dense_and_sparse() {
    let topk = 16usize;
    let cfg = make_synthetic_config(topk, false);
    let weights = make_synthetic_weights(&cfg, 1234);

    // 12 prefill tokens (<= topk=16 -> dense), then 12 decode tokens (total 24 > topk=16 -> sparse!).
    let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 128).collect();
    let decode_tokens: Vec<u32> = (0..12).map(|i| (i * 11 + 5) % 128).collect();

    // 1. Flat reference
    let mut flat_cache = NemoChonkFlatCache::new(&cfg).unwrap();
    let flat_pre = forward_flat(&weights, &prompt, None, &mut flat_cache).unwrap();
    let flat_pre_logits = eval_f32(&flat_pre.last_logits_f32);
    let mut flat_step_logits = Vec::new();
    for &tok in &decode_tokens {
        let out = forward_flat(&weights, &[tok], None, &mut flat_cache).unwrap();
        flat_step_logits.push(eval_f32(&out.last_logits_f32));
    }

    // 2. Paged BF16 (block_size = 8 so 24 tokens span 3 physical blocks!)
    let mut paged_bf16 = create_nemochonk_paged_adapter(&cfg, 16, 16, 8, KvFormat::Bf16).unwrap();
    paged_bf16.begin_request(1).unwrap();
    paged_bf16
        .allocate_suffix_blocks_for(1, prompt.len() as u32)
        .unwrap();
    paged_bf16.record_tokens_for(1, &prompt).unwrap();
    let mut gdp_bf16 = NemoChonkRecurrentState::zeros(&cfg).unwrap();

    let p_pre = forward_prefill_paged(
        &weights,
        &prompt,
        None,
        1,
        0,
        &mut paged_bf16,
        &mut gdp_bf16,
    )
    .unwrap();
    let p_pre_logits = eval_f32(&p_pre.last_logits_f32);
    let pre_diff = max_abs_diff(&flat_pre_logits, &p_pre_logits);
    assert!(
        pre_diff < 2e-3,
        "Flat vs Paged BF16 prefill mismatch: max_diff={pre_diff}"
    );
    assert_eq!(argmax_idx(&flat_pre_logits), argmax_idx(&p_pre_logits));

    for (step, &tok) in decode_tokens.iter().enumerate() {
        let pos = prompt.len() + step;
        paged_bf16.record_tokens_for(1, &[tok]).unwrap();
        let out = forward_decode_paged_batched(
            &weights,
            &[&[tok]],
            &[1],
            &[pos],
            &mut paged_bf16,
            &mut [&mut gdp_bf16],
            false,
        )
        .unwrap();
        let got = eval_f32(&out.logits_f32);
        let diff = max_abs_diff(&flat_step_logits[step], &got);
        assert!(
            diff < 3e-3,
            "Flat vs Paged BF16 decode step {step} (pos={pos}, topk={topk}) mismatch: max_diff={diff}"
        );
        assert_eq!(
            argmax_idx(&flat_step_logits[step]),
            argmax_idx(&got),
            "Argmax mismatch at step {step}"
        );
    }

    // 3. Chunked paged BF16 prefill:
    // (a) [0..7] + [7..12] (crosses T<=8 fused SIMD MoE vs T>8 NAX gather_qmm)
    let mut paged_chunk = create_nemochonk_paged_adapter(&cfg, 16, 16, 8, KvFormat::Bf16).unwrap();
    paged_chunk.begin_request(2).unwrap();
    paged_chunk
        .allocate_suffix_blocks_for(2, prompt.len() as u32)
        .unwrap();
    paged_chunk.record_tokens_for(2, &prompt[..7]).unwrap();
    let mut gdp_chunk = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let _ = forward_prefill_paged(
        &weights,
        &prompt[..7],
        None,
        2,
        0,
        &mut paged_chunk,
        &mut gdp_chunk,
    )
    .unwrap();
    paged_chunk.record_tokens_for(2, &prompt[7..]).unwrap();
    let chunk_out = forward_prefill_paged(
        &weights,
        &prompt[7..],
        None,
        2,
        7,
        &mut paged_chunk,
        &mut gdp_chunk,
    )
    .unwrap();
    let chunk_logits = eval_f32(&chunk_out.last_logits_f32);
    let chunk_diff = max_abs_diff(&p_pre_logits, &chunk_logits);
    let chunk_cos = cosine_sim(&p_pre_logits, &chunk_logits);
    assert!(
        chunk_cos > 0.9999 && chunk_diff < 5e-2,
        "Chunked [0..7]+[7..12] vs single-shot [0..12] mismatch: cos={chunk_cos} max_diff={chunk_diff}"
    );
    assert_eq!(argmax_idx(&p_pre_logits), argmax_idx(&chunk_logits));

    // (b) Exact same-kernel chunked prefill: [0..10] + [10..20] vs single-shot [0..20]
    //     (both chunks have T=10 > 8 -> identical NAX gather_qmm path, verifying GDP continuation!)
    let prompt20: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 128).collect();
    let mut adp_full20 = create_nemochonk_paged_adapter(&cfg, 16, 16, 8, KvFormat::Bf16).unwrap();
    adp_full20.begin_request(20).unwrap();
    adp_full20.allocate_suffix_blocks_for(20, 20).unwrap();
    adp_full20.record_tokens_for(20, &prompt20).unwrap();
    let mut gdp_full20 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let full20_logits = eval_f32(
        &forward_prefill_paged(
            &weights,
            &prompt20,
            None,
            20,
            0,
            &mut adp_full20,
            &mut gdp_full20,
        )
        .unwrap()
        .last_logits_f32,
    );

    let mut adp_chk20 = create_nemochonk_paged_adapter(&cfg, 16, 16, 8, KvFormat::Bf16).unwrap();
    adp_chk20.begin_request(21).unwrap();
    adp_chk20.allocate_suffix_blocks_for(21, 20).unwrap();
    adp_chk20.record_tokens_for(21, &prompt20[..10]).unwrap();
    let mut gdp_chk20 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let _ = forward_prefill_paged(
        &weights,
        &prompt20[..10],
        None,
        21,
        0,
        &mut adp_chk20,
        &mut gdp_chk20,
    )
    .unwrap();
    adp_chk20.record_tokens_for(21, &prompt20[10..]).unwrap();
    let chk20_logits = eval_f32(
        &forward_prefill_paged(
            &weights,
            &prompt20[10..],
            None,
            21,
            10,
            &mut adp_chk20,
            &mut gdp_chk20,
        )
        .unwrap()
        .last_logits_f32,
    );
    let chk20_diff = max_abs_diff(&full20_logits, &chk20_logits);
    assert!(
        chk20_diff < 5e-3,
        "Chunked [0..10]+[10..20] vs single-shot [0..20] mismatch: max_diff={chk20_diff}"
    );
    assert_eq!(argmax_idx(&full20_logits), argmax_idx(&chk20_logits));

    // 4. Paged INT8 (dense <= 16 AND sparse > 16!)
    let mut paged_i8 = create_nemochonk_paged_adapter(&cfg, 16, 16, 8, KvFormat::Int8).unwrap();
    paged_i8.begin_request(3).unwrap();
    paged_i8
        .allocate_suffix_blocks_for(3, prompt.len() as u32)
        .unwrap();
    paged_i8.record_tokens_for(3, &prompt).unwrap();
    let mut gdp_i8 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let i8_pre =
        forward_prefill_paged(&weights, &prompt, None, 3, 0, &mut paged_i8, &mut gdp_i8).unwrap();
    let i8_pre_logits = eval_f32(&i8_pre.last_logits_f32);
    let cos_pre = cosine_sim(&flat_pre_logits, &i8_pre_logits);
    assert!(
        cos_pre > 0.999,
        "Flat BF16 vs Paged INT8 prefill cosine={cos_pre}"
    );
    assert_eq!(argmax_idx(&flat_pre_logits), argmax_idx(&i8_pre_logits));

    for (step, &tok) in decode_tokens.iter().enumerate() {
        let pos = prompt.len() + step;
        paged_i8.record_tokens_for(3, &[tok]).unwrap();
        let out = forward_decode_paged_batched(
            &weights,
            &[&[tok]],
            &[3],
            &[pos],
            &mut paged_i8,
            &mut [&mut gdp_i8],
            false,
        )
        .unwrap();
        let got = eval_f32(&out.logits_f32);
        let cos = cosine_sim(&flat_step_logits[step], &got);
        assert!(
            cos > 0.998,
            "Flat BF16 vs Paged INT8 step {step} (pos={pos}) cosine={cos}"
        );
    }
}

// ============================================================================
// Test 4: Batched Multi-Lane [B=3, K=1] Decode == Serial Decode Parity
// ============================================================================

#[test]
fn test_batched_multilane_decode_equals_serial() {
    let topk = 12usize;
    let cfg = make_synthetic_config(topk, true); // Also exercises residual_in_fp32 = true!
    let weights = make_synthetic_weights(&cfg, 9001);

    // 3 sequences of different lengths: 5 (dense), 11 (crosses topk on step 2), 18 (already sparse!)
    let prompts: [Vec<u32>; 3] = [
        (0..5).map(|i| (i * 5 + 1) % 128).collect(),
        (0..11).map(|i| (i * 9 + 2) % 128).collect(),
        (0..18).map(|i| (i * 13 + 7) % 128).collect(),
    ];
    let step_tokens: [[u32; 4]; 3] = [[12, 34, 56, 78], [21, 43, 65, 87], [9, 19, 29, 39]];

    // Serial flat references
    let mut serial_logits: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for lane in 0..3 {
        let mut fc = NemoChonkFlatCache::new(&cfg).unwrap();
        let _ = forward_flat(&weights, &prompts[lane], None, &mut fc).unwrap();
        for &tok in &step_tokens[lane] {
            let out = forward_flat(&weights, &[tok], None, &mut fc).unwrap();
            serial_logits[lane].push(eval_f32(&out.last_logits_f32));
        }
    }

    // Paged prefill each lane, then batched [B=3, K=1] decode 4 steps.
    let mut adapter = create_nemochonk_paged_adapter(&cfg, 32, 32, 8, KvFormat::Bf16).unwrap();
    let seq_ids = [10u32, 20u32, 30u32];
    let mut gdp_states = [
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
    ];
    for lane in 0..3 {
        let sid = seq_ids[lane];
        adapter.begin_request(sid).unwrap();
        adapter
            .allocate_suffix_blocks_for(sid, prompts[lane].len() as u32)
            .unwrap();
        adapter.record_tokens_for(sid, &prompts[lane]).unwrap();
        let _ = forward_prefill_paged(
            &weights,
            &prompts[lane],
            None,
            sid,
            0,
            &mut adapter,
            &mut gdp_states[lane],
        )
        .unwrap();
    }

    for step in 0..4 {
        let t0 = [step_tokens[0][step]];
        let t1 = [step_tokens[1][step]];
        let t2 = [step_tokens[2][step]];
        let start_pos = [
            prompts[0].len() + step,
            prompts[1].len() + step,
            prompts[2].len() + step,
        ];
        for lane in 0..3 {
            adapter
                .record_tokens_for(seq_ids[lane], &[step_tokens[lane][step]])
                .unwrap();
        }
        let [g0, g1, g2] = &mut gdp_states;
        let out = forward_decode_paged_batched(
            &weights,
            &[&t0, &t1, &t2],
            &seq_ids,
            &start_pos,
            &mut adapter,
            &mut [g0, g1, g2],
            false,
        )
        .unwrap();
        let all_logits = eval_f32(&out.logits_f32);
        let v = cfg.vocab_size;
        assert_eq!(all_logits.len(), 3 * v);
        for lane in 0..3 {
            let lane_logits = &all_logits[lane * v..(lane + 1) * v];
            let diff = max_abs_diff(&serial_logits[lane][step], lane_logits);
            assert!(
                diff < 3e-3,
                "Batched vs serial decode mismatch lane={lane} step={step}: max_diff={diff}"
            );
            assert_eq!(
                argmax_idx(&serial_logits[lane][step]),
                argmax_idx(lane_logits)
            );
        }
    }
}

// ============================================================================
// Test 5: Multi-Row [B=2, K=4] MTP Verify + GDP State Tape Rollback + MTP Draft
// ============================================================================

#[test]
fn test_mtp_verify_multi_row_gdp_tape_rollback_and_propose() {
    let cfg = make_synthetic_config(16, false);
    let weights = make_synthetic_weights(&cfg, 4242);

    let prompts: [Vec<u32>; 2] = [
        vec![1, 5, 9, 13, 17, 21, 25],
        vec![2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50],
    ];
    let verify_cands: [[u32; 4]; 2] = [[31, 32, 33, 34], [61, 62, 63, 64]];
    // Lane 0 accepts 2 of 4 ([31, 32]); lane 1 accepts 3 of 4 ([61, 62, 63]).
    let accepted = [2usize, 3usize];
    let followup: [[u32; 2]; 2] = [[71, 72], [81, 82]];

    // Serial references:
    // (a) Full 4-token candidate sequence for verify-logit parity
    // (b) Accepted prefix + followup tokens for post-rollback parity!
    let mut ref_verify: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
    let mut ref_post_rollback: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
    for lane in 0..2 {
        let mut fc_full = NemoChonkFlatCache::new(&cfg).unwrap();
        let _ = forward_flat(&weights, &prompts[lane], None, &mut fc_full).unwrap();
        for &tok in &verify_cands[lane] {
            let out = forward_flat(&weights, &[tok], None, &mut fc_full).unwrap();
            ref_verify[lane].push(eval_f32(&out.last_logits_f32));
        }

        let mut fc_acc = NemoChonkFlatCache::new(&cfg).unwrap();
        let _ = forward_flat(&weights, &prompts[lane], None, &mut fc_acc).unwrap();
        for &tok in &verify_cands[lane][..accepted[lane]] {
            let _ = forward_flat(&weights, &[tok], None, &mut fc_acc).unwrap();
        }
        for &tok in &followup[lane] {
            let out = forward_flat(&weights, &[tok], None, &mut fc_acc).unwrap();
            ref_post_rollback[lane].push(eval_f32(&out.last_logits_f32));
        }
    }

    // Paged prefill both lanes, then verify [B=2, K=4] with save_tape = true.
    let mut adapter = create_nemochonk_paged_adapter(&cfg, 32, 32, 8, KvFormat::Bf16).unwrap();
    let seq_ids = [100u32, 200u32];
    let mut gdp_states = [
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
    ];
    for lane in 0..2 {
        let sid = seq_ids[lane];
        adapter.begin_request(sid).unwrap();
        adapter
            .allocate_suffix_blocks_for(sid, prompts[lane].len() as u32)
            .unwrap();
        adapter.record_tokens_for(sid, &prompts[lane]).unwrap();
        let _ = forward_prefill_paged(
            &weights,
            &prompts[lane],
            None,
            sid,
            0,
            &mut adapter,
            &mut gdp_states[lane],
        )
        .unwrap();
    }

    let start_pos = [prompts[0].len(), prompts[1].len()];
    for lane in 0..2 {
        adapter
            .record_tokens_for(seq_ids[lane], &verify_cands[lane])
            .unwrap();
    }
    let [g0, g1] = &mut gdp_states;
    let ver = forward_decode_paged_batched(
        &weights,
        &[&verify_cands[0], &verify_cands[1]],
        &seq_ids,
        &start_pos,
        &mut adapter,
        &mut [g0, g1],
        true,
    )
    .unwrap();
    let ver_logits = eval_f32(&ver.logits_f32);
    let v = cfg.vocab_size;
    for lane in 0..2 {
        for k in 0..4 {
            let got = &ver_logits[(lane * 4 + k) * v..(lane * 4 + k + 1) * v];
            let diff = max_abs_diff(&ref_verify[lane][k], got);
            assert!(
                diff < 3e-3,
                "Verify [B=2,K=4] mismatch lane={lane} k={k}: max_diff={diff}"
            );
        }
    }

    // Roll back rejected tokens on BOTH GDP tape AND PagedKVCacheAdapter!
    let tape = ver.gdp_tape.expect("save_tape=true must return gdp_tape");
    for lane in 0..2 {
        let rejected = (4 - accepted[lane]) as u32;
        adapter
            .rollback_last_tokens_for(seq_ids[lane], rejected)
            .unwrap();
        tape.commit_lane_step(
            lane,
            accepted[lane],
            &mut gdp_states[lane],
            prompts[lane].len() + accepted[lane],
        )
        .unwrap();
    }

    // Now decode 2 followup steps on rolled-back state and assert EXACT parity with serial!
    for step in 0..2 {
        let pos = [
            prompts[0].len() + accepted[0] + step,
            prompts[1].len() + accepted[1] + step,
        ];
        for lane in 0..2 {
            adapter
                .record_tokens_for(seq_ids[lane], &[followup[lane][step]])
                .unwrap();
        }
        let f0 = [followup[0][step]];
        let f1 = [followup[1][step]];
        let [g0, g1] = &mut gdp_states;
        let out = forward_decode_paged_batched(
            &weights,
            &[&f0, &f1],
            &seq_ids,
            &pos,
            &mut adapter,
            &mut [g0, g1],
            false,
        )
        .unwrap();
        let got_all = eval_f32(&out.logits_f32);
        for lane in 0..2 {
            let got = &got_all[lane * v..(lane + 1) * v];
            let diff = max_abs_diff(&ref_post_rollback[lane][step], got);
            assert!(
                diff < 3e-3,
                "Post-rollback mismatch lane={lane} step={step}: max_diff={diff}"
            );
        }
    }

    // Verify MTP state prefill, snapshot-isolated `propose_draft_tokens`, and `truncate`.
    let mut fc = NemoChonkFlatCache::new(&cfg).unwrap();
    let pre = forward_flat(&weights, &prompts[0], None, &mut fc).unwrap();
    let mut mtp_state = NemoChonkMtpState::new(1);
    let n = prompts[0].len();
    let h_pre = pre
        .hidden_h_final
        .slice(&[0, 0], &[(n - 1) as i64, cfg.dim as i64])
        .unwrap();
    let _ = forward_mtp_step(&weights, &prompts[0][1..], &h_pre, &mut mtp_state, true).unwrap();
    assert_eq!(mtp_state.committed_len(), n - 1);

    let h_anchor = pre
        .hidden_h_final
        .slice(&[(n - 1) as i64, 0], &[n as i64, cfg.dim as i64])
        .unwrap();
    let draft = propose_draft_tokens(&weights, 42, &h_anchor, &mtp_state, 3).unwrap();
    assert_eq!(draft.len(), 3);
    // Live committed MTP state must remain untouched by `propose_draft_tokens`!
    assert_eq!(mtp_state.committed_len(), n - 1);

    // Verify `propose_draft_tokens` draft[0] matches single-shot `forward_mtp_step` on shifted full prompt!
    let mut mtp_one_shot = NemoChonkMtpState::new(1);
    let mut shifted = prompts[0][1..].to_vec();
    shifted.push(42);
    let (_, one_shot_logits) = forward_mtp_step(
        &weights,
        &shifted,
        &pre.hidden_h_final,
        &mut mtp_one_shot,
        true,
    )
    .unwrap();
    assert_eq!(draft[0], argmax_idx(&eval_f32(&one_shot_logits)) as u32);
    mtp_one_shot.truncate(n - 1).unwrap();
    assert_eq!(mtp_one_shot.committed_len(), n - 1);
}

// ============================================================================
// Test 6: SafeTensors Streaming Loader Roundtrip (BF16 & MXFP8 + MXFP4)
// ============================================================================

#[test]
fn test_streaming_safetensors_loader_bf16_and_mxfp8() {
    let cfg = make_synthetic_config(16, false);
    let mut rng = Lcg::new(5150);
    let d = cfg.dim as i64;
    let v = cfg.vocab_size as i64;
    let s = cfg.num_residual_streams() as i64;
    let hd = cfg.head_dim as i64;
    let n_heads = cfg.n_heads as i64;
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let dsa_cfg = cfg.dsa.as_ref().unwrap();

    let mut tensors: HashMap<String, MxArray> = HashMap::new();
    tensors.insert("tok_embeddings.weight".into(), rng.bf16(&[v, d], 0.2));
    tensors.insert(
        "wide_residual_readout.read_logit".into(),
        rng.bf16(&[s], 0.3),
    );
    tensors.insert(
        "norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert("output.weight".into(), rng.bf16(&[v, d], 0.15));

    // Helper: emit a BF16 weight + exact power-of-2 qscale_weight [out, in/32] F32.
    let add_scaled =
        |map: &mut HashMap<String, MxArray>, rng: &mut Lcg, base: &str, out_d: i64, in_d: i64| {
            map.insert(format!("{base}.weight"), rng.bf16(&[out_d, in_d], 0.1));
            let qs = vec![0.0078125f32; (out_d * (in_d / 32)) as usize]; // 2^-7 exact pow2
            map.insert(
                format!("{base}.qscale_weight"),
                MxArray::from_float32(&qs, &[out_d, in_d / 32]).unwrap(),
            );
        };

    for &spec in &cfg.blocks {
        let mp = format!("layers.{}", spec.mixer_sublayer);
        tensors.insert(
            format!("{mp}.attention_connection.reader.read_logit"),
            rng.bf16(&[s], 0.2),
        );
        tensors.insert(
            format!("{mp}.attention_connection.writer.write_logit"),
            rng.bf16(&[s], 0.2),
        );
        tensors.insert(
            format!("{mp}.attention_connection.writer.discount.retention_logit"),
            rng.bf16(&[s], 1.5),
        );
        tensors.insert(
            format!("{mp}.attention_norm.weight"),
            MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
        );
        match spec.mixer {
            MixerKind::Gdp => {
                let h = cfg.gdp.n_qk_heads as i64;
                let n_h = cfg.gdp.num_householder as i64;
                let dk = cfg.gdp.qk_head_dim as i64;
                let dv = cfg.gdp.v_head_dim as i64;
                tensors.insert(
                    format!("{mp}.attention.wq.weight"),
                    rng.bf16(&[h * dk, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wk.weight"),
                    rng.bf16(&[h * n_h * dk, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wv.weight"),
                    rng.bf16(&[h * n_h * dv, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wo_gate.weight"),
                    rng.bf16(&[h * dv, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.w_decay.weight"),
                    rng.bf16(&[h, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.w_beta.weight"),
                    rng.bf16(&[h * n_h, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.q_conv1d.weight"),
                    rng.bf16(&[h * dk, 4], 0.1),
                );
                tensors.insert(
                    format!("{mp}.attention.k_conv1d.weight"),
                    rng.bf16(&[h * n_h * dk, 4], 0.1),
                );
                tensors.insert(
                    format!("{mp}.attention.v_conv1d.weight"),
                    rng.bf16(&[h * n_h * dv, 4], 0.1),
                );
                tensors.insert(format!("{mp}.attention.decay.A_log"), rng.bf16(&[h], 0.5));
                tensors.insert(format!("{mp}.attention.decay.dt_bias"), rng.bf16(&[h], 0.3));
                tensors.insert(
                    format!("{mp}.attention.o_norm.weight"),
                    MxArray::ones(&[h * dv], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{mp}.attention.wo.weight"),
                    rng.bf16(&[d, h * dv], 0.05),
                );
            }
            MixerKind::Dsa => {
                add_scaled(
                    &mut tensors,
                    &mut rng,
                    &format!("{mp}.attention.wq"),
                    n_heads * hd,
                    d,
                );
                add_scaled(&mut tensors, &mut rng, &format!("{mp}.attention.wk"), hd, d);
                add_scaled(&mut tensors, &mut rng, &format!("{mp}.attention.wv"), hd, d);
                add_scaled(
                    &mut tensors,
                    &mut rng,
                    &format!("{mp}.attention.wo"),
                    d,
                    n_heads * hd,
                );
                if spec.has_indexer() {
                    let id = dsa_cfg.head_dim as i64;
                    let ih = dsa_cfg.n_heads as i64;
                    tensors.insert(
                        format!("{mp}.attention.indexer.q_input_norm.weight"),
                        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
                    );
                    tensors.insert(
                        format!("{mp}.attention.indexer.q_input_norm.bias"),
                        MxArray::zeros(&[d], Some(DType::BFloat16)).unwrap(),
                    );
                    add_scaled(
                        &mut tensors,
                        &mut rng,
                        &format!("{mp}.attention.indexer.wq_b"),
                        ih * id,
                        d,
                    );
                    tensors.insert(
                        format!("{mp}.attention.indexer.wk.weight"),
                        rng.bf16(&[id, d], 0.05),
                    );
                    tensors.insert(
                        format!("{mp}.attention.indexer.weights_proj.weight"),
                        rng.bf16(&[ih, d], 0.05),
                    );
                    tensors.insert(
                        format!("{mp}.attention.indexer.k_norm.weight"),
                        MxArray::ones(&[id], Some(DType::BFloat16)).unwrap(),
                    );
                    tensors.insert(
                        format!("{mp}.attention.indexer.k_norm.bias"),
                        MxArray::zeros(&[id], Some(DType::BFloat16)).unwrap(),
                    );
                }
            }
        }
        match spec.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                let fp = format!("layers.{}", spec.ffn_sublayer.unwrap());
                tensors.insert(
                    format!("{fp}.ffn_connection.reader.read_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{fp}.ffn_connection.writer.write_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{fp}.ffn_connection.writer.discount.retention_logit"),
                    rng.bf16(&[s], 1.5),
                );
                tensors.insert(
                    format!("{fp}.ffn_norm.weight"),
                    MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
                );
                add_scaled(
                    &mut tensors,
                    &mut rng,
                    &format!("{fp}.ffn.ffn.w1"),
                    cfg.hidden_dim as i64,
                    d,
                );
                add_scaled(
                    &mut tensors,
                    &mut rng,
                    &format!("{fp}.ffn.ffn.w2"),
                    d,
                    cfg.hidden_dim as i64,
                );
            }
            FfnKind::Moe => {
                let d_lat = moe_cfg.expert_latent_dim as i64;
                let i_exp = moe_cfg.expert_hidden_dim as i64;
                tensors.insert(
                    format!("{mp}.ffn_connection.reader.read_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{mp}.ffn_connection.writer.write_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{mp}.ffn_connection.writer.discount.retention_logit"),
                    rng.bf16(&[s], 1.5),
                );
                tensors.insert(
                    format!("{mp}.ffn_norm.weight"),
                    MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{mp}.shortcut_moe_reader.read_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{mp}.shortcut_moe_pre_norm.weight"),
                    MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{mp}.gate.weight"),
                    rng.bf16(&[moe_cfg.num_experts as i64, d], 0.1),
                );
                tensors.insert(
                    format!("{mp}.router_biases"),
                    rng.f32(&[moe_cfg.num_experts as i64], -0.1, 0.1),
                );
                tensors.insert(
                    format!("{mp}.routed_expert_down_proj.weight"),
                    rng.bf16(&[d_lat, d], 0.06),
                );
                tensors.insert(
                    format!("{mp}.routed_expert_norm.weight"),
                    MxArray::ones(&[d_lat], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{mp}.routed_expert_up_proj.weight"),
                    rng.bf16(&[d, d_lat], 0.06),
                );
                for e in 0..moe_cfg.num_experts {
                    let w1_bytes: Vec<u8> = (0..(i_exp * (d_lat / 2)) as usize)
                        .map(|_| (rng.next_u32() & 0xFF) as u8)
                        .collect();
                    let w1_sc: Vec<u8> = vec![121u8; (i_exp * (d_lat / 32)) as usize];
                    let w2_bytes: Vec<u8> = (0..(d_lat * (i_exp / 2)) as usize)
                        .map(|_| (rng.next_u32() & 0xFF) as u8)
                        .collect();
                    let w2_sc: Vec<u8> = vec![121u8; (d_lat * (i_exp / 32)) as usize];
                    tensors.insert(
                        format!("{mp}.experts.{e}.w1.weight"),
                        MxArray::from_uint8(&w1_bytes, &[i_exp, d_lat / 2]).unwrap(),
                    );
                    tensors.insert(
                        format!("{mp}.experts.{e}.w1.weight_scale"),
                        MxArray::from_uint8(&w1_sc, &[i_exp, d_lat / 32]).unwrap(),
                    );
                    tensors.insert(
                        format!("{mp}.experts.{e}.w2.weight"),
                        MxArray::from_uint8(&w2_bytes, &[d_lat, i_exp / 2]).unwrap(),
                    );
                    tensors.insert(
                        format!("{mp}.experts.{e}.w2.weight_scale"),
                        MxArray::from_uint8(&w2_sc, &[d_lat, i_exp / 32]).unwrap(),
                    );
                }
                add_scaled(
                    &mut tensors,
                    &mut rng,
                    &format!("{mp}.shared_experts.w1"),
                    i_exp,
                    d,
                );
                add_scaled(
                    &mut tensors,
                    &mut rng,
                    &format!("{mp}.shared_experts.w2"),
                    d,
                    i_exp,
                );
            }
        }
    }

    let tmp_dir_mxfp8 = std::env::temp_dir().join(format!(
        "nemochonk_loader_test_mxfp8_{}",
        std::process::id()
    ));
    let tmp_dir_bf16 =
        std::env::temp_dir().join(format!("nemochonk_loader_test_bf16_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir_mxfp8);
    let _ = std::fs::remove_dir_all(&tmp_dir_bf16);
    std::fs::create_dir_all(&tmp_dir_mxfp8).unwrap();
    std::fs::create_dir_all(&tmp_dir_bf16).unwrap();

    let cfg_bytes = serde_json::to_vec_pretty(&cfg).unwrap();
    std::fs::write(tmp_dir_mxfp8.join("params.json"), &cfg_bytes).unwrap();
    std::fs::write(tmp_dir_bf16.join("params.json"), &cfg_bytes).unwrap();

    // Build the unscaled clone BEFORE calling `save_safetensors`, which drains its `&mut HashMap`.
    let mut unscaled_tensors: HashMap<String, MxArray> = tensors
        .iter()
        .filter(|(k, _)| !k.ends_with(".qscale_weight"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    // Save scaled checkpoint (auto-packs projections with qscale_weight to MXFP8).
    save_safetensors(tmp_dir_mxfp8.join("model.safetensors"), &mut tensors, None).unwrap();

    // Save unscaled checkpoint (omits qscale_weight -> auto-keeps BF16).
    save_safetensors(
        tmp_dir_bf16.join("model.safetensors"),
        &mut unscaled_tensors,
        None,
    )
    .unwrap();

    let (loaded_cfg, _) = load_config_from_dir(&tmp_dir_mxfp8).unwrap();
    assert_eq!(loaded_cfg.num_blocks(), cfg.num_blocks());

    let w_bf16 = NemoChonkWeights::load_from_dir(
        &tmp_dir_bf16,
        &loaded_cfg,
        &NemoChonkWeightLoadOptions {
            load_mtp: false,
            load_vision: false,
        },
    )
    .unwrap();
    assert!(!w_bf16.trunk_mxfp8);
    assert!(w_bf16.resident_bytes > 0);

    let w_mxfp8 = NemoChonkWeights::load_from_dir(
        &tmp_dir_mxfp8,
        &loaded_cfg,
        &NemoChonkWeightLoadOptions {
            load_mtp: false,
            load_vision: false,
        },
    )
    .unwrap();
    assert!(w_mxfp8.trunk_mxfp8);
    assert_ne!(
        w_bf16.checkpoint_fingerprint,
        w_mxfp8.checkpoint_fingerprint
    );
    assert!(w_mxfp8.resident_bytes < w_bf16.resident_bytes);

    let prompt = [1u32, 7, 13, 19, 25, 31];
    let mut fc_bf16 = NemoChonkFlatCache::new(&loaded_cfg).unwrap();
    let mut fc_mxfp8 = NemoChonkFlatCache::new(&loaded_cfg).unwrap();
    let out_bf16 = eval_f32(
        &forward_flat(&w_bf16, &prompt, None, &mut fc_bf16)
            .unwrap()
            .last_logits_f32,
    );
    let out_mxfp8 = eval_f32(
        &forward_flat(&w_mxfp8, &prompt, None, &mut fc_mxfp8)
            .unwrap()
            .last_logits_f32,
    );
    let cos = cosine_sim(&out_bf16, &out_mxfp8);
    assert!(
        cos > 0.99,
        "Loaded unscaled BF16 vs auto-MXFP8 trunk cosine too low: {cos}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir_mxfp8);
    let _ = std::fs::remove_dir_all(&tmp_dir_bf16);
}

// ============================================================================
// Test 7: Vision Preprocessing + Channel-Major PatchMerger + ViT + [IMG] Merge
// ============================================================================

#[test]
fn test_vision_encoder_synthetic_and_channel_major_patch_merger() {
    let vcfg = VisionEncoderConfig {
        image_token_id: 10,
        image_break_token_id: 12,
        image_end_token_id: 13,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        mm_projector_id: "patch_merge".to_string(),
        spatial_merge_size: 2,
        hidden_size: 16,
        num_channels: 3,
        image_size: 1540,
        max_image_size: 1540,
        patch_size: 14,
        rope_theta: 10_000.0,
        add_pre_mm_projector_layer_norm: false,
        adapter_bias: false,
        projector_gelu_tanh_approximate: true,
    };

    // 1. Exact solid 56x28 image -> 2x1 tokens, exact CLIP values.
    let solid = RgbImage::from_pixel(56, 28, Rgb([200, 50, 50]));
    let (img_arr, wt, ht) =
        preprocess_mistral_dynamic_image(&DynamicImage::ImageRgb8(solid), &vcfg).unwrap();
    assert_eq!((wt, ht), (2, 1));
    assert_eq!(img_arr.shape().unwrap().as_ref(), &[1, 3, 28, 56]);
    let vals = eval_f32(&img_arr);
    let hw = 28 * 56;
    let exp_r = (200.0 / 255.0 - MISTRAL_IMAGE_MEAN[0]) / MISTRAL_IMAGE_STD[0];
    let exp_g = (50.0 / 255.0 - MISTRAL_IMAGE_MEAN[1]) / MISTRAL_IMAGE_STD[1];
    let exp_b = (50.0 / 255.0 - MISTRAL_IMAGE_MEAN[2]) / MISTRAL_IMAGE_STD[2];
    assert!((vals[0] - exp_r).abs() < 1e-5);
    assert!((vals[hw] - exp_g).abs() < 1e-5);
    assert!((vals[2 * hw] - exp_b).abs() < 1e-5);

    // 2. Transparent RGBA pixel composites over white (255, 255, 255).
    let transparent = RgbaImage::from_pixel(28, 28, Rgba([10, 20, 30, 0]));
    let (tr_arr, tw, th) =
        preprocess_mistral_dynamic_image(&DynamicImage::ImageRgba8(transparent), &vcfg).unwrap();
    assert_eq!((tw, th), (1, 1));
    let tr_vals = eval_f32(&tr_arr);
    let exp_white_r = (1.0 - MISTRAL_IMAGE_MEAN[0]) / MISTRAL_IMAGE_STD[0];
    assert!((tr_vals[0] - exp_white_r).abs() < 1e-5);

    // 3. Oversized image downscales cleanly within max_image_size = 1540.
    let (ow, oh) = vcfg.image_grid_size(3080, 1540).unwrap();
    assert_eq!((ow, oh), (55, 28));

    // 4. Channel-major `PatchMerger` check:
    //    With 0 transformer layers, patch_conv outputs distinct per-patch vectors
    //    [Hp=2, Wp=4, D=4] (from a 56x28 image -> 2 merged tokens, each of width 4*4 = 16).
    //    We set patch_merger_w = I_16, adapter_w_in = I_16, adapter_w_out = I_16,
    //    and check that the 4 spatial sub-patches for channel c=0 occupy indices [0,1,2,3]
    //    (channel-major: [c, kh, kw]), NOT [0,4,8,12] (spatial-major: [kh, kw, c])!
    let dv = 4i64;
    let p = 2usize; // tiny patch size for exact analytical verification
    let vcfg_probe = VisionEncoderConfig {
        patch_size: p,
        spatial_merge_size: 2,
        hidden_size: dv as usize,
        num_attention_heads: 1,
        num_hidden_layers: 0,
        intermediate_size: 8,
        add_pre_mm_projector_layer_norm: false,
        projector_gelu_tanh_approximate: false,
        ..vcfg.clone()
    };
    // Input image [1, 3, 4, 4] -> Hp=2, Wp=2 -> 1 merged token of width dv * 4 = 16.
    // Make patch (r, c) have distinct positive constant value (r*2 + c + 1) in channel 0, 0 elsewhere.
    let mut probe_chw = vec![0.0f32; 3 * 4 * 4];
    for r in 0..2 {
        for c in 0..2 {
            let val = (r * 2 + c + 1) as f32;
            for py in 0..2 {
                for px in 0..2 {
                    probe_chw[(r * 2 + py) * 4 + (c * 2 + px)] = val;
                }
            }
        }
    }
    let probe_img = MxArray::from_float32(&probe_chw, &[1, 3, 4, 4]).unwrap();
    // patch_conv_w_flat [dv=4, 2*2*3=12]: row 0 reads top-left pixel of channel 0 (index 0),
    // row 1 reads 2*index 0, etc. Wait: ln_pre divides by RMS across dv channels!
    // To produce distinct channel values after ln_pre, set row d to weight [1, 2, 3, 4] on index 0.
    let mut conv_w = vec![0.0f32; (dv as usize) * 12];
    for d_i in 0..(dv as usize) {
        conv_w[d_i * 12] = (d_i + 1) as f32;
    }
    // Identity 16x16 for patch_merger_w and adapter matrices, scaled so GELU(x) ~ x for large positive x.
    let mut eye16 = vec![0.0f32; 16 * 16];
    for i in 0..16 {
        eye16[i * 16 + i] = 1.0;
    }
    let eye_arr = MxArray::from_float32(&eye16, &[16, 16])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let probe_weights = NemoChonkVisionWeights {
        patch_conv_w_flat: MxArray::from_float32(&conv_w, &[dv, 12])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
        // ln_pre weight = [1, 10, 100, 1000] -> every channel has distinct magnitude!
        ln_pre_w: MxArray::from_float32(&[1.0, 10.0, 100.0, 1000.0], &[dv])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
        layers: Vec::new(),
        pre_mm_projector_norm_w: None,
        patch_merger_w: eye_arr.clone(),
        adapter_w_in: eye_arr.clone(),
        adapter_w_in_b: None,
        adapter_w_out: eye_arr,
        adapter_w_out_b: None,
    };
    let merged_out = encode_images(&probe_weights, &vcfg_probe, 1e-5, &[probe_img]).unwrap();
    assert_eq!(merged_out[0].shape().unwrap().as_ref(), &[1, 16]);
    let mvals = eval_f32(&merged_out[0]);
    // Because ln_pre_w = [1, 10, 100, 1000], channel 0 values are ~O(0.4), channel 1 ~O(7),
    // channel 2 ~O(110), channel 3 ~O(1500).
    // Under CHANNEL-MAJOR layout [c, kh, kw]:
    //   indices 0..4 are all channel 0 (< 2.0)
    //   indices 4..8 are all channel 1 (in 2.0..30.0)
    //   indices 8..12 are all channel 2 (in 30.0..300.0)
    //   indices 12..16 are all channel 3 (> 300.0)!
    for (i, &val) in mvals.iter().enumerate().take(4) {
        assert!(val < 2.0, "expected ch0 at idx {i}, got {val}");
    }
    for (i, &val) in mvals.iter().enumerate().take(8).skip(4) {
        assert!(
            val > 2.0 && val < 30.0,
            "expected ch1 at idx {i}, got {val}"
        );
    }
    for (i, &val) in mvals.iter().enumerate().take(12).skip(8) {
        assert!(
            val > 30.0 && val < 300.0,
            "expected ch2 at idx {i}, got {val}"
        );
    }
    for (i, &val) in mvals.iter().enumerate().take(16).skip(12) {
        assert!(val > 300.0, "expected ch3 at idx {i}, got {val}");
    }

    // 5. Full 1-layer synthetic ViT forward + `merge_image_embeddings`
    let mut rng = Lcg::new(2025);
    let dv_v = vcfg.hidden_size as i64;
    let iv_v = vcfg.intermediate_size as i64;
    let d_text = 32i64;
    let vit_weights = NemoChonkVisionWeights {
        patch_conv_w_flat: rng.bf16(&[dv_v, (14 * 14 * 3) as i64], 0.05),
        ln_pre_w: MxArray::ones(&[dv_v], Some(DType::BFloat16)).unwrap(),
        layers: vec![NemoChonkVisionLayerWeights {
            attention_norm_w: MxArray::ones(&[dv_v], Some(DType::BFloat16)).unwrap(),
            wqkv: rng.bf16(&[3 * dv_v, dv_v], 0.08),
            wo: rng.bf16(&[dv_v, dv_v], 0.08),
            ffn_norm_w: MxArray::ones(&[dv_v], Some(DType::BFloat16)).unwrap(),
            w13: rng.bf16(&[2 * iv_v, dv_v], 0.08),
            w2: rng.bf16(&[dv_v, iv_v], 0.08),
        }],
        pre_mm_projector_norm_w: Some(MxArray::ones(&[dv_v], Some(DType::BFloat16)).unwrap()),
        patch_merger_w: rng.bf16(&[dv_v, dv_v * 4], 0.05),
        adapter_w_in: rng.bf16(&[d_text, dv_v], 0.08),
        adapter_w_in_b: None,
        adapter_w_out: rng.bf16(&[d_text, d_text], 0.08),
        adapter_w_out_b: None,
    };
    let vis_outs = encode_images(&vit_weights, &vcfg, 1e-5, &[img_arr]).unwrap();
    assert_eq!(vis_outs.len(), 1);
    assert_eq!(vis_outs[0].shape().unwrap().as_ref(), &[2, d_text]);

    // Merge into `[1, 3, 10, 10, 13, 4]` (2 `[IMG]` tokens at positions 2 and 3).
    let text_embeds = MxArray::zeros(&[6, d_text], Some(DType::BFloat16)).unwrap();
    let merged =
        merge_image_embeddings(&[1, 3, 10, 10, 13, 4], &text_embeds, &vis_outs, 10).unwrap();
    let merged_f32 = eval_f32(&merged);
    let vis_f32 = eval_f32(&vis_outs[0]);
    let dt = d_text as usize;
    // Text slots stay 0; [IMG] slots equal vis_outs!
    assert_eq!(max_abs_diff(&merged_f32[0..dt], &vec![0.0; dt]), 0.0);
    assert_eq!(max_abs_diff(&merged_f32[dt..2 * dt], &vec![0.0; dt]), 0.0);
    assert_eq!(max_abs_diff(&merged_f32[2 * dt..4 * dt], &vis_f32), 0.0);
    assert_eq!(
        max_abs_diff(&merged_f32[4 * dt..6 * dt], &vec![0.0; 2 * dt]),
        0.0
    );
}

// ============================================================================
// Test 8: Compact GDP Residency Across Multiple Batched Verify Waves (Fix 3)
// ============================================================================

#[test]
fn test_gdp_tape_and_scatter_batch_compact_residency() {
    // 8 GDP layers, H=16, d_v=64, d_k=128 -> 1 single state = 8 * 16*64*128*4 = 4 MiB (+ conv ~48 KiB).
    // A [B=4, K=4] verify tape is ~64 MiB per wave -> 6 waves would pin ~384 MiB if slices
    // retained parent tape buffers instead of copying into compact standalone Metal buffers!
    let mut cfg = make_synthetic_config(16, false);
    cfg.hybrid_layer_pattern = "MMMMMMMM".to_string();
    cfg.n_layers = 8;
    cfg.dsa = None;
    cfg.gdp.n_qk_heads = 16;
    cfg.gdp.n_v_heads = 16;
    cfg.gdp.qk_head_dim = 128;
    cfg.gdp.v_head_dim = 64;
    cfg.finalize_and_validate().unwrap();
    let num_gdp = cfg.num_gdp_layers();
    assert_eq!(num_gdp, 8);

    let b = 4i64;
    let k = 4i64;
    let h = cfg.gdp.n_qk_heads as i64;
    let dv = cfg.gdp.v_head_dim as i64;
    let dk = cfg.gdp.qk_head_dim as i64;
    let c_conv = cfg.gdp.conv_channels() as i64;

    synchronize_and_clear_cache();
    let baseline_mem = get_active_memory();

    let waves = 6usize;
    let mut parked_snapshots: Vec<NemoChonkRecurrentState> = Vec::with_capacity(waves);
    let mut expected_vals: Vec<f32> = Vec::with_capacity(waves);

    let n_h = cfg.gdp.num_householder as i64;
    let mut g_beta_vals = vec![0.0f32; (b * k * h * (1 + n_h)) as usize];
    for idx in 0..(b * k * h) as usize {
        // decay = 1.0, beta[0..n_h] = 0.0 -> identity replay preserves `rec_state_in` exactly!
        g_beta_vals[idx * (1 + n_h as usize)] = 1.0;
    }

    for w in 0..waves {
        let lane = w % (b as usize);
        let keep_steps = 1 + (w % (k as usize));
        let fill_val = (w + 1) as f32 * 0.25;
        let mut layers = Vec::with_capacity(num_gdp);
        for _ in 0..num_gdp {
            let mut rec_states_in = Vec::with_capacity(b as usize);
            let mut conv_states_in = Vec::with_capacity(b as usize);
            for _ in 0..(b as usize) {
                let r_lane = MxArray::full(
                    &[h, dv, dk],
                    napi::Either::A(f64::from(fill_val)),
                    Some(DType::Float32),
                )
                .unwrap();
                let c_lane = MxArray::full(
                    &[3, c_conv],
                    napi::Either::A(f64::from(fill_val)),
                    Some(DType::BFloat16),
                )
                .unwrap();
                r_lane.eval();
                c_lane.eval();
                rec_states_in.push(r_lane);
                conv_states_in.push(c_lane);
            }
            let k_hat_tape = MxArray::zeros(&[b, k, h, n_h, dk], Some(DType::Float32)).unwrap();
            let v_tape = MxArray::zeros(&[b, k, h, n_h, dv], Some(DType::Float32)).unwrap();
            let g_beta_tape = MxArray::from_float32(&g_beta_vals, &[b, k, h, 1 + n_h]).unwrap();
            let c_all = c_conv + h * dv;
            let qkv_gate = MxArray::full(
                &[b, k, c_all],
                napi::Either::A(f64::from(fill_val)),
                Some(DType::BFloat16),
            )
            .unwrap();
            k_hat_tape.eval();
            v_tape.eval();
            g_beta_tape.eval();
            qkv_gate.eval();
            layers.push(NemoChonkGdpDeferredLayerTape {
                rec_states_in,
                conv_states_in,
                k_hat_tape,
                v_tape,
                g_beta_tape,
                qkv_gate,
            });
        }
        let tape = NemoChonkGdpDeferredTape { layers };
        let mut snap = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        tape.commit_lane_step(lane, keep_steps, &mut snap, 32 * (w + 1))
            .unwrap();
        for l in &snap.layers {
            l.rec_state.eval();
            l.conv_state.eval();
        }
        drop(tape);
        parked_snapshots.push(snap);
        expected_vals.push(fill_val);
    }

    // Also exercise `scatter_batch` with B=4 retaining only lane 0 across 2 waves.
    let mut scattered_kept: Vec<NemoChonkRecurrentState> = Vec::with_capacity(2);
    for w in 0..2 {
        let fill_val = 2.0 + w as f32;
        let mut rec_b = Vec::with_capacity(num_gdp);
        let mut conv_b = Vec::with_capacity(num_gdp);
        for _ in 0..num_gdp {
            let rec = MxArray::full(
                &[b, h, dv, dk],
                napi::Either::A(f64::from(fill_val)),
                Some(DType::Float32),
            )
            .unwrap();
            let conv = MxArray::full(
                &[b, 3, c_conv],
                napi::Either::A(f64::from(fill_val)),
                Some(DType::BFloat16),
            )
            .unwrap();
            rec.eval();
            conv.eval();
            rec_b.push(rec);
            conv_b.push(conv);
        }
        let mut d0 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        let mut d1 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        let mut d2 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        let mut d3 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        NemoChonkRecurrentState::scatter_batch(
            &mut [&mut d0, &mut d1, &mut d2, &mut d3],
            &conv_b,
            &rec_b,
            &[10, 20, 30, 40],
        )
        .unwrap();
        for l in &d0.layers {
            l.rec_state.eval();
            l.conv_state.eval();
        }
        drop((rec_b, conv_b, d1, d2, d3));
        scattered_kept.push(d0);
    }

    synchronize_and_clear_cache();
    let after_mem = get_active_memory();
    let delta_bytes = (after_mem - baseline_mem).max(0.0);

    // Compact retained bytes: (6 parked + 2 scattered) * ~4.05 MiB ~= 32.4 MiB.
    // Un-copied parent tapes would pin 6 * 64 MiB + 2 * 16 MiB ~= 416 MiB!
    let one_state_bytes = (num_gdp as f64) * ((h * dv * dk * 4 + 3 * c_conv * 2) as f64);
    let expected_compact_bytes = ((waves + 2) as f64) * one_state_bytes;
    assert!(
        delta_bytes < expected_compact_bytes * 2.5,
        "GDP snapshots pinned parent verify tapes! active_mem_delta={:.1} MiB, expected compact ~{:.1} MiB (un-copied tapes would be ~{:.1} MiB)",
        delta_bytes / (1024.0 * 1024.0),
        expected_compact_bytes / (1024.0 * 1024.0),
        ((waves * (b * k) as usize + 2 * b as usize) as f64 * one_state_bytes) / (1024.0 * 1024.0),
    );

    // Verify retained snapshot numerical contents are intact.
    for (snap, &exp) in parked_snapshots.iter().zip(expected_vals.iter()) {
        let vals = eval_f32(
            &snap.layers[0]
                .rec_state
                .slice(&[0, 0, 0], &[1, 1, 4])
                .unwrap(),
        );
        assert_eq!(vals, vec![exp; 4]);
    }
    let sc0 = eval_f32(
        &scattered_kept[0].layers[0]
            .rec_state
            .slice(&[0, 0, 0], &[1, 1, 4])
            .unwrap(),
    );
    assert_eq!(sc0, vec![2.0; 4]);
}

// ============================================================================
// Test 9: Flat DSA Step-256 Slab Growth, O(1) Rollback, & Speculative Overlay
// ============================================================================

#[test]
fn test_flat_dsa_cache_slab_growth_rollback_and_overlay_parity() {
    // 1. Direct slab-growth (>256 tokens), O(1) rollback, and non-mutating overlay check.
    let mut rng = Lcg::new(909);
    let mut layer = NemoChonkFlatDsaLayerCache::new();
    assert_eq!(layer.len(), 0);
    assert_eq!(layer.capacity(), 0);

    let all_k = rng.bf16(&[300, 256], 0.5);
    let all_v = rng.bf16(&[300, 256], 0.5);
    let all_ki = rng.bf16(&[300, 128], 0.5);
    // Append in mixed chunk + single-token steps crossing the 256-token slab boundary.
    let mut pos = 0usize;
    let chunks = [64usize, 100, 92, 1, 1, 42]; // sum = 300; crosses 256 on the 4th append!
    for &sz in &chunks {
        let k = all_k.slice_axis(0, pos as i64, (pos + sz) as i64).unwrap();
        let v = all_v.slice_axis(0, pos as i64, (pos + sz) as i64).unwrap();
        let ki = all_ki.slice_axis(0, pos as i64, (pos + sz) as i64).unwrap();
        layer.append(&k, &v, Some(&ki)).unwrap();
        pos += sz;
    }
    assert_eq!(layer.len(), 300);
    assert_eq!(layer.base_len(), 300);
    assert_eq!(layer.overlay_len(), 0);
    assert!(!layer.is_overlay());
    assert_eq!(layer.capacity(), 2 * FLAT_DSA_CACHE_STEP); // 512

    // O(1) rollback to 200 tokens keeps slab capacity 512 and exact prefix rows.
    layer.truncate(200).unwrap();
    assert_eq!(layer.len(), 200);
    assert_eq!(layer.base_len(), 200);
    assert_eq!(layer.capacity(), 2 * FLAT_DSA_CACHE_STEP);

    // Speculative snapshot appends 3 draft tokens strictly into overlay without mutating base.
    let mut snap = layer.clone_snapshot();
    assert!(snap.is_overlay());
    assert_eq!(snap.base_len(), 200);
    assert_eq!(snap.overlay_len(), 0);
    for d in 0..3 {
        let row = (200 + d) as i64;
        let k = all_k.slice_axis(0, row, row + 1).unwrap();
        let v = all_v.slice_axis(0, row, row + 1).unwrap();
        let ki = all_ki.slice_axis(0, row, row + 1).unwrap();
        snap.append(&k, &v, Some(&ki)).unwrap();
    }
    assert_eq!(snap.base_len(), 200);
    assert_eq!(snap.overlay_len(), 3);
    assert_eq!(snap.len(), 203);
    assert_eq!(layer.len(), 200);
    assert_eq!(layer.overlay_len(), 0);

    // Verify base rows [0..200] match original `all_k` bit-for-bit.
    let (base_k, _) = layer.active_base_kv().unwrap().unwrap();
    assert_eq!(
        max_abs_diff(
            &eval_f32(&base_k),
            &eval_f32(&all_k.slice_axis(0, 0, 200).unwrap()),
        ),
        0.0
    );

    // 2. End-to-end forward parity of split base+overlay vs contiguous flat cache in BOTH
    //    dense (`total_len <= topk`) AND sparse (`total_len > topk`, Full + Shared DSA) regimes!
    for &(label, topk, prefill_len) in &[("dense", 32usize, 10usize), ("sparse", 16usize, 24usize)]
    {
        let cfg = make_synthetic_config(topk, false);
        let weights = make_synthetic_weights(&cfg, 910 + topk as u64);
        let prompt: Vec<u32> = (0..prefill_len)
            .map(|i| ((i * 5 + 3) % 128) as u32)
            .collect();
        let draft_toks = [11u32, 27, 43];

        // Reference: contiguous committed flat cache (no overlay).
        let mut ref_cache = NemoChonkFlatCache::new(&cfg).unwrap();
        let ref_pre = forward_flat(&weights, &prompt, None, &mut ref_cache).unwrap();

        // Test subject: snapshot (read-only base + tiny overlay) after the same prefill.
        let mut ov_cache = NemoChonkFlatCache::new(&cfg).unwrap();
        let _ = forward_flat(&weights, &prompt, None, &mut ov_cache).unwrap();
        let mut ov_snap = ov_cache.clone_snapshot();
        assert!(ov_snap.dsa.iter().all(|l| l.is_overlay()));

        for (step, &tok) in draft_toks.iter().enumerate() {
            let ref_out = forward_flat(&weights, &[tok], None, &mut ref_cache).unwrap();
            let ov_out = forward_flat(&weights, &[tok], None, &mut ov_snap).unwrap();
            let ref_logits = eval_f32(&ref_out.last_logits_f32);
            let ov_logits = eval_f32(&ov_out.last_logits_f32);
            let diff = max_abs_diff(&ref_logits, &ov_logits);
            let cos = cosine_sim(&ref_logits, &ov_logits);
            let limit = if label == "sparse" { 1e-3 } else { 2.5e-2 };
            assert!(
                diff < limit && cos > 0.9999,
                "Flat overlay vs contiguous mismatch ({label} step={step}): max_diff={diff} cos={cos}"
            );
            assert_eq!(
                argmax_idx(&ref_logits),
                argmax_idx(&ov_logits),
                "Flat overlay argmax mismatch ({label} step={step})"
            );
        }
        // Committed base cache must remain untouched at `prefill_len`.
        assert_eq!(ov_cache.offset, prefill_len);
        assert!(ov_cache.dsa.iter().all(|l| l.overlay_len() == 0));

        // Also check MTP draft rollout via `propose_draft_tokens` (uses `clone_snapshot()` overlay)
        // vs sequential `forward_mtp_step` on a contiguous non-overlay `NemoChonkMtpState`!
        let mut mtp_base = NemoChonkMtpState::new(1);
        let n_p = prompt.len();
        let h_pre = ref_pre
            .hidden_h_final
            .slice(&[0, 0], &[(n_p - 1) as i64, cfg.dim as i64])
            .unwrap();
        let _ = forward_mtp_step(&weights, &prompt[1..], &h_pre, &mut mtp_base, true).unwrap();
        let h_anchor = ref_pre
            .hidden_h_final
            .slice(&[(n_p - 1) as i64, 0], &[n_p as i64, cfg.dim as i64])
            .unwrap();
        let first_tok = argmax_idx(&eval_f32(&ref_pre.last_logits_f32)) as u32;

        let overlay_drafts =
            propose_draft_tokens(&weights, first_tok, &h_anchor, &mtp_base, 3).unwrap();

        let mut mtp_contig = NemoChonkMtpState::new(1);
        let _ = forward_mtp_step(&weights, &prompt[1..], &h_pre, &mut mtp_contig, true).unwrap();
        let mut cur_tok = first_tok;
        let mut cur_h = h_anchor.clone();
        let mut contig_drafts = Vec::with_capacity(3);
        for _ in 0..3 {
            let (next_h, logits) =
                forward_mtp_step(&weights, &[cur_tok], &cur_h, &mut mtp_contig, true).unwrap();
            let next_tok = argmax_idx(&eval_f32(&logits)) as u32;
            contig_drafts.push(next_tok);
            cur_tok = next_tok;
            cur_h = next_h;
        }
        assert_eq!(
            overlay_drafts, contig_drafts,
            "MTP overlay draft rollout diverged from contiguous ({label})"
        );
    }
}

// ============================================================================
// Test 10: MoE BF16 Rounding Parity Across the T<=8 vs T>8 Boundary (Fix 5)
// ============================================================================

#[test]
fn test_moe_bf16_rounding_parity_across_8_row_boundary() {
    let cfg = make_synthetic_config(16, false);
    let weights = make_synthetic_weights(&cfg, 555);
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let moe_w = weights
        .blocks
        .iter()
        .find_map(|b| match &b.ffn {
            NemoChonkBlockFfn::Moe(m) => Some(m),
            _ => None,
        })
        .expect("synthetic config has MoE block");

    let mut rng = Lcg::new(556);
    let d = cfg.dim as i64;
    let x_sc_1 = rng.bf16(&[1, d], 0.8);
    let x_ffn_1 = rng.bf16(&[1, d], 0.8);

    // 1. Direct `forward_moe_routed_and_shared` parity across T=1, T=8 (fused mxfp4_moe_decode)
    //    and T=12 (sorted mlx_gather_qmm), placing the exact same target row at row 0 and last row.
    let (r1, s1) = forward_moe_routed_and_shared(
        &x_sc_1,
        &x_ffn_1,
        moe_w,
        moe_cfg,
        cfg.squared_relu_tanh_clamp_scale,
        cfg.norm_eps,
    )
    .unwrap();
    let r1_v = eval_f32(&r1);
    let s1_v = eval_f32(&s1);

    for t in [8i64, 12i64] {
        let pad_sc = rng.bf16(&[t - 2, d], 0.8);
        let pad_ffn = rng.bf16(&[t - 2, d], 0.8);
        let x_sc_t = MxArray::concatenate_many(vec![&x_sc_1, &pad_sc, &x_sc_1], Some(0)).unwrap();
        let x_ffn_t =
            MxArray::concatenate_many(vec![&x_ffn_1, &pad_ffn, &x_ffn_1], Some(0)).unwrap();
        let (rt, st) = forward_moe_routed_and_shared(
            &x_sc_t,
            &x_ffn_t,
            moe_w,
            moe_cfg,
            cfg.squared_relu_tanh_clamp_scale,
            cfg.norm_eps,
        )
        .unwrap();
        for row in [0i64, t - 1] {
            let rt_row = eval_f32(&rt.slice_axis(0, row, row + 1).unwrap());
            let st_row = eval_f32(&st.slice_axis(0, row, row + 1).unwrap());
            let r_diff = max_abs_diff(&r1_v, &rt_row);
            let s_diff = max_abs_diff(&s1_v, &st_row);
            assert!(
                r_diff <= 1e-2,
                "MoE routed mismatch across 8-row boundary (T={t}, row={row}): max_abs_diff={r_diff}"
            );
            assert_eq!(
                argmax_idx(&r1_v),
                argmax_idx(&rt_row),
                "MoE routed argmax mismatch across 8-row boundary (T={t}, row={row})"
            );
            assert!(
                s_diff <= 1e-2,
                "MoE shared mismatch across 8-row boundary (T={t}, row={row}): max_abs_diff={s_diff}"
            );
        }
    }

    // 2. End-to-end `forward_flat` parity on identical 12-token prefix fed as:
    //    - 12 single-token steps (`T = 1` fused MoE)
    //    - `[0..8]` + `[8..12]` (`T = 8` + `T = 4` fused MoE)
    //    - single-shot `[0..12]` (`T = 12` gather_qmm MoE)
    let toks: Vec<u32> = (0..12).map(|i| ((i * 9 + 5) % 128) as u32).collect();

    let mut c_t1 = NemoChonkFlatCache::new(&cfg).unwrap();
    let mut logits_t1 = Vec::new();
    for &tk in &toks {
        logits_t1 = eval_f32(
            &forward_flat(&weights, &[tk], None, &mut c_t1)
                .unwrap()
                .last_logits_f32,
        );
    }

    let mut c_t8 = NemoChonkFlatCache::new(&cfg).unwrap();
    let _ = forward_flat(&weights, &toks[..8], None, &mut c_t8).unwrap();
    let logits_t8 = eval_f32(
        &forward_flat(&weights, &toks[8..], None, &mut c_t8)
            .unwrap()
            .last_logits_f32,
    );

    let mut c_t12 = NemoChonkFlatCache::new(&cfg).unwrap();
    let logits_t12 = eval_f32(
        &forward_flat(&weights, &toks, None, &mut c_t12)
            .unwrap()
            .last_logits_f32,
    );

    let mut c_t3 = NemoChonkFlatCache::new(&cfg).unwrap();
    let _ = forward_flat(&weights, &toks[..3], None, &mut c_t3).unwrap();
    let _ = forward_flat(&weights, &toks[3..6], None, &mut c_t3).unwrap();
    let _ = forward_flat(&weights, &toks[6..9], None, &mut c_t3).unwrap();
    let logits_t3 = eval_f32(
        &forward_flat(&weights, &toks[9..], None, &mut c_t3)
            .unwrap()
            .last_logits_f32,
    );

    let mut c_t4 = NemoChonkFlatCache::new(&cfg).unwrap();
    let _ = forward_flat(&weights, &toks[..4], None, &mut c_t4).unwrap();
    let _ = forward_flat(&weights, &toks[4..8], None, &mut c_t4).unwrap();
    let logits_t4 = eval_f32(
        &forward_flat(&weights, &toks[8..], None, &mut c_t4)
            .unwrap()
            .last_logits_f32,
    );

    let diff_1_3 = max_abs_diff(&logits_t1, &logits_t3);
    let diff_4_8 = max_abs_diff(&logits_t4, &logits_t8);
    let diff_1_8 = max_abs_diff(&logits_t1, &logits_t8);
    let diff_1_12 = max_abs_diff(&logits_t1, &logits_t12);
    let diff_8_12 = max_abs_diff(&logits_t8, &logits_t12);
    let cos_1_8 = cosine_sim(&logits_t1, &logits_t8);
    let cos_1_12 = cosine_sim(&logits_t1, &logits_t12);
    let cos_8_12 = cosine_sim(&logits_t8, &logits_t12);
    // T=1 (`Bf16LinearM1` + `mxfp4_moe_decode`) vs T=3 (`Bf16LinearSimd` + `mxfp4_moe_grouped`)
    // and T=4 vs T=8 vs T=12 (`Bf16LinearNax` + `mxfp4_moe_grouped`) are bit-identical;
    // crossing M<4 SIMD -> M>=4 Apple10 NAX stays within 1-ULP BF16 rounding (<= 2e-2, cos > 0.9999).
    assert!(
        diff_1_3 <= 1e-3,
        "End-to-end forward_flat T=1 vs T=3 mismatch: diff={diff_1_3}"
    );
    assert!(
        diff_4_8 <= 1e-3 && diff_8_12 <= 1e-3,
        "End-to-end forward_flat NAX T=4/8/12 mismatch: diff_4_8={diff_4_8} diff_8_12={diff_8_12}"
    );
    assert!(
        diff_1_8 <= 2e-2
            && diff_1_12 <= 2e-2
            && cos_1_8 > 0.9999
            && cos_1_12 > 0.9999
            && cos_8_12 > 0.9999,
        "End-to-end forward_flat logits drifted across SIMD->NAX boundary: diff(1 vs 8)={diff_1_8} (cos={cos_1_8}), diff(1 vs 12)={diff_1_12} (cos={cos_1_12}), diff(8 vs 12)={diff_8_12} (cos={cos_8_12})"
    );
    assert_eq!(argmax_idx(&logits_t1), argmax_idx(&logits_t3));
    assert_eq!(argmax_idx(&logits_t1), argmax_idx(&logits_t8));
    assert_eq!(argmax_idx(&logits_t1), argmax_idx(&logits_t12));
}

// ============================================================================
// Test 11: Wave B — `forward_mtp_kv_only` Parity & MXFP8 Greedy Draft Step
// ============================================================================

#[test]
fn test_11_mtp_kv_only_parity_and_mxfp8_greedy_draft() {
    for &(label, topk, prefill_len) in &[("dense", 32usize, 10usize), ("sparse", 16usize, 24usize)]
    {
        let cfg = make_synthetic_config(topk, false);
        let mut weights = make_synthetic_weights(&cfg, 1110 + topk as u64);
        assert!(
            weights.draft_lm_head_mxfp4.is_some(),
            "expected draft_lm_head_mxfp4 to be packed when MTP is present"
        );

        let prompt: Vec<u32> = (0..prefill_len)
            .map(|i| ((i * 7 + 5) % cfg.vocab_size) as u32)
            .collect();
        let mut fc = NemoChonkFlatCache::new(&cfg).unwrap();
        let pre = forward_flat(&weights, &prompt, None, &mut fc).unwrap();
        let n = prompt.len();
        let h_pre = pre
            .hidden_h_final
            .slice(&[0, 0], &[(n - 1) as i64, cfg.dim as i64])
            .unwrap();
        let h_anchor = pre
            .hidden_h_final
            .slice(&[(n - 1) as i64, 0], &[n as i64, cfg.dim as i64])
            .unwrap();
        let tok0 = argmax_idx(&eval_f32(&pre.last_logits_f32)) as u32;

        // 1. Single-shot prompt prefill: `forward_mtp_kv_only` vs full `forward_mtp_step`.
        let mut state_full = NemoChonkMtpState::new(1);
        let mut state_kv = NemoChonkMtpState::new(1);
        let _ = forward_mtp_step(&weights, &prompt[1..], &h_pre, &mut state_full, true).unwrap();
        forward_mtp_kv_only(&weights, &prompt[1..], &h_pre, &mut state_kv).unwrap();
        assert_eq!(state_kv.committed_len(), state_full.committed_len());
        assert_eq!(state_kv.committed_len(), n - 1);

        // Compare cached base K, V, and index keys bit-for-bit!
        let (k_full, v_full) = state_full.dsa_caches[0].active_base_kv().unwrap().unwrap();
        let (k_kv, v_kv) = state_kv.dsa_caches[0].active_base_kv().unwrap().unwrap();
        assert_eq!(
            max_abs_diff(&eval_f32(&k_full), &eval_f32(&k_kv)),
            0.0,
            "MTP KV-only K cache diverged from full step ({label})"
        );
        assert_eq!(
            max_abs_diff(&eval_f32(&v_full), &eval_f32(&v_kv)),
            0.0,
            "MTP KV-only V cache diverged from full step ({label})"
        );
        let ki_full = state_full.dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap();
        let ki_kv = state_kv.dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap();
        assert_eq!(
            max_abs_diff(&eval_f32(&ki_full), &eval_f32(&ki_kv)),
            0.0,
            "MTP KV-only K_idx cache diverged from full step ({label})"
        );

        // 2. Multi-step incremental commit (2 accepted tokens) via `forward_mtp_kv_only`
        //    vs full `forward_mtp_step`, then verify subsequent draft logits match BIT-FOR-BIT!
        let extra_toks = [tok0, (tok0 + 17) % cfg.vocab_size as u32];
        let mut extra_h_rows = Vec::with_capacity(2);
        let mut cur_tok = tok0;
        for _ in 0..2 {
            let step_out = forward_flat(&weights, &[cur_tok], None, &mut fc).unwrap();
            extra_h_rows.push(step_out.hidden_h_final.clone());
            cur_tok = argmax_idx(&eval_f32(&step_out.last_logits_f32)) as u32;
        }
        let h_commit = MxArray::concatenate(&h_anchor, &extra_h_rows[0], 0).unwrap();
        let _ = forward_mtp_step(&weights, &extra_toks, &h_commit, &mut state_full, true).unwrap();
        forward_mtp_kv_only(&weights, &extra_toks, &h_commit, &mut state_kv).unwrap();
        assert_eq!(state_kv.committed_len(), state_full.committed_len());

        // Subsequent draft step on both states must produce identical hidden states AND logits!
        let mut snap_full = state_full.clone_snapshot();
        let mut snap_kv = state_kv.clone_snapshot();
        let (h_draft_full, logits_full) =
            forward_mtp_step(&weights, &[cur_tok], &extra_h_rows[1], &mut snap_full, true).unwrap();
        let (h_draft_kv, logits_kv) =
            forward_mtp_step(&weights, &[cur_tok], &extra_h_rows[1], &mut snap_kv, true).unwrap();
        assert_eq!(
            max_abs_diff(&eval_f32(&h_draft_full), &eval_f32(&h_draft_kv)),
            0.0,
            "Subsequent MTP draft hidden diverged after kv_only ({label})"
        );
        assert_eq!(
            max_abs_diff(&eval_f32(&logits_full), &eval_f32(&logits_kv)),
            0.0,
            "Subsequent MTP draft logits diverged after kv_only ({label})"
        );

        // 3. `forward_mtp_draft_step_greedy` with BF16 fallback (draft_lm_head_mxfp4 = None)
        //    must match `argmax(forward_mtp_step)` bit-for-bit across 3 draft steps, AND
        //    with MXFP4 shadow `draft_lm_head_mxfp4 = Some(...)` produces identical trunk hiddens
        //    and valid Int32 `[1]` token IDs!
        let saved_mxfp4 = weights.draft_lm_head_mxfp4.take();
        let mut snap_bf16_greedy = state_kv.clone_snapshot();
        let mut snap_bf16_ref = state_kv.clone_snapshot();
        let mut g_tok = MxArray::from_int32(&[cur_tok as i32], &[1]).unwrap();
        let mut g_h = extra_h_rows[1].clone();
        let mut r_tok = cur_tok;
        let mut r_h = extra_h_rows[1].clone();
        for step in 0..3 {
            let (next_gh, next_gtok) =
                forward_mtp_draft_step_greedy(&weights, &g_tok, &g_h, &mut snap_bf16_greedy)
                    .unwrap();
            let (next_rh, r_logits) =
                forward_mtp_step(&weights, &[r_tok], &r_h, &mut snap_bf16_ref, true).unwrap();
            assert_eq!(next_gtok.shape().unwrap().as_ref(), &[1]);
            assert_eq!(next_gtok.dtype().unwrap(), DType::Int32);
            let got_id = next_gtok.to_int32().unwrap().as_ref()[0] as u32;
            let ref_id = argmax_idx(&eval_f32(&r_logits)) as u32;
            assert_eq!(
                got_id, ref_id,
                "BF16 forward_mtp_draft_step_greedy diverged from argmax ({label} step={step})"
            );
            g_h = next_gh;
            g_tok = next_gtok;
            r_h = next_rh;
            r_tok = ref_id;
        }
        weights.draft_lm_head_mxfp4 = saved_mxfp4;

        // MXFP4 shadow draft head: exact same trunk hidden on step 0 + valid token ID in vocab.
        let mut snap_mxfp4 = state_kv.clone_snapshot();
        let tok0_arr = MxArray::from_int32(&[cur_tok as i32], &[1]).unwrap();
        let (h_mxfp4, tok_mxfp4) =
            forward_mtp_draft_step_greedy(&weights, &tok0_arr, &extra_h_rows[1], &mut snap_mxfp4)
                .unwrap();
        assert_eq!(
            max_abs_diff(&eval_f32(&h_draft_kv), &eval_f32(&h_mxfp4)),
            0.0,
            "MXFP4 greedy draft altered MTP trunk hidden ({label})"
        );
        assert_eq!(tok_mxfp4.shape().unwrap().as_ref(), &[1]);
        assert_eq!(tok_mxfp4.dtype().unwrap(), DType::Int32);
        let mxfp4_id = tok_mxfp4.to_int32().unwrap().as_ref()[0] as usize;
        assert!(
            mxfp4_id < cfg.vocab_size,
            "MXFP4 draft token out of vocab range: {mxfp4_id}"
        );
    }
}

// ============================================================================
// Test 12: Wave B — Greedy Argmax Batched Decode & T=204/208 MoE Parity
// ============================================================================

#[test]
fn test_12_batched_decode_greedy_argmax_and_moe_grouped_parity() {
    let cfg = make_synthetic_config(16, false);
    let weights = make_synthetic_weights(&cfg, 1212);

    // 1. MoE parity across ALL THREE dispatch regimes:
    //    T=1 (`mxfp4_moe_decode`), T=8 (`mxfp4_moe_grouped`), T=204 (`mxfp4_moe_grouped` max),
    //    and T=208 (`gather_sort` + `mlx_gather_qmm`).
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let moe_w = weights
        .blocks
        .iter()
        .find_map(|b| match &b.ffn {
            NemoChonkBlockFfn::Moe(m) => Some(m),
            _ => None,
        })
        .expect("synthetic config has MoE block");
    let mut rng = Lcg::new(1213);
    let d = cfg.dim as i64;
    let x_sc_1 = rng.bf16(&[1, d], 0.8);
    let x_ffn_1 = rng.bf16(&[1, d], 0.8);
    let (r1, s1) = forward_moe_routed_and_shared(
        &x_sc_1,
        &x_ffn_1,
        moe_w,
        moe_cfg,
        cfg.squared_relu_tanh_clamp_scale,
        cfg.norm_eps,
    )
    .unwrap();
    let r1_v = eval_f32(&r1);
    let s1_v = eval_f32(&s1);
    for t in [2i64, 204i64, 208i64] {
        let pad_sc = rng.bf16(&[t - 1, d], 0.8);
        let pad_ffn = rng.bf16(&[t - 1, d], 0.8);
        let x_sc_t = MxArray::concatenate(&x_sc_1, &pad_sc, 0).unwrap();
        let x_ffn_t = MxArray::concatenate(&x_ffn_1, &pad_ffn, 0).unwrap();
        let (rt, st) = forward_moe_routed_and_shared(
            &x_sc_t,
            &x_ffn_t,
            moe_w,
            moe_cfg,
            cfg.squared_relu_tanh_clamp_scale,
            cfg.norm_eps,
        )
        .unwrap();
        let rt_0 = eval_f32(&rt.slice_axis(0, 0, 1).unwrap());
        let st_0 = eval_f32(&st.slice_axis(0, 0, 1).unwrap());
        let r_diff = max_abs_diff(&r1_v, &rt_0);
        let s_diff = max_abs_diff(&s1_v, &st_0);
        assert!(
            r_diff <= 1.5e-2,
            "MoE routed mismatch across Wave B grouped/gather boundary (T={t}): max_abs_diff={r_diff}"
        );
        assert!(
            s_diff <= 1.5e-2,
            "MoE shared mismatch across Wave B grouped/gather boundary (T={t}): max_abs_diff={s_diff}"
        );
    }

    // 2. `forward_decode_paged_batched_greedy` matches `argmax(forward_decode_paged_batched)`
    //    bit-for-bit across B=1/K=1, B=2/K=1, and B=2/K=4 (with deferred GDP tape rollback)!
    let prompts = [
        (0..12)
            .map(|i| ((i * 5 + 1) % 128) as u32)
            .collect::<Vec<_>>(),
        (0..22)
            .map(|i| ((i * 7 + 3) % 128) as u32)
            .collect::<Vec<_>>(),
    ];
    let mut adp_f32 =
        create_nemochonk_paged_adapter(&cfg, 64, 64, NEMOCHONK_PAGE_TOKENS, KvFormat::Bf16)
            .unwrap();
    let mut adp_greedy =
        create_nemochonk_paged_adapter(&cfg, 64, 64, NEMOCHONK_PAGE_TOKENS, KvFormat::Bf16)
            .unwrap();
    let mut gdp_f32 = [
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
    ];
    let mut gdp_greedy = [
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
        NemoChonkRecurrentState::zeros(&cfg).unwrap(),
    ];
    let seq_ids = [1u32, 2u32];
    for lane in 0..2 {
        for (adp, gdp) in [
            (&mut adp_f32, &mut gdp_f32[lane]),
            (&mut adp_greedy, &mut gdp_greedy[lane]),
        ] {
            adp.begin_request(seq_ids[lane]).unwrap();
            adp.allocate_suffix_blocks_for(seq_ids[lane], prompts[lane].len() as u32)
                .unwrap();
            adp.record_tokens_for(seq_ids[lane], &prompts[lane])
                .unwrap();
            let _ =
                forward_prefill_paged(&weights, &prompts[lane], None, seq_ids[lane], 0, adp, gdp)
                    .unwrap();
        }
    }

    // (a) B=1, K=1
    let mut pos = [prompts[0].len(), prompts[1].len()];
    let tok_b1 = [41u32];
    adp_f32.record_tokens_for(seq_ids[0], &tok_b1).unwrap();
    adp_greedy.record_tokens_for(seq_ids[0], &tok_b1).unwrap();
    let out_f32 = forward_decode_paged_batched(
        &weights,
        &[&tok_b1],
        &[seq_ids[0]],
        &[pos[0]],
        &mut adp_f32,
        &mut [&mut gdp_f32[0]],
        false,
    )
    .unwrap();
    let out_gr = forward_decode_paged_batched_greedy(
        &weights,
        &[&tok_b1],
        &[seq_ids[0]],
        &[pos[0]],
        &mut adp_greedy,
        &mut [&mut gdp_greedy[0]],
        false,
    )
    .unwrap();
    assert!(out_gr.gdp_tape.is_none());
    let ref_id_b1 = argmax_idx(&eval_f32(&out_f32.logits_f32)) as i32;
    let got_id_b1 = out_gr.token_ids_i32.to_int32().unwrap().as_ref()[0];
    assert_eq!(got_id_b1, ref_id_b1, "B=1 K=1 greedy argmax mismatch");
    pos[0] += 1;

    // (b) B=2, K=1
    let t0 = [got_id_b1 as u32];
    let t1 = [73u32];
    for (adp, t) in [
        (&mut adp_f32, [&t0[..], &t1[..]]),
        (&mut adp_greedy, [&t0[..], &t1[..]]),
    ] {
        adp.record_tokens_for(seq_ids[0], t[0]).unwrap();
        adp.record_tokens_for(seq_ids[1], t[1]).unwrap();
    }
    let [gf0, gf1] = &mut gdp_f32;
    let out_f32 = forward_decode_paged_batched(
        &weights,
        &[&t0, &t1],
        &seq_ids,
        &pos,
        &mut adp_f32,
        &mut [gf0, gf1],
        false,
    )
    .unwrap();
    let [gg0, gg1] = &mut gdp_greedy;
    let out_gr = forward_decode_paged_batched_greedy(
        &weights,
        &[&t0, &t1],
        &seq_ids,
        &pos,
        &mut adp_greedy,
        &mut [gg0, gg1],
        false,
    )
    .unwrap();
    let logits_b2 = eval_f32(&out_f32.logits_f32);
    let ids_b2 = out_gr.token_ids_i32.to_int32().unwrap();
    let v = cfg.vocab_size;
    for lane in 0..2 {
        let ref_id = argmax_idx(&logits_b2[lane * v..(lane + 1) * v]) as i32;
        assert_eq!(
            ids_b2.as_ref()[lane],
            ref_id,
            "B=2 K=1 greedy argmax mismatch lane={lane}"
        );
    }
    pos[0] += 1;
    pos[1] += 1;

    // (c) B=2, K=4 with deferred GDP tape!
    let k4_0 = [11u32, 22, 33, 44];
    let k4_1 = [55u32, 66, 77, 88];
    for adp in [&mut adp_f32, &mut adp_greedy] {
        adp.record_tokens_for(seq_ids[0], &k4_0).unwrap();
        adp.record_tokens_for(seq_ids[1], &k4_1).unwrap();
    }
    let [gf0, gf1] = &mut gdp_f32;
    let out_f32 = forward_decode_paged_batched(
        &weights,
        &[&k4_0, &k4_1],
        &seq_ids,
        &pos,
        &mut adp_f32,
        &mut [gf0, gf1],
        true,
    )
    .unwrap();
    let [gg0, gg1] = &mut gdp_greedy;
    let out_gr = forward_decode_paged_batched_greedy(
        &weights,
        &[&k4_0, &k4_1],
        &seq_ids,
        &pos,
        &mut adp_greedy,
        &mut [gg0, gg1],
        true,
    )
    .unwrap();
    assert!(out_gr.gdp_tape.is_some());
    let logits_k4 = eval_f32(&out_f32.logits_f32);
    let ids_k4 = out_gr.token_ids_i32.to_int32().unwrap();
    assert_eq!(ids_k4.as_ref().len(), 8);
    for idx in 0..8 {
        let ref_id = argmax_idx(&logits_k4[idx * v..(idx + 1) * v]) as i32;
        assert_eq!(
            ids_k4.as_ref()[idx],
            ref_id,
            "B=2 K=4 greedy argmax mismatch row={idx}"
        );
    }
}

// ============================================================================
// Test 13: Wave 2 — `propose_mtp_batch_lazy` Mixed Greedy/Sampled/Empty & Solo Parity
// ============================================================================

#[test]
fn test_13_propose_mtp_batch_lazy_mixed_and_solo_parity() {
    let topk = 16usize;
    let cfg = make_synthetic_config(topk, false);
    let weights = make_synthetic_weights(&cfg, 1313);
    assert!(
        weights.draft_lm_head_mxfp4.is_some(),
        "expected MXFP4 draft shadow LM head on synthetic MTP weights"
    );
    let vocab = cfg.vocab_size;
    let d_i64 = cfg.dim as i64;

    // 4 lanes spanning dense (<= topk=16) and sparse (> topk=16) MTP caches:
    //   lane 0: greedy (T=0.0), depth=3, dense (len 10)
    //   lane 1: sampled (T=1.0, top_p=1.0, min_p=0.005), depth=3, sparse (len 22)
    //   lane 2: sampled (T=0.8, top_p=0.95, min_p=0.01), depth=2, dense (len 14)
    //   lane 3: empty (max_drafts=0), dense (len 10)
    let prompt_lens = [10usize, 22, 14, 10];
    let mut anchors = Vec::with_capacity(4);
    let mut seed_hiddens = Vec::with_capacity(4);
    let mut mtp_states = Vec::with_capacity(4);

    for (lane_idx, &plen) in prompt_lens.iter().enumerate() {
        let prompt: Vec<u32> = (0..plen)
            .map(|i| ((i * (5 + lane_idx * 2) + 3 + lane_idx) % vocab) as u32)
            .collect();
        let mut fc = NemoChonkFlatCache::new(&cfg).unwrap();
        let pre = forward_flat(&weights, &prompt, None, &mut fc).unwrap();
        let h_pre = pre
            .hidden_h_final
            .slice(&[0, 0], &[(plen - 1) as i64, d_i64])
            .unwrap();
        let h_anchor = pre
            .hidden_h_final
            .slice(&[(plen - 1) as i64, 0], &[plen as i64, d_i64])
            .unwrap();
        let anchor_tok = argmax_idx(&eval_f32(&pre.last_logits_f32)) as u32;
        let mut st = NemoChonkMtpState::new(1);
        forward_mtp_kv_only(&weights, &prompt[1..], &h_pre, &mut st).unwrap();
        assert_eq!(st.committed_len(), plen - 1);
        anchors.push(anchor_tok);
        seed_hiddens.push(h_anchor);
        mtp_states.push(st);
    }

    // 1. Direct `forward_mtp_trunk_batched` (B=3 mixed dense + sparse) vs solo (B=1) parity.
    {
        let mut solo_h_rows = Vec::with_capacity(3);
        let mut batch_embs = Vec::with_capacity(3);
        let mut batch_hs = Vec::with_capacity(3);
        let mut batch_snaps = Vec::with_capacity(3);
        for i in 0..3 {
            let tok_arr = MxArray::from_int32(&[anchors[i] as i32], &[1]).unwrap();
            let emb = weights.tok_embeddings.take(&tok_arr, 0).unwrap();
            let mut snap_solo = mtp_states[i].clone_snapshot();
            let h_solo =
                forward_mtp_trunk_batched(&weights, &emb, &seed_hiddens[i], &mut [&mut snap_solo])
                    .unwrap();
            solo_h_rows.push(eval_f32(&h_solo));
            batch_embs.push(emb);
            batch_hs.push(seed_hiddens[i].clone());
            batch_snaps.push(mtp_states[i].clone_snapshot());
        }
        let emb_refs: Vec<&MxArray> = batch_embs.iter().collect();
        let h_refs: Vec<&MxArray> = batch_hs.iter().collect();
        let embs_3 = MxArray::concatenate_many(emb_refs, Some(0)).unwrap();
        let hs_3 = MxArray::concatenate_many(h_refs, Some(0)).unwrap();
        let mut snap_refs: Vec<&mut NemoChonkMtpState> = batch_snaps.iter_mut().collect();
        let h_batch = forward_mtp_trunk_batched(&weights, &embs_3, &hs_3, &mut snap_refs).unwrap();
        assert_eq!(h_batch.shape().unwrap().as_ref(), &[3, d_i64]);
        for (i, solo_row) in solo_h_rows.iter().enumerate() {
            let row = eval_f32(&h_batch.slice_axis(0, i as i64, (i + 1) as i64).unwrap());
            let diff = max_abs_diff(solo_row, &row);
            let cos = cosine_sim(solo_row, &row);
            assert!(
                diff <= 1.5e-2 && cos > 0.999,
                "forward_mtp_trunk_batched lane {i} diverged from solo: diff={diff} cos={cos}"
            );
        }
    }

    // 2. Mixed 4-lane `propose_mtp_batch_lazy`: greedy + sampled(T=1.0) + sampled(T=0.8) + empty.
    let configs = [
        SamplingConfig {
            temperature: Some(0.0),
            top_k: None,
            top_p: None,
            min_p: None,
        },
        SamplingConfig {
            temperature: Some(1.0),
            top_k: None,
            top_p: Some(1.0),
            min_p: Some(0.005),
        },
        SamplingConfig {
            temperature: Some(0.8),
            top_k: None,
            top_p: Some(0.95),
            min_p: Some(0.01),
        },
        SamplingConfig {
            temperature: Some(1.0),
            top_k: None,
            top_p: Some(1.0),
            min_p: None,
        },
    ];
    let depths = [3usize, 3, 2, 0];

    let mut batch_rngs: Vec<rand::rngs::StdRng> = (0..4)
        .map(|i| rand::rngs::StdRng::seed_from_u64(0x1313_0000 + i as u64))
        .collect();
    let mut solo_rngs: Vec<rand::rngs::StdRng> = (0..4)
        .map(|i| rand::rngs::StdRng::seed_from_u64(0x1313_0000 + i as u64))
        .collect();

    let batch_proposals = {
        let [r0, r1, r2, r3] = &mut batch_rngs[..] else {
            unreachable!()
        };
        let mut lanes = [
            MtpBatchProposalLane {
                anchor: anchors[0],
                seed_hidden: &seed_hiddens[0],
                state: &mtp_states[0],
                max_drafts: depths[0],
                sampling_config: configs[0],
                rng: r0,
            },
            MtpBatchProposalLane {
                anchor: anchors[1],
                seed_hidden: &seed_hiddens[1],
                state: &mtp_states[1],
                max_drafts: depths[1],
                sampling_config: configs[1],
                rng: r1,
            },
            MtpBatchProposalLane {
                anchor: anchors[2],
                seed_hidden: &seed_hiddens[2],
                state: &mtp_states[2],
                max_drafts: depths[2],
                sampling_config: configs[2],
                rng: r2,
            },
            MtpBatchProposalLane {
                anchor: anchors[3],
                seed_hidden: &seed_hiddens[3],
                state: &mtp_states[3],
                max_drafts: depths[3],
                sampling_config: configs[3],
                rng: r3,
            },
        ];
        propose_mtp_batch_lazy(&weights, &mut lanes).unwrap()
    };
    assert_eq!(batch_proposals.len(), 4);

    // Run each lane solo through `propose_mtp_batch_lazy` for parity comparison.
    let mut solo_proposals = Vec::with_capacity(4);
    for i in 0..4 {
        let mut one = [MtpBatchProposalLane {
            anchor: anchors[i],
            seed_hidden: &seed_hiddens[i],
            state: &mtp_states[i],
            max_drafts: depths[i],
            sampling_config: configs[i],
            rng: &mut solo_rngs[i],
        }];
        let mut out = propose_mtp_batch_lazy(&weights, &mut one).unwrap();
        assert_eq!(out.len(), 1);
        solo_proposals.push(out.pop().unwrap());
    }

    // Live MTP states must never be mutated by proposal drafting.
    for (i, &plen) in prompt_lens.iter().enumerate() {
        assert_eq!(
            mtp_states[i].committed_len(),
            plen - 1,
            "lane {i} live MTP state mutated by propose_mtp_batch_lazy"
        );
    }

    // Greedy lane 0 and empty lane 3 must leave their RNGs completely untouched.
    let mut untouched_0 = rand::rngs::StdRng::seed_from_u64(0x1313_0000);
    assert_eq!(
        batch_rngs[0].random::<u64>(),
        untouched_0.random::<u64>(),
        "greedy lane 0 RNG should remain untouched"
    );
    let mut untouched_3 = rand::rngs::StdRng::seed_from_u64(0x1313_0003);
    assert_eq!(
        batch_rngs[3].random::<u64>(),
        untouched_3.random::<u64>(),
        "empty lane 3 RNG should remain untouched"
    );

    // Helper: reconstruct dense `[vocab]` probability vector for a sparse row.
    let sparse_row_dense = |ids: &[i32], probs: &[f32], k: usize, step: usize| -> Vec<f32> {
        let mut dense = vec![0.0f32; vocab];
        let base = step * k;
        let mut sum = 0.0f32;
        for j in 0..k {
            let id = ids[base + j];
            let p = probs[base + j];
            assert!(
                id >= 0 && (id as usize) < vocab,
                "sparse candidate ID {id} out of range 0..{vocab}"
            );
            assert!(p.is_finite() && p >= 0.0, "invalid sparse prob {p}");
            dense[id as usize] += p;
            sum += p;
        }
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "sparse row probs sum {sum} != 1.0 at step {step}"
        );
        dense
    };

    // Lane 0 (greedy, depth=3): `device_draft_ids` [3] Int32, `device_draft_sparse: None`.
    {
        let p_b = &batch_proposals[0];
        let p_s = &solo_proposals[0];
        assert!(p_b.device_draft_sparse.is_none());
        assert!(p_s.device_draft_sparse.is_none());
        assert!(p_b.draft_dists.is_empty() && p_b.draft_sparse_dists.is_empty());
        let ids_b = p_b
            .device_draft_ids
            .as_ref()
            .expect("lane 0 device_draft_ids");
        let ids_s = p_s
            .device_draft_ids
            .as_ref()
            .expect("solo 0 device_draft_ids");
        assert_eq!(ids_b.shape().unwrap().as_ref(), &[3]);
        assert_eq!(ids_b.dtype().unwrap(), DType::Int32);
        let host_b = ids_b.to_int32().unwrap();
        let host_s = ids_s.to_int32().unwrap();
        for &tok in host_b.as_ref() {
            assert!(tok >= 0 && (tok as usize) < vocab);
        }
        assert_eq!(
            host_b.as_ref()[0],
            host_s.as_ref()[0],
            "greedy lane 0 step-0 draft diverged between mixed batch and solo"
        );
    }

    // Lanes 1 (T=1.0, depth=3) and 2 (T=0.8, depth=2): `device_draft_ids` + `device_draft_sparse`.
    for &lane_idx in &[1usize, 2usize] {
        let depth = depths[lane_idx];
        let p_b = &batch_proposals[lane_idx];
        let p_s = &solo_proposals[lane_idx];
        assert!(p_b.draft_dists.is_empty() && p_b.draft_sparse_dists.is_empty());

        let ids_b = p_b
            .device_draft_ids
            .as_ref()
            .expect("sampled lane device_draft_ids");
        let ids_s = p_s
            .device_draft_ids
            .as_ref()
            .expect("solo sampled lane device_draft_ids");
        assert_eq!(ids_b.shape().unwrap().as_ref(), &[depth as i64]);
        assert_eq!(ids_b.dtype().unwrap(), DType::Int32);
        let host_ids_b = ids_b.to_int32().unwrap();
        let host_ids_s = ids_s.to_int32().unwrap();

        let sp_b = p_b
            .device_draft_sparse
            .as_ref()
            .expect("sampled lane must populate device_draft_sparse");
        let sp_s = p_s
            .device_draft_sparse
            .as_ref()
            .expect("solo sampled lane must populate device_draft_sparse");
        assert_eq!(sp_b.vocab_size, vocab);
        assert_eq!(sp_b.ids.shape().unwrap().as_ref(), &[depth as i64, 16]);
        assert_eq!(sp_b.probs.shape().unwrap().as_ref(), &[depth as i64, 16]);
        assert_eq!(sp_b.ids.dtype().unwrap(), DType::Int32);
        assert_eq!(sp_b.probs.dtype().unwrap(), DType::Float32);

        let sp_ids_b = sp_b.ids.to_int32().unwrap();
        let sp_probs_b = eval_f32(&sp_b.probs);
        let sp_ids_s = sp_s.ids.to_int32().unwrap();
        let sp_probs_s = eval_f32(&sp_s.probs);

        for step in 0..depth {
            let tok = host_ids_b.as_ref()[step];
            assert!(
                tok >= 0 && (tok as usize) < vocab,
                "lane {lane_idx} step {step} sampled ID {tok} out of range"
            );
            let row_ids = &sp_ids_b.as_ref()[step * 16..(step + 1) * 16];
            assert!(
                row_ids.contains(&tok),
                "lane {lane_idx} step {step} sampled ID {tok} missing from sparse candidates {row_ids:?}"
            );
            let dense_b = sparse_row_dense(sp_ids_b.as_ref(), &sp_probs_b, 16, step);
            let dense_s = sparse_row_dense(sp_ids_s.as_ref(), &sp_probs_s, 16, step);
            if step == 0 || host_ids_b.as_ref()[..step] == host_ids_s.as_ref()[..step] {
                let p_diff = max_abs_diff(&dense_b, &dense_s);
                let p_cos = cosine_sim(&dense_b, &dense_s);
                assert!(
                    p_diff < 5e-2 && p_cos > 0.995,
                    "sampled lane {lane_idx} step {step} batched vs solo sparse dist mismatch: diff={p_diff} cos={p_cos}"
                );
            }
        }
    }

    // Lane 3 (`max_drafts == 0`): empty proposal.
    {
        let p_b = &batch_proposals[3];
        let p_s = &solo_proposals[3];
        assert!(p_b.device_draft_ids.is_none());
        assert!(p_b.device_draft_sparse.is_none());
        assert!(p_b.draft_ids.is_empty());
        assert!(p_s.device_draft_ids.is_none());
        assert!(p_s.device_draft_sparse.is_none());
    }
}

// ============================================================================
// Test 14: Wave 2 — `forward_mtp_kv_only_batched` Variable-Keep Parity
// ============================================================================

#[test]
fn test_14_forward_mtp_kv_only_batched_variable_keep_parity() {
    let topk = 16usize;
    let cfg = make_synthetic_config(topk, false);
    let weights = make_synthetic_weights(&cfg, 1414);
    let vocab = cfg.vocab_size;
    let d_i64 = cfg.dim as i64;

    // 3 lanes at heterogeneous initial lengths (8 = dense, 15 = crosses topk, 22 = sparse)
    // committing variable widths `keep = [1, 2, 3]`.
    let init_lens = [8usize, 15, 22];
    let keeps = [1usize, 2, 3];

    let mut serial_states = Vec::with_capacity(3);
    let mut batched_states = Vec::with_capacity(3);
    let mut commit_toks: Vec<Vec<u32>> = Vec::with_capacity(3);
    let mut commit_hs: Vec<MxArray> = Vec::with_capacity(3);
    let mut next_toks: Vec<u32> = Vec::with_capacity(3);
    let mut next_hs: Vec<MxArray> = Vec::with_capacity(3);

    for i in 0..3 {
        let prompt: Vec<u32> = (0..init_lens[i])
            .map(|t| ((t * (7 + i * 2) + 1 + i) % vocab) as u32)
            .collect();
        let mut fc = NemoChonkFlatCache::new(&cfg).unwrap();
        let pre = forward_flat(&weights, &prompt, None, &mut fc).unwrap();
        let h_pre = pre
            .hidden_h_final
            .slice(&[0, 0], &[(init_lens[i] - 1) as i64, d_i64])
            .unwrap();
        let h_anchor = pre
            .hidden_h_final
            .slice(
                &[(init_lens[i] - 1) as i64, 0],
                &[init_lens[i] as i64, d_i64],
            )
            .unwrap();
        let mut cur_tok = argmax_idx(&eval_f32(&pre.last_logits_f32)) as u32;

        let mut st = NemoChonkMtpState::new(1);
        forward_mtp_kv_only(&weights, &prompt[1..], &h_pre, &mut st).unwrap();
        serial_states.push(st.clone());
        batched_states.push(st);

        let keep = keeps[i];
        let mut toks = Vec::with_capacity(keep);
        let mut h_rows = vec![h_anchor];
        for step in 0..keep {
            toks.push(cur_tok);
            let out = forward_flat(&weights, &[cur_tok], None, &mut fc).unwrap();
            let next_id = argmax_idx(&eval_f32(&out.last_logits_f32)) as u32;
            if step + 1 < keep {
                h_rows.push(out.hidden_h_final);
            } else {
                next_hs.push(out.hidden_h_final);
                next_toks.push(next_id);
            }
            cur_tok = next_id;
        }
        let h_commit = if h_rows.len() == 1 {
            h_rows.pop().unwrap()
        } else {
            let refs: Vec<&MxArray> = h_rows.iter().collect();
            MxArray::concatenate_many(refs, Some(0)).unwrap()
        };
        commit_toks.push(toks);
        commit_hs.push(h_commit);
    }

    // Part A: B=3 variable keep = [1, 2, 3] (total_t = 6, crosses M >= 4 GEMV->GEMM threshold).
    for i in 0..3 {
        forward_mtp_kv_only(
            &weights,
            &commit_toks[i],
            &commit_hs[i],
            &mut serial_states[i],
        )
        .unwrap();
    }
    {
        let tok_slices: Vec<&[u32]> = commit_toks.iter().map(Vec::as_slice).collect();
        let h_refs: Vec<&MxArray> = commit_hs.iter().collect();
        let mut st_refs: Vec<&mut NemoChonkMtpState> = batched_states.iter_mut().collect();
        forward_mtp_kv_only_batched(&weights, &tok_slices, &h_refs, &mut st_refs).unwrap();
    }

    for i in 0..3 {
        assert_eq!(
            batched_states[i].committed_len(),
            serial_states[i].committed_len()
        );
        assert_eq!(
            batched_states[i].committed_len(),
            init_lens[i] - 1 + keeps[i]
        );

        let (k_ser, v_ser) = serial_states[i].dsa_caches[0]
            .active_base_kv()
            .unwrap()
            .unwrap();
        let (k_bat, v_bat) = batched_states[i].dsa_caches[0]
            .active_base_kv()
            .unwrap()
            .unwrap();
        let k_diff = max_abs_diff(&eval_f32(&k_ser), &eval_f32(&k_bat));
        let v_diff = max_abs_diff(&eval_f32(&v_ser), &eval_f32(&v_bat));
        assert!(
            k_diff <= 1.5e-2 && cosine_sim(&eval_f32(&k_ser), &eval_f32(&k_bat)) > 0.9995,
            "batched kv_only K diverged on lane {i}: diff={k_diff}"
        );
        assert!(
            v_diff <= 1.5e-2 && cosine_sim(&eval_f32(&v_ser), &eval_f32(&v_bat)) > 0.9995,
            "batched kv_only V diverged on lane {i}: diff={v_diff}"
        );

        let ki_ser = serial_states[i].dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap();
        let ki_bat = batched_states[i].dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap();
        assert!(
            cosine_sim(&eval_f32(&ki_ser), &eval_f32(&ki_bat)) > 0.995,
            "batched kv_only K_idx diverged on lane {i}"
        );

        // Subsequent MTP draft logits on both states must agree closely!
        let mut snap_ser = serial_states[i].clone_snapshot();
        let mut snap_bat = batched_states[i].clone_snapshot();
        let (_, logits_ser) =
            forward_mtp_step(&weights, &[next_toks[i]], &next_hs[i], &mut snap_ser, false).unwrap();
        let (_, logits_bat) =
            forward_mtp_step(&weights, &[next_toks[i]], &next_hs[i], &mut snap_bat, false).unwrap();
        assert!(
            cosine_sim(&eval_f32(&logits_ser), &eval_f32(&logits_bat)) > 0.9995,
            "subsequent MTP draft logits diverged after batched kv_only on lane {i}"
        );
    }

    // Part B: B=2 variable keep = [1, 2] (total_t = 3 < 4, identical GEMV kernel -> bit-exact!).
    let mut ser_b2 = [serial_states[0].clone(), serial_states[1].clone()];
    let mut bat_b2 = [serial_states[0].clone(), serial_states[1].clone()];
    forward_mtp_kv_only(&weights, &commit_toks[0], &commit_hs[0], &mut ser_b2[0]).unwrap();
    forward_mtp_kv_only(&weights, &commit_toks[1], &commit_hs[1], &mut ser_b2[1]).unwrap();
    {
        let [b0, b1] = &mut bat_b2;
        forward_mtp_kv_only_batched(
            &weights,
            &[commit_toks[0].as_slice(), commit_toks[1].as_slice()],
            &[&commit_hs[0], &commit_hs[1]],
            &mut [b0, b1],
        )
        .unwrap();
    }
    for i in 0..2 {
        let (k_ser, v_ser) = ser_b2[i].dsa_caches[0].active_base_kv().unwrap().unwrap();
        let (k_bat, v_bat) = bat_b2[i].dsa_caches[0].active_base_kv().unwrap().unwrap();
        assert_eq!(
            max_abs_diff(&eval_f32(&k_ser), &eval_f32(&k_bat)),
            0.0,
            "B=2 total_t=3 batched kv_only K must be bit-identical on lane {i}"
        );
        assert_eq!(
            max_abs_diff(&eval_f32(&v_ser), &eval_f32(&v_bat)),
            0.0,
            "B=2 total_t=3 batched kv_only V must be bit-identical on lane {i}"
        );
        let ki_ser = ser_b2[i].dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap();
        let ki_bat = bat_b2[i].dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap();
        assert_eq!(
            max_abs_diff(&eval_f32(&ki_ser), &eval_f32(&ki_bat)),
            0.0,
            "B=2 total_t=3 batched kv_only K_idx must be bit-identical on lane {i}"
        );
    }

    // Part C: empty batch no-op & length mismatch validation.
    forward_mtp_kv_only_batched(&weights, &[], &[], &mut []).unwrap();
    let [b0, _] = &mut bat_b2;
    assert!(
        forward_mtp_kv_only_batched(
            &weights,
            &[commit_toks[0].as_slice(), commit_toks[1].as_slice()],
            &[&commit_hs[0]],
            &mut [b0],
        )
        .is_err()
    );
}

#[test]
fn test_15_shared_topk_skipped_when_unused_and_populated_when_shared() {
    let topk = 16usize;
    let tokens: Vec<u32> = (0..24).map(|i| (i * 7 + 5) % 128).collect();
    assert!(
        tokens.len() > topk,
        "sequence must exceed topk to exercise sparse DSA indexer"
    );

    // Part A: Nano-style config with ZERO `DsaMode::Shared` layers (both DSA layers `Full`).
    let mut cfg_no_shared = make_synthetic_config(topk, false);
    cfg_no_shared.dsa.as_mut().unwrap().sharing =
        Some("off,off,off,full,off,off,off,full,off".to_string());
    cfg_no_shared.blocks.clear();
    cfg_no_shared.finalize_and_validate().unwrap();
    assert!(
        cfg_no_shared
            .blocks
            .iter()
            .all(|b| !matches!(b.dsa_mode, DsaMode::Shared { .. })),
        "expected zero DsaMode::Shared blocks in Part A"
    );

    let weights_no_shared = make_synthetic_weights(&cfg_no_shared, 1501);
    let mut flat_no_shared = NemoChonkFlatCache::new(&cfg_no_shared).unwrap();
    let flat_out_a = forward_flat(&weights_no_shared, &tokens, None, &mut flat_no_shared).unwrap();
    let flat_logits_a = eval_f32(&flat_out_a.last_logits_f32);

    let mut adapter_a =
        create_nemochonk_paged_adapter(&cfg_no_shared, 16, 16, 8, KvFormat::Bf16).unwrap();
    adapter_a.begin_request(1).unwrap();
    adapter_a
        .allocate_suffix_blocks_for(1, tokens.len() as u32)
        .unwrap();
    adapter_a.record_tokens_for(1, &tokens).unwrap();
    let mut gdp_a = NemoChonkRecurrentState::zeros(&cfg_no_shared).unwrap();
    let mut pass_a = begin_prefill_paged_pass(
        &weights_no_shared,
        &tokens,
        None,
        1,
        0,
        &adapter_a,
        &gdp_a,
        true,
    )
    .unwrap();

    let mut paged_logits_a = None;
    while pass_a.next_block_idx < weights_no_shared.blocks.len() {
        let (_ran, done) = step_prefill_paged_pass(
            &mut pass_a,
            &weights_no_shared,
            &mut adapter_a,
            &mut gdp_a,
            1,
        )
        .unwrap();
        assert!(
            pass_a.shared_topk.iter().all(Option::is_none),
            "unused shared_topk must remain all None when no DsaMode::Shared layers exist (after block {})",
            pass_a.next_block_idx
        );
        if let Some((_h, logits)) = done {
            paged_logits_a = logits;
        }
    }
    let paged_logits_a = eval_f32(&paged_logits_a.expect("expected final logits in Part A"));
    let diff_a = max_abs_diff(&flat_logits_a, &paged_logits_a);
    assert!(
        diff_a <= 1e-3,
        "Part A (no Shared DSA) paged vs flat logits diverged: max_abs_diff={diff_a}"
    );

    // Part B: Flash-style config WITH `DsaMode::Shared { anchor_dsa_idx: 0 }` on DSA layer 1.
    let cfg_shared = make_synthetic_config(topk, false);
    assert!(
        cfg_shared
            .blocks
            .iter()
            .any(|b| b.dsa_mode == DsaMode::Shared { anchor_dsa_idx: 0 }),
        "expected DsaMode::Shared {{ anchor_dsa_idx: 0 }} in Part B"
    );
    let weights_shared = make_synthetic_weights(&cfg_shared, 1502);
    let mut flat_shared = NemoChonkFlatCache::new(&cfg_shared).unwrap();
    let flat_out_b = forward_flat(&weights_shared, &tokens, None, &mut flat_shared).unwrap();
    let flat_logits_b = eval_f32(&flat_out_b.last_logits_f32);

    let mut adapter_b =
        create_nemochonk_paged_adapter(&cfg_shared, 16, 16, 8, KvFormat::Bf16).unwrap();
    adapter_b.begin_request(1).unwrap();
    adapter_b
        .allocate_suffix_blocks_for(1, tokens.len() as u32)
        .unwrap();
    adapter_b.record_tokens_for(1, &tokens).unwrap();
    let mut gdp_b = NemoChonkRecurrentState::zeros(&cfg_shared).unwrap();
    let mut pass_b = begin_prefill_paged_pass(
        &weights_shared,
        &tokens,
        None,
        1,
        0,
        &adapter_b,
        &gdp_b,
        true,
    )
    .unwrap();

    let mut anchor_populated = false;
    let mut paged_logits_b = None;
    while pass_b.next_block_idx < weights_shared.blocks.len() {
        let (_ran, done) =
            step_prefill_paged_pass(&mut pass_b, &weights_shared, &mut adapter_b, &mut gdp_b, 1)
                .unwrap();
        if pass_b.next_block_idx >= 3 {
            assert!(
                pass_b.shared_topk[0].is_some(),
                "anchor DSA 0 topk must be cached when a later DsaMode::Shared layer references it"
            );
            assert!(
                pass_b.shared_topk[1].is_none(),
                "consumer DSA 1 has no shared consumers and must not populate shared_topk[1]"
            );
            anchor_populated = true;
        }
        if let Some((_h, logits)) = done {
            paged_logits_b = logits;
        }
    }
    assert!(anchor_populated);
    let paged_logits_b = eval_f32(&paged_logits_b.expect("expected final logits in Part B"));
    let diff_b = max_abs_diff(&flat_logits_b, &paged_logits_b);
    assert!(
        diff_b <= 1e-3,
        "Part B (Shared DSA) paged vs flat logits diverged: max_abs_diff={diff_b}"
    );
}

// ============================================================================
// Real 95B Weights Parity & Speed Benchmarks (run with `--ignored --nocapture`)
// ============================================================================

const REAL_95B_MODEL_DIR: &str =
    "/Volumes/P4510/.cache/models/mistralai-nemochonk-nano-95b-a7b-preview";
const ORACLE_GOLDEN_JSON: &str = "/Users/brooklyn/.gemini/antigravity-cli/brain/b4596fb0-6f88-4653-b73e-c34cbfd34f0e/scratch/nemochonk_oracle_golden.json";
const ORACLE_MTP_VISION_JSON: &str = "/Users/brooklyn/.gemini/antigravity-cli/brain/b4596fb0-6f88-4653-b73e-c34cbfd34f0e/scratch/nemochonk_oracle_mtp_vision.json";

fn top_k_indices_values(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    pairs
}

#[test]
#[ignore]
fn test_real_95b_mxfp8_trunk_vision_mtp_parity_and_bench() {
    let model_dir = Path::new(REAL_95B_MODEL_DIR);
    assert!(
        model_dir.is_dir(),
        "Real 95B model dir missing: {}",
        model_dir.display()
    );

    let golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ORACLE_GOLDEN_JSON).unwrap()).unwrap();
    let mv_golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ORACLE_MTP_VISION_JSON).unwrap()).unwrap();

    let prompt_ids: Vec<u32> = golden["prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let short_prompt_ids: Vec<u32> = mv_golden["short_prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let (cfg, cfg_path) = load_config_from_dir(model_dir).unwrap();
    println!(
        "Loaded config from {}: {} blocks ({} GDP, {} DSA, {} Dense, {} MoE)",
        cfg_path.display(),
        cfg.num_blocks(),
        cfg.num_gdp_layers(),
        cfg.num_dsa_layers(),
        cfg.num_dense_ffn_layers(),
        cfg.num_moe_layers()
    );

    let t_load = Instant::now();
    let weights =
        NemoChonkWeights::load_from_dir(model_dir, &cfg, &NemoChonkWeightLoadOptions::all())
            .unwrap();
    let load_s = t_load.elapsed().as_secs_f64();
    println!(
        "Loaded 95B MXFP8+Vision+MTP in {:.2}s | resident={:.2} GiB | trunk_mxfp8={}",
        load_s,
        weights.resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        weights.trunk_mxfp8
    );
    assert!(weights.trunk_mxfp8);
    assert!(weights.mtp.is_some());
    assert!(weights.vision.is_some());

    // 1. Flat prefill parity on golden 28-token prompt
    let mut flat_cache = NemoChonkFlatCache::new(&cfg).unwrap();
    let flat_out = forward_flat(&weights, &prompt_ids, None, &mut flat_cache).unwrap();
    let flat_logits = eval_f32(&flat_out.last_logits_f32);
    let top5 = top_k_indices_values(&flat_logits, 5);
    println!("MXFP8 Flat top-5: {top5:?}");
    let h_last8 = eval_f32(
        &flat_out
            .hidden_h_final
            .slice(
                &[(prompt_ids.len() - 1) as i64, 0],
                &[prompt_ids.len() as i64, 8],
            )
            .unwrap(),
    );
    println!("MXFP8 h_final_last8: {h_last8:?}");
    assert_eq!(
        top5[0].0, 34,
        "Expected top-1 == 34 ([THINK]), got {:?}",
        top5
    );
    assert_eq!(
        top5[1].0, 1052,
        "Expected top-2 == 1052 ('4'), got {:?}",
        top5
    );
    assert!(
        (top5[0].1 - 29.9907).abs() < 1.0,
        "Top-1 logit {} drifted far from oracle 29.9907",
        top5[0].1
    );
    assert!(
        (top5[1].1 - 17.8625).abs() < 1.0,
        "Top-2 logit {} drifted far from oracle 17.8625",
        top5[1].1
    );

    // 2. Paged BF16 prefill == Flat prefill parity
    let mut paged_bf16 =
        create_nemochonk_paged_adapter(&cfg, 64, 64, NEMOCHONK_PAGE_TOKENS, KvFormat::Bf16)
            .unwrap();
    paged_bf16.begin_request(1).unwrap();
    paged_bf16
        .allocate_suffix_blocks_for(1, prompt_ids.len() as u32)
        .unwrap();
    paged_bf16.record_tokens_for(1, &prompt_ids).unwrap();
    let mut gdp_bf16 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
    let paged_out = forward_prefill_paged(
        &weights,
        &prompt_ids,
        None,
        1,
        0,
        &mut paged_bf16,
        &mut gdp_bf16,
    )
    .unwrap();
    let paged_logits = eval_f32(&paged_out.last_logits_f32);
    let flat_vs_paged = max_abs_diff(&flat_logits, &paged_logits);
    println!("MXFP8 Flat vs Paged BF16 max_abs_diff = {flat_vs_paged:.6}");
    assert!(
        flat_vs_paged < 5e-2,
        "Flat vs Paged BF16 diff too large: {flat_vs_paged}"
    );
    assert_eq!(argmax_idx(&paged_logits), 34);

    // 3. Vision encoder parity on 56x28 solid (200, 50, 50) image
    let vcfg = cfg.vision_encoder.as_ref().unwrap();
    let vweights = weights.vision.as_ref().unwrap();
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(56, 28, Rgb([200, 50, 50])));
    let (img_arr, wt, ht) = preprocess_mistral_dynamic_image(&img, vcfg).unwrap();
    assert_eq!((wt, ht), (2, 1));
    let t_vis = Instant::now();
    let vis_outs = encode_images(vweights, vcfg, cfg.norm_eps, &[img_arr]).unwrap();
    let vis_f32 = eval_f32(&vis_outs[0]);
    println!(
        "Vision 56x28 encoded in {:.1}ms | shape={:?}",
        t_vis.elapsed().as_secs_f64() * 1000.0,
        vis_outs[0].shape().unwrap().as_ref()
    );
    let vis_norm: f64 = vis_f32
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let exp_vis_norm = mv_golden["vision_norm"].as_f64().unwrap();
    let exp_vis_first6: Vec<f32> = mv_golden["vision_first6"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    println!(
        "Vision first6={:?} (oracle {:?}) | norm={:.4} (oracle {:.4})",
        &vis_f32[..6],
        exp_vis_first6,
        vis_norm,
        exp_vis_norm
    );
    assert!(
        (vis_norm - exp_vis_norm).abs() < 0.08,
        "Vision norm {vis_norm} vs oracle {exp_vis_norm}"
    );
    assert!(
        max_abs_diff(&vis_f32[..6], &exp_vis_first6) < 0.015,
        "Vision first6 mismatch: {:?} vs {:?}",
        &vis_f32[..6],
        exp_vis_first6
    );

    // 4. MTP draft-0 parity on short_prompt_ids
    let mut flat_short = NemoChonkFlatCache::new(&cfg).unwrap();
    let short_out = forward_flat(&weights, &short_prompt_ids, None, &mut flat_short).unwrap();
    let short_logits = eval_f32(&short_out.last_logits_f32);
    let main_next = argmax_idx(&short_logits) as u32;
    assert_eq!(main_next, 34, "Expected short prompt main_next == 34");

    let mut mtp_state = NemoChonkMtpState::new(1);
    let mut shifted = short_prompt_ids[1..].to_vec();
    shifted.push(main_next);
    let (_, mtp_logits_arr) = forward_mtp_step(
        &weights,
        &shifted,
        &short_out.hidden_h_final,
        &mut mtp_state,
        true,
    )
    .unwrap();
    let mtp_logits = eval_f32(&mtp_logits_arr);
    let mtp_top5 = top_k_indices_values(&mtp_logits, 5);
    println!("MTP draft-0 top-5: {mtp_top5:?}");
    let mtp_top3_ids: Vec<usize> = mtp_top5.iter().take(3).map(|&(i, _)| i).collect();
    // Oracle top-3: 1073 ('I', 17.50), 2599 ('The', 17.29), 3843 ('User', 14.98)
    for expected in [1073usize, 2599, 3843] {
        assert!(
            mtp_top3_ids.contains(&expected),
            "MTP draft-0 top-3 {mtp_top3_ids:?} missing expected token {expected}"
        );
    }

    // Also test depth-3 rollout via propose_draft_tokens
    let n_s = short_prompt_ids.len();
    let mut mtp_live = NemoChonkMtpState::new(1);
    let h_pre = short_out
        .hidden_h_final
        .slice(&[0, 0], &[(n_s - 1) as i64, cfg.dim as i64])
        .unwrap();
    let _ = forward_mtp_step(
        &weights,
        &short_prompt_ids[1..],
        &h_pre,
        &mut mtp_live,
        true,
    )
    .unwrap();
    let h_anchor = short_out
        .hidden_h_final
        .slice(&[(n_s - 1) as i64, 0], &[n_s as i64, cfg.dim as i64])
        .unwrap();
    let draft3 = propose_draft_tokens(&weights, main_next, &h_anchor, &mtp_live, 3).unwrap();
    println!("MTP depth-3 proposed tokens: {draft3:?}");
    assert_eq!(draft3.len(), 3);
    assert_eq!(draft3[0] as usize, mtp_top5[0].0);

    // 5. Raw Prefill (256 tokens) & Decode (20 tokens) speed benchmark (Paged BF16 & INT8)
    let bench_prompt: Vec<u32> = (0..256).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
    for (label, fmt) in [("BF16", KvFormat::Bf16), ("INT8", KvFormat::Int8)] {
        let mut adp =
            create_nemochonk_paged_adapter(&cfg, 64, 64, NEMOCHONK_PAGE_TOKENS, fmt).unwrap();
        adp.begin_request(1).unwrap();
        adp.allocate_suffix_blocks_for(1, bench_prompt.len() as u32)
            .unwrap();
        adp.record_tokens_for(1, &bench_prompt).unwrap();
        let mut g = NemoChonkRecurrentState::zeros(&cfg).unwrap();

        let tp = Instant::now();
        let pre =
            forward_prefill_paged(&weights, &bench_prompt, None, 1, 0, &mut adp, &mut g).unwrap();
        let mut next_tok = argmax_idx(&eval_f32(&pre.last_logits_f32)) as u32;
        let pre_s = tp.elapsed().as_secs_f64();

        // Warmup 2 decode steps, then time 20 decode steps.
        let mut pos = bench_prompt.len();
        for _ in 0..2 {
            adp.record_tokens_for(1, &[next_tok]).unwrap();
            let d = forward_decode_paged_batched(
                &weights,
                &[&[next_tok]],
                &[1],
                &[pos],
                &mut adp,
                &mut [&mut g],
                false,
            )
            .unwrap();
            next_tok = argmax_idx(&eval_f32(&d.logits_f32)) as u32;
            pos += 1;
        }
        let td = Instant::now();
        let decode_steps = 20usize;
        for _ in 0..decode_steps {
            adp.record_tokens_for(1, &[next_tok]).unwrap();
            let d = forward_decode_paged_batched(
                &weights,
                &[&[next_tok]],
                &[1],
                &[pos],
                &mut adp,
                &mut [&mut g],
                false,
            )
            .unwrap();
            next_tok = argmax_idx(&eval_f32(&d.logits_f32)) as u32;
            pos += 1;
        }
        let dec_s = td.elapsed().as_secs_f64();
        println!(
            "95B MXFP8 Paged-{label}: prefill 256 tok in {:.2}s ({:.1} tok/s) | decode {} tok in {:.2}s ({:.1} tok/s)",
            pre_s,
            256.0 / pre_s,
            decode_steps,
            dec_s,
            decode_steps as f64 / dec_s
        );
    }
}

// ============================================================================
// Test 15: Wave 1 — MXFP4 Draft LM Head + Fused TopK16 Sparse Sampler & MoE Gate T>=32 Parity
// ============================================================================

#[test]
fn test_15_wave1_mxfp4_draft_topk16_sparse_and_moe_gate_t32_parity() {
    // 1. Homogeneous sampled (single-SG batched dispatch), heterogeneous sampled, mixed
    //    greedy + sampled, and BF16 fallback parity for `propose_mtp_batch_lazy`.
    let cfg = make_synthetic_config(16, false);
    let mut weights = make_synthetic_weights(&cfg, 1515);
    assert!(
        weights.draft_lm_head_mxfp4.is_some(),
        "expected draft_lm_head_mxfp4 on synthetic MTP weights"
    );
    let (w_q, w_s) = weights.draft_lm_head_mxfp4.as_ref().unwrap();
    assert_eq!(
        w_q.shape().unwrap().as_ref(),
        &[cfg.vocab_size as i64, (cfg.dim / 2) as i64]
    );
    assert_eq!(
        w_s.shape().unwrap().as_ref(),
        &[cfg.vocab_size as i64, (cfg.dim / 32) as i64]
    );

    let vocab = cfg.vocab_size;
    let d_i64 = cfg.dim as i64;
    let prompt_lens = [10usize, 18, 12];
    let mut anchors = Vec::with_capacity(3);
    let mut seed_hiddens = Vec::with_capacity(3);
    let mut mtp_states = Vec::with_capacity(3);
    for (lane_idx, &plen) in prompt_lens.iter().enumerate() {
        let prompt: Vec<u32> = (0..plen)
            .map(|i| ((i * (3 + lane_idx * 2) + 7 + lane_idx) % vocab) as u32)
            .collect();
        let mut fc = NemoChonkFlatCache::new(&cfg).unwrap();
        let pre = forward_flat(&weights, &prompt, None, &mut fc).unwrap();
        let h_pre = pre
            .hidden_h_final
            .slice(&[0, 0], &[(plen - 1) as i64, d_i64])
            .unwrap();
        let h_anchor = pre
            .hidden_h_final
            .slice(&[(plen - 1) as i64, 0], &[plen as i64, d_i64])
            .unwrap();
        let anchor_tok = argmax_idx(&eval_f32(&pre.last_logits_f32)) as u32;
        let mut st = NemoChonkMtpState::new(1);
        forward_mtp_kv_only(&weights, &prompt[1..], &h_pre, &mut st).unwrap();
        anchors.push(anchor_tok);
        seed_hiddens.push(h_anchor);
        mtp_states.push(st);
    }

    // 1a. All-greedy wave: verify `mxfp4_lm_head_argmax` produces valid IDs matching solo.
    {
        let greedy_cfg = SamplingConfig {
            temperature: Some(0.0),
            top_k: None,
            top_p: None,
            min_p: None,
        };
        let mut rngs: Vec<rand::rngs::StdRng> = (0..3)
            .map(|i| rand::rngs::StdRng::seed_from_u64(500 + i as u64))
            .collect();
        let mut batch_lanes = Vec::with_capacity(3);
        let (r0, rest) = rngs.split_at_mut(1);
        let (r1, r2) = rest.split_at_mut(1);
        let rng_refs: [&mut dyn rand::Rng; 3] = [&mut r0[0], &mut r1[0], &mut r2[0]];
        for (i, rng) in rng_refs.into_iter().enumerate() {
            batch_lanes.push(MtpBatchProposalLane {
                anchor: anchors[i],
                seed_hidden: &seed_hiddens[i],
                state: &mtp_states[i],
                max_drafts: 3,
                sampling_config: greedy_cfg,
                rng,
            });
        }
        let batched = propose_mtp_batch_lazy(&weights, &mut batch_lanes).unwrap();
        for (i, prop) in batched.iter().enumerate() {
            assert!(prop.device_draft_sparse.is_none());
            let ids = prop
                .device_draft_ids
                .as_ref()
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            assert_eq!(ids.len(), 3);
            for &id in &ids {
                assert!(id >= 0 && (id as usize) < vocab);
            }
            let mut solo_rng = rand::rngs::StdRng::seed_from_u64(500 + i as u64);
            let mut solo = [MtpBatchProposalLane {
                anchor: anchors[i],
                seed_hidden: &seed_hiddens[i],
                state: &mtp_states[i],
                max_drafts: 3,
                sampling_config: greedy_cfg,
                rng: &mut solo_rng,
            }];
            let solo_prop = propose_mtp_batch_lazy(&weights, &mut solo).unwrap();
            let solo_ids = solo_prop[0]
                .device_draft_ids
                .as_ref()
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            assert_eq!(ids, solo_ids, "greedy MXFP4 batch != solo for lane {i}");
        }
    }

    // 1b. Homogeneous all-sampled wave (hits 1-dispatch batched `sparse_topk16_sample` fast path!).
    {
        let sampled_cfg = SamplingConfig {
            temperature: Some(0.9),
            top_k: Some(8),
            top_p: Some(0.95),
            min_p: Some(0.01),
        };
        let mut rngs: Vec<rand::rngs::StdRng> = (0..3)
            .map(|i| rand::rngs::StdRng::seed_from_u64(600 + i as u64))
            .collect();
        let (r0, rest) = rngs.split_at_mut(1);
        let (r1, r2) = rest.split_at_mut(1);
        let rng_refs: [&mut dyn rand::Rng; 3] = [&mut r0[0], &mut r1[0], &mut r2[0]];
        let mut batch_lanes = Vec::with_capacity(3);
        for (i, rng) in rng_refs.into_iter().enumerate() {
            batch_lanes.push(MtpBatchProposalLane {
                anchor: anchors[i],
                seed_hidden: &seed_hiddens[i],
                state: &mtp_states[i],
                max_drafts: 3,
                sampling_config: sampled_cfg,
                rng,
            });
        }
        let batched = propose_mtp_batch_lazy(&weights, &mut batch_lanes).unwrap();
        for (i, prop) in batched.iter().enumerate() {
            let b_ids = prop
                .device_draft_ids
                .as_ref()
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            let b_sp = prop.device_draft_sparse.as_ref().unwrap();
            assert_eq!(b_sp.ids.shape().unwrap().as_ref(), &[3, 8]);
            assert_eq!(b_sp.probs.shape().unwrap().as_ref(), &[3, 8]);
            let b_sp_probs = eval_f32(&b_sp.probs);
            for step in 0..3 {
                let row_sum: f32 = b_sp_probs[step * 8..(step + 1) * 8].iter().sum();
                assert!(
                    (row_sum - 1.0).abs() < 1e-4,
                    "lane {i} step {step} sparse probs do not sum to 1: {row_sum}"
                );
            }

            // Compare against solo lane with identical RNG seed.
            let mut solo_rng = rand::rngs::StdRng::seed_from_u64(600 + i as u64);
            let mut solo = [MtpBatchProposalLane {
                anchor: anchors[i],
                seed_hidden: &seed_hiddens[i],
                state: &mtp_states[i],
                max_drafts: 3,
                sampling_config: sampled_cfg,
                rng: &mut solo_rng,
            }];
            let solo_prop = propose_mtp_batch_lazy(&weights, &mut solo).unwrap();
            let s_ids = solo_prop[0]
                .device_draft_ids
                .as_ref()
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            let s_sp_probs = eval_f32(&solo_prop[0].device_draft_sparse.as_ref().unwrap().probs);
            assert_eq!(
                b_ids, s_ids,
                "homogeneous sampled MXFP4 batch != solo IDs for lane {i}"
            );
            let prob_diff = max_abs_diff(&b_sp_probs, &s_sp_probs);
            assert!(
                prob_diff < 5e-3,
                "homogeneous sampled MXFP4 batch != solo probs for lane {i}: diff={prob_diff}"
            );
        }
    }

    // 1c. Small-vocab fallback (`vocab < 16`) & BF16 fallback (`draft_lm_head_mxfp4 = None`):
    {
        let mut small_cfg = make_synthetic_config(16, false);
        small_cfg.vocab_size = 12;
        let small_weights = make_synthetic_weights(&small_cfg, 1599);
        assert!(small_weights.draft_lm_head_mxfp4.is_some());
        let prompt: Vec<u32> = (0..8).map(|i| (i % 12) as u32).collect();
        let mut fc = NemoChonkFlatCache::new(&small_cfg).unwrap();
        let pre = forward_flat(&small_weights, &prompt, None, &mut fc).unwrap();
        let h_pre = pre
            .hidden_h_final
            .slice(&[0, 0], &[7, small_cfg.dim as i64])
            .unwrap();
        let h_anchor = pre
            .hidden_h_final
            .slice(&[7, 0], &[8, small_cfg.dim as i64])
            .unwrap();
        let mut st = NemoChonkMtpState::new(1);
        forward_mtp_kv_only(&small_weights, &prompt[1..], &h_pre, &mut st).unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(707);
        let mut lanes = [MtpBatchProposalLane {
            anchor: 3,
            seed_hidden: &h_anchor,
            state: &st,
            max_drafts: 2,
            sampling_config: SamplingConfig {
                temperature: Some(0.8),
                top_k: None,
                top_p: Some(0.95),
                min_p: Some(0.0),
            },
            rng: &mut rng,
        }];
        let props = propose_mtp_batch_lazy(&small_weights, &mut lanes).unwrap();
        let ids = props[0]
            .device_draft_ids
            .as_ref()
            .unwrap()
            .to_int32()
            .unwrap()
            .to_vec();
        assert_eq!(ids.len(), 2);
        for &id in &ids {
            assert!(
                (0..12).contains(&id),
                "small-vocab draft id out of range: {id}"
            );
        }
        let sp = props[0].device_draft_sparse.as_ref().unwrap();
        assert_eq!(sp.ids.shape().unwrap().as_ref(), &[2, 12]);
    }

    // Also verify BF16 fallback (`draft_lm_head_mxfp4 = None`) still works cleanly.
    {
        let saved = weights.draft_lm_head_mxfp4.take();
        let mut rng = rand::rngs::StdRng::seed_from_u64(808);
        let mut lanes = [MtpBatchProposalLane {
            anchor: anchors[0],
            seed_hidden: &seed_hiddens[0],
            state: &mtp_states[0],
            max_drafts: 2,
            sampling_config: SamplingConfig {
                temperature: Some(0.8),
                top_k: Some(8),
                top_p: Some(0.95),
                min_p: Some(0.01),
            },
            rng: &mut rng,
        }];
        let props = propose_mtp_batch_lazy(&weights, &mut lanes).unwrap();
        let ids = props[0]
            .device_draft_ids
            .as_ref()
            .unwrap()
            .to_int32()
            .unwrap()
            .to_vec();
        assert_eq!(ids.len(), 2);
        for &id in &ids {
            assert!(id >= 0 && (id as usize) < vocab);
        }
        weights.draft_lm_head_mxfp4 = saved;
    }

    // 2. MoE `gate_w` routing parity at `T >= 32` vs `T < 32` (both use exact FP32 `lm_head_f32`).
    let moe_block = weights
        .blocks
        .iter()
        .find_map(|b| match &b.ffn {
            NemoChonkBlockFfn::Moe(m) => Some(m),
            _ => None,
        })
        .expect("synthetic config must have an MoE block");
    let moe_cfg = cfg.moe.as_ref().expect("moe config");
    let mut rng = Lcg::new(1522);
    let x_sc_36 = rng.bf16(&[36, cfg.dim as i64], 0.5);
    let x_ffn_36 = rng.bf16(&[36, cfg.dim as i64], 0.5);
    let (u_routed_36, u_shared_36) = forward_moe_routed_and_shared(
        &x_sc_36,
        &x_ffn_36,
        moe_block,
        moe_cfg,
        cfg.squared_relu_tanh_clamp_scale,
        cfg.norm_eps,
    )
    .unwrap();
    // Compare first 16 rows run in a `T=16 < 32` batch against rows 0..16 of `T=36`.
    let x_sc_16 = x_sc_36.slice_axis(0, 0, 16).unwrap();
    let x_ffn_16 = x_ffn_36.slice_axis(0, 0, 16).unwrap();
    let (u_routed_16, u_shared_16) = forward_moe_routed_and_shared(
        &x_sc_16,
        &x_ffn_16,
        moe_block,
        moe_cfg,
        cfg.squared_relu_tanh_clamp_scale,
        cfg.norm_eps,
    )
    .unwrap();
    let r36 = eval_f32(&u_routed_36.slice_axis(0, 0, 16).unwrap());
    let r16 = eval_f32(&u_routed_16);
    let s36 = eval_f32(&u_shared_36.slice_axis(0, 0, 16).unwrap());
    let s16 = eval_f32(&u_shared_16);
    let cos_r = cosine_sim(&r36, &r16);
    let cos_s = cosine_sim(&s36, &s16);
    assert!(
        cos_r > 0.999 && cos_s > 0.999,
        "MoE T>=32 gate diverged from T<32 lm_head_f32: cos_routed={cos_r}, cos_shared={cos_s}"
    );
}

// ============================================================================
// Test 16: MoE Router Close-Score Exact FP32 Parity Across T=31 vs T=32
// ============================================================================

#[test]
fn test_16_moe_router_close_score_parity_across_t31_vs_t32() {
    let cfg = make_synthetic_config(16, false);
    let mut weights = make_synthetic_weights(&cfg, 1616);
    let moe_cfg = cfg.moe.as_ref().expect("moe config");
    let d = cfg.dim;
    let num_experts = moe_cfg.num_experts;
    let top_k = moe_cfg.num_experts_per_tok;
    assert!(
        num_experts >= top_k + 2,
        "need at least top_k + 2 experts for close-score boundary test"
    );

    // Construct BF16 `x_sc` and `gate_w` so two boundary experts differ by
    // `2^-10 (~9.77e-4)` around `1.0`, which is strictly smaller than half a
    // BF16 ULP at `1.0` (`2^-7 / 2 = 0.00390625`). Rounding logits through BF16
    // collapses both to `1.0` and flips selection to the lower expert index
    // (`top_k - 1` instead of `top_k`). Exact FP32 (`lm_head_f32`) keeps
    // `1.0009765625 > 1.0` across all row counts including `T=31` vs `T=32`.
    let eps = 1.0f32 / 1024.0; // exact power-of-2 in BF16 (~9.77e-4)
    let mut gate_f32 = vec![0.0f32; num_experts * d];
    for e in 0..(top_k - 1) {
        gate_f32[e * d] = 2.0;
    }
    let losing_expert = top_k - 1;
    let winning_expert = top_k;
    gate_f32[losing_expert * d] = 1.0;
    gate_f32[winning_expert * d] = 1.0;
    gate_f32[winning_expert * d + 1] = 1.0;
    let gate_w = MxArray::from_float32(&gate_f32, &[num_experts as i64, d as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let mut x_f32 = vec![0.0f32; 32 * d];
    for row in 0..32 {
        x_f32[row * d] = 1.0;
        x_f32[row * d + 1] = eps;
        // Distinct non-zero entries in later columns so routed experts produce
        // non-trivial outputs without affecting the dot product with `gate_w`.
        x_f32[row * d + 2] = 0.25 + (row as f32) * 0.01;
    }
    let x_sc_32 = MxArray::from_float32(&x_f32, &[32, d as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let x_sc_31 = x_sc_32.slice_axis(0, 0, 31).unwrap();
    let x_sc_1 = x_sc_32.slice_axis(0, 0, 1).unwrap();

    // 1. Direct `lm_head_f32` + `moe_router` check across T=1, T=31, T=32.
    let route_ids = |x: &MxArray| -> Vec<i32> {
        let logits = lm_head_f32(x, &gate_w).unwrap();
        let (idx, _w) = moe_router(
            &logits,
            None,
            top_k as u32,
            moe_cfg.routed_scale,
            moe_cfg.bias_in_logit_space(),
        )
        .unwrap();
        idx.to_int32().unwrap().to_vec()
    };
    let idx_1 = route_ids(&x_sc_1);
    let idx_31 = route_ids(&x_sc_31);
    let idx_32 = route_ids(&x_sc_32);
    assert_eq!(
        &idx_32[..31 * top_k],
        &idx_31[..],
        "T=32 != T=31 router indices"
    );
    assert_eq!(&idx_32[..top_k], &idx_1[..], "T=32 != T=1 router indices");
    for row in 0..32 {
        let row_slice = &idx_32[row * top_k..(row + 1) * top_k];
        assert!(
            row_slice.contains(&(winning_expert as i32)),
            "row {row} failed to select close-score winning expert {winning_expert}: {row_slice:?}"
        );
        assert!(
            !row_slice.contains(&(losing_expert as i32)),
            "row {row} wrongly selected BF16-tied losing expert {losing_expert}: {row_slice:?}"
        );
    }

    // 2. Full `forward_moe_routed_and_shared` parity across T=31 vs T=32 with the close-score gate.
    let moe_block = weights
        .blocks
        .iter_mut()
        .find_map(|b| match &mut b.ffn {
            NemoChonkBlockFfn::Moe(m) => Some(m),
            _ => None,
        })
        .expect("synthetic config must have an MoE block");
    moe_block.gate_w = gate_w;
    moe_block.router_biases = None;

    let (u_routed_31, _) = forward_moe_routed_and_shared(
        &x_sc_31,
        &x_sc_31,
        moe_block,
        moe_cfg,
        cfg.squared_relu_tanh_clamp_scale,
        cfg.norm_eps,
    )
    .unwrap();
    let (u_routed_32, _) = forward_moe_routed_and_shared(
        &x_sc_32,
        &x_sc_32,
        moe_block,
        moe_cfg,
        cfg.squared_relu_tanh_clamp_scale,
        cfg.norm_eps,
    )
    .unwrap();
    let r31 = eval_f32(&u_routed_31);
    let r32 = eval_f32(&u_routed_32.slice_axis(0, 0, 31).unwrap());
    let diff = max_abs_diff(&r31, &r32);
    assert!(
        diff < 1e-2,
        "forward_moe_routed_and_shared diverged across T=31 vs T=32 close-score boundary: max_abs_diff={diff}"
    );
}

// ============================================================================
// Test 17: Native Shard Loading Rejects Path Traversal and Non-Regular Files
// ============================================================================

#[test]
fn test_17_native_shard_loading_rejects_traversal_and_non_regular_files() {
    let cfg = make_synthetic_config(16, false);
    let opts = NemoChonkWeightLoadOptions::all();
    let base = std::env::temp_dir().join(format!(
        "nemochonk_shard_sec_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&base).unwrap();

    let run_case = |name: &str, index_json: &str| -> String {
        let dir = base.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), index_json).unwrap();
        let err = NemoChonkWeights::load_from_dir(&dir, &cfg, &opts)
            .err()
            .unwrap_or_else(|| panic!("case '{name}' unexpectedly succeeded"));
        err.reason
    };

    // 1. Parent-directory traversal (`..`) rejected.
    let err_parent = run_case(
        "parent_dir",
        r#"{"weight_map": {"tok_embeddings.weight": "../outside.safetensors"}}"#,
    );
    assert!(
        err_parent.contains("disallowed shard path"),
        "unexpected error for '..': {err_parent}"
    );

    // 2. Nested parent-directory traversal (`sub/../../outside.safetensors`) rejected.
    let err_nested = run_case(
        "nested_parent",
        r#"{"weight_map": {"tok_embeddings.weight": "sub/../../outside.safetensors"}}"#,
    );
    assert!(
        err_nested.contains("disallowed shard path"),
        "unexpected error for nested '..': {err_nested}"
    );

    // 3. Absolute shard path rejected.
    let err_abs = run_case(
        "abs_path",
        r#"{"weight_map": {"tok_embeddings.weight": "/etc/passwd"}}"#,
    );
    assert!(
        err_abs.contains("absolute shard path"),
        "unexpected error for absolute path: {err_abs}"
    );

    // 4. Empty and `.` shard paths rejected.
    let err_empty = run_case(
        "empty_path",
        r#"{"weight_map": {"tok_embeddings.weight": ""}}"#,
    );
    assert!(
        err_empty.contains("empty or NUL"),
        "unexpected error for empty path: {err_empty}"
    );
    let err_dot = run_case(
        "dot_path",
        r#"{"weight_map": {"tok_embeddings.weight": "."}}"#,
    );
    assert!(
        err_dot.contains("invalid shard path"),
        "unexpected error for '.' path: {err_dot}"
    );

    // 5. Directory named as a shard rejected as non-regular file.
    {
        let dir = base.join("dir_shard");
        std::fs::create_dir_all(dir.join("model.safetensors")).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map": {"tok_embeddings.weight": "model.safetensors"}}"#,
        )
        .unwrap();
        let err = NemoChonkWeights::load_from_dir(&dir, &cfg, &opts)
            .err()
            .expect("directory shard must fail");
        assert!(
            err.reason.contains("non-regular") || err.reason.contains("Failed to open"),
            "unexpected error for directory shard: {}",
            err.reason
        );
    }

    // 6. Unix FIFO named as a shard must be rejected immediately without blocking.
    #[cfg(unix)]
    {
        let dir = base.join("fifo_shard");
        std::fs::create_dir_all(&dir).unwrap();
        let fifo_path = dir.join("model.safetensors");
        let c_path = std::ffi::CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map": {"tok_embeddings.weight": "model.safetensors"}}"#,
        )
        .unwrap();
        let err = NemoChonkWeights::load_from_dir(&dir, &cfg, &opts)
            .err()
            .expect("FIFO shard must fail without blocking");
        assert!(
            err.reason.contains("non-regular"),
            "unexpected error for FIFO shard: {}",
            err.reason
        );
    }

    // 7. Valid HuggingFace-style relative symlink pointing to a regular blob file
    //    must still be accepted by the regular-file check (fails later only because
    //    the tiny stub blob is not a full model, NOT with a path/non-regular error).
    #[cfg(unix)]
    {
        let blob_dir = base.join("blobs");
        let snap_dir = base.join("snapshots").join("rev1");
        std::fs::create_dir_all(&blob_dir).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();
        let blob_path = blob_dir.join("deadbeef");
        let dummy = MxArray::from_float32(&[1.0, 2.0], &[2]).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert("stub".to_string(), dummy);
        save_safetensors(&blob_path, &mut tensors, None).unwrap();
        std::os::unix::fs::symlink(
            Path::new("../../blobs/deadbeef"),
            snap_dir.join("model.safetensors"),
        )
        .unwrap();
        std::fs::write(
            snap_dir.join("model.safetensors.index.json"),
            r#"{"weight_map": {"stub": "model.safetensors"}}"#,
        )
        .unwrap();
        let err = NemoChonkWeights::load_from_dir(&snap_dir, &cfg, &opts)
            .err()
            .expect("stub checkpoint missing tok_embeddings");
        assert!(
            !err.reason.contains("non-regular") && !err.reason.contains("disallowed"),
            "HF-style symlink to regular blob was wrongly rejected: {}",
            err.reason
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_mtp_verify_batched_b4_k4_zero_copy_lanes_and_boundary_parity() {
    // Verify B=4, K=4 zero-copy `gdp_verify_deferred_lanes` + batched `commit_lanes_batch`
    // with mixed `keep = [4, 2, 1, 0]` AND a mid-commit 32-token block boundary snapshot
    // (`keep_at_block = 2 < keep = 4` on lane 0 crossing row 32) matches serial single-lane
    // paged decode bit-for-bit across all GDP recurrent + conv states and subsequent logits.
    let cfg = make_synthetic_config(16, false);
    let weights = make_synthetic_weights(&cfg, 9191);

    // Lane 0 starts at pos 30 so keep=4 advances 30 -> 34, crossing boundary row 32 at keep_at_block=2!
    let prompts: [Vec<u32>; 4] = [
        (0..30u32).map(|i| 1 + ((i * 7) % 120)).collect(),
        vec![3, 7, 11, 15, 19, 23, 27, 31, 35],
        vec![4, 8, 12, 16, 20, 24],
        vec![5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45],
    ];
    let verify_cands: [[u32; 4]; 4] = [
        [51, 52, 53, 54],
        [61, 62, 63, 64],
        [71, 72, 73, 74],
        [81, 82, 83, 84],
    ];
    let keeps: [usize; 4] = [4, 2, 1, 0];
    let boundary_keep_lane0: usize = 2; // pos 30 + 2 == 32
    let followup: [u32; 4] = [91, 92, 93, 94];

    // 1. Build serial single-lane paged references for each lane:
    //    - verify logits at each of the K=4 steps
    //    - committed GDP state after `keeps[lane]` steps
    //    - boundary GDP state for lane 0 after `boundary_keep_lane0` steps (row 32)
    //    - followup 1-step logits after commit
    let mut ref_verify_logits: Vec<Vec<Vec<f32>>> = Vec::with_capacity(4);
    let mut ref_committed_gdp: Vec<NemoChonkRecurrentState> = Vec::with_capacity(4);
    let mut ref_boundary_lane0: Option<NemoChonkRecurrentState> = None;
    let mut ref_followup_logits: Vec<Vec<f32>> = Vec::with_capacity(4);

    for lane in 0..4 {
        let mut ref_adapter =
            create_nemochonk_paged_adapter(&cfg, 32, 32, 8, KvFormat::Bf16).unwrap();
        let sid = 10u32 + lane as u32;
        let mut ref_gdp = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        ref_adapter.begin_request(sid).unwrap();
        ref_adapter
            .allocate_suffix_blocks_for(sid, prompts[lane].len() as u32)
            .unwrap();
        ref_adapter.record_tokens_for(sid, &prompts[lane]).unwrap();
        let _ = forward_prefill_paged(
            &weights,
            &prompts[lane],
            None,
            sid,
            0,
            &mut ref_adapter,
            &mut ref_gdp,
        )
        .unwrap();

        let mut lane_ver = Vec::with_capacity(4);
        let mut ref_gdp_at_keep = if keeps[lane] == 0 {
            Some(ref_gdp.clone())
        } else {
            None
        };
        for (step, &cand_tok) in verify_cands[lane].iter().enumerate() {
            let pos = prompts[lane].len() + step;
            let tok = [cand_tok];
            ref_adapter.record_tokens_for(sid, &tok).unwrap();
            let out = forward_decode_paged_batched(
                &weights,
                &[&tok],
                &[sid],
                &[pos],
                &mut ref_adapter,
                &mut [&mut ref_gdp],
                false,
            )
            .unwrap();
            lane_ver.push(eval_f32(&out.logits_f32));
            if step + 1 == keeps[lane] {
                ref_gdp_at_keep = Some(ref_gdp.clone());
            }
            if lane == 0 && step + 1 == boundary_keep_lane0 {
                ref_boundary_lane0 = Some(ref_gdp.clone());
            }
        }
        ref_verify_logits.push(lane_ver);
        let mut committed = ref_gdp_at_keep.unwrap();
        ref_committed_gdp.push(committed.clone());

        // Roll back rejected tokens on ref adapter and run 1 followup decode step.
        let discard = (4 - keeps[lane]) as u32;
        if discard > 0 {
            ref_adapter.rollback_last_tokens_for(sid, discard).unwrap();
        }
        let f_pos = prompts[lane].len() + keeps[lane];
        let f_tok = [followup[lane]];
        ref_adapter.record_tokens_for(sid, &f_tok).unwrap();
        let f_out = forward_decode_paged_batched(
            &weights,
            &[&f_tok],
            &[sid],
            &[f_pos],
            &mut ref_adapter,
            &mut [&mut committed],
            false,
        )
        .unwrap();
        ref_followup_logits.push(eval_f32(&f_out.logits_f32));
    }

    // 2. Run batched [B=4, K=4] paged verify via `forward_decode_paged_batched_device`!
    let mut adapter = create_nemochonk_paged_adapter(&cfg, 32, 64, 8, KvFormat::Bf16).unwrap();
    let seq_ids = [100u32, 200u32, 300u32, 400u32];
    let mut gdp_states: Vec<NemoChonkRecurrentState> = (0..4)
        .map(|_| NemoChonkRecurrentState::zeros(&cfg).unwrap())
        .collect();
    for lane in 0..4 {
        let sid = seq_ids[lane];
        adapter.begin_request(sid).unwrap();
        adapter
            .allocate_suffix_blocks_for(sid, prompts[lane].len() as u32)
            .unwrap();
        adapter.record_tokens_for(sid, &prompts[lane]).unwrap();
        let _ = forward_prefill_paged(
            &weights,
            &prompts[lane],
            None,
            sid,
            0,
            &mut adapter,
            &mut gdp_states[lane],
        )
        .unwrap();
    }

    let start_pos: [usize; 4] = [
        prompts[0].len(),
        prompts[1].len(),
        prompts[2].len(),
        prompts[3].len(),
    ];
    let mut flat_ids = Vec::with_capacity(16);
    for lane in 0..4 {
        adapter
            .record_tokens_for(seq_ids[lane], &verify_cands[lane])
            .unwrap();
        for &tok in &verify_cands[lane] {
            flat_ids.push(tok as i32);
        }
    }
    let dev_toks = MxArray::from_int32(&flat_ids, &[16]).unwrap();
    let ver = {
        let mut state_refs: Vec<&mut NemoChonkRecurrentState> = gdp_states.iter_mut().collect();
        forward_decode_paged_batched_device(
            &weights,
            &dev_toks,
            4,
            4,
            &seq_ids,
            &start_pos,
            &mut adapter,
            &mut state_refs,
            true,
            LmHeadMode::LogitsF32,
        )
        .unwrap()
    };

    let v = cfg.vocab_size;
    let ver_logits = eval_f32(&ver.head_output);
    for lane in 0..4 {
        for step in 0..4 {
            let got = &ver_logits[(lane * 4 + step) * v..(lane * 4 + step + 1) * v];
            let diff = max_abs_diff(&ref_verify_logits[lane][step], got);
            assert!(
                diff < 4e-3,
                "B=4,K=4 verify logit mismatch lane={lane} step={step}: max_diff={diff}"
            );
        }
    }

    // 3. Batch-commit ALL 4 lanes with mixed `keep = [4, 2, 1, 0]` in ONE call,
    //    AND extract lane 0's boundary snapshot at row 32 (`keep_at_block = 2`)!
    let tape = ver.gdp_tape.expect("save_tape=true must return gdp_tape");
    let commit_reqs: Vec<(usize, usize, usize)> = (0..4)
        .map(|lane| (lane, keeps[lane], start_pos[lane] + keeps[lane]))
        .collect();
    let committed_states = tape.commit_lanes_batch(&commit_reqs).unwrap();
    assert_eq!(committed_states.len(), 4);

    let boundary_batch = tape
        .commit_lanes_batch(&[(0, boundary_keep_lane0, 32)])
        .unwrap();
    let mut boundary_single = gdp_states[0].clone();
    tape.commit_lane_step(0, boundary_keep_lane0, &mut boundary_single, 32)
        .unwrap();

    // Assert every layer's committed (rec_state, conv_state) matches serial reference!
    // (Allow <= 1e-4 for FP32 FMA/bf16 projection rounding between M=16 NAX and M=1 GEMV;
    //  `boundary_batch` vs `boundary_single` MUST be 0.0 bit-exact!)
    let ref_b0 = ref_boundary_lane0.unwrap();
    for l in 0..cfg.num_gdp_layers() {
        let bb_rec = eval_f32(&boundary_batch[0].layers[l].rec_state);
        let bs_rec = eval_f32(&boundary_single.layers[l].rec_state);
        assert_eq!(
            max_abs_diff(&bb_rec, &bs_rec),
            0.0,
            "boundary batch vs commit_lane_step rec_state must be bit-exact at layer {l}"
        );
        let bb_conv = eval_f32(&boundary_batch[0].layers[l].conv_state);
        let bs_conv = eval_f32(&boundary_single.layers[l].conv_state);
        assert_eq!(
            max_abs_diff(&bb_conv, &bs_conv),
            0.0,
            "boundary batch vs commit_lane_step conv_state must be bit-exact at layer {l}"
        );
        let ref_b0_rec = eval_f32(&ref_b0.layers[l].rec_state);
        let ref_b0_conv = eval_f32(&ref_b0.layers[l].conv_state);
        let b_rec_diff = max_abs_diff(&bb_rec, &ref_b0_rec);
        let b_conv_diff = max_abs_diff(&bb_conv, &ref_b0_conv);
        assert!(
            b_rec_diff < 5e-3 && b_conv_diff < 5e-3,
            "lane 0 boundary snapshot mismatch at layer {l}: rec_diff={b_rec_diff}, conv_diff={b_conv_diff}"
        );
    }

    for lane in 0..4 {
        assert_eq!(
            committed_states[lane].seq_len,
            start_pos[lane] + keeps[lane]
        );
        for l in 0..cfg.num_gdp_layers() {
            let got_rec = eval_f32(&committed_states[lane].layers[l].rec_state);
            let ref_rec = eval_f32(&ref_committed_gdp[lane].layers[l].rec_state);
            let got_conv = eval_f32(&committed_states[lane].layers[l].conv_state);
            let ref_conv = eval_f32(&ref_committed_gdp[lane].layers[l].conv_state);
            if keeps[lane] == 0 {
                // keep=0 MUST be 0.0 bit-exact with pre-verify state!
                assert_eq!(
                    max_abs_diff(&got_rec, &ref_rec),
                    0.0,
                    "lane {lane} keep=0 rec_state must be bit-exact at layer {l}"
                );
                assert_eq!(
                    max_abs_diff(&got_conv, &ref_conv),
                    0.0,
                    "lane {lane} keep=0 conv_state must be bit-exact at layer {l}"
                );
            } else {
                let rec_diff = max_abs_diff(&got_rec, &ref_rec);
                let conv_diff = max_abs_diff(&got_conv, &ref_conv);
                assert!(
                    rec_diff < 5e-3 && conv_diff < 5e-3,
                    "lane {lane} (keep={}) committed GDP mismatch at layer {l}: rec_diff={rec_diff}, conv_diff={conv_diff}",
                    keeps[lane]
                );
            }
        }
    }

    // 4. Roll back rejected KV slots, install committed GDP states, and verify followup decode!
    gdp_states = committed_states;
    let f_pos: [usize; 4] = [
        start_pos[0] + keeps[0],
        start_pos[1] + keeps[1],
        start_pos[2] + keeps[2],
        start_pos[3] + keeps[3],
    ];
    for lane in 0..4 {
        let discard = (4 - keeps[lane]) as u32;
        if discard > 0 {
            adapter
                .rollback_last_tokens_for(seq_ids[lane], discard)
                .unwrap();
        }
        adapter
            .record_tokens_for(seq_ids[lane], &[followup[lane]])
            .unwrap();
    }
    let f_toks: [[u32; 1]; 4] = [[followup[0]], [followup[1]], [followup[2]], [followup[3]]];
    let f_slices: [&[u32]; 4] = [&f_toks[0], &f_toks[1], &f_toks[2], &f_toks[3]];
    let f_out = {
        let mut state_refs: Vec<&mut NemoChonkRecurrentState> = gdp_states.iter_mut().collect();
        forward_decode_paged_batched(
            &weights,
            &f_slices,
            &seq_ids,
            &f_pos,
            &mut adapter,
            &mut state_refs,
            false,
        )
        .unwrap()
    };
    let f_logits = eval_f32(&f_out.logits_f32);
    for lane in 0..4 {
        let got = &f_logits[lane * v..(lane + 1) * v];
        let diff = max_abs_diff(&ref_followup_logits[lane], got);
        assert!(
            diff < 5e-3,
            "lane {lane} (keep={}) post-commit followup logit mismatch: max_diff={diff}",
            keeps[lane]
        );
    }
}

// ============================================================================
// End-to-End Paged FP8 KV + FP8 Index Prefill, Decode, Verify/Rollback & MTP
// ============================================================================

#[test]
fn test_paged_fp8_kv_and_fp8_index_prefill_decode_mtp_parity() {
    let topk = 16usize;
    let mut cfg = make_synthetic_config(topk, false);
    if let Some(ref mut dsa) = cfg.dsa {
        dsa.fp8_kv_cache = true;
        dsa.fp8_indexer = true;
    }
    if let Some(ref mut mtp) = cfg.mtp
        && let Some(ref mut dsa) = mtp.dsa
    {
        dsa.fp8_kv_cache = true;
        dsa.fp8_indexer = true;
    }
    let weights = make_synthetic_weights(&cfg, 7777);

    // 1 & 2. Paged FP8 KV + FP8 Index prefill, decode, and multi-row [B=2, K=4] verify/rollback
    //        (gated on CUDA where `LayerKVPool` supports 6-plane `Fp8E4M3Ue8m0` pools).
    if mlx_core::kernels::nemochonk::cuda_kernels_available() {
        let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 5) % 128).collect();
        let decode_tokens: Vec<u32> = (0..12).map(|i| (i * 11 + 3) % 128).collect();

        let mut paged_bf16 =
            create_nemochonk_paged_adapter(&cfg, 32, 32, 8, KvFormat::Bf16).unwrap();
        paged_bf16.begin_request(1).unwrap();
        paged_bf16
            .allocate_suffix_blocks_for(1, (prompt.len() + decode_tokens.len()) as u32)
            .unwrap();
        paged_bf16.record_tokens_for(1, &prompt).unwrap();
        let mut gdp_bf16 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        let bf16_pre = forward_prefill_paged(
            &weights,
            &prompt,
            None,
            1,
            0,
            &mut paged_bf16,
            &mut gdp_bf16,
        )
        .unwrap();
        let bf16_pre_logits = eval_f32(&bf16_pre.last_logits_f32);

        let mut paged_fp8 = create_nemochonk_paged_adapter(&cfg, 32, 32, 8, KvFormat::Fp8).unwrap();
        assert_eq!(
            paged_fp8.layer_kv_pool().cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::Fp8E4M3Ue8m0
        );
        assert_eq!(
            paged_fp8.layer_kv_pool().index_dtype(),
            mlx_paged_attn::metal::MetalDtype::Fp8E4M3Ue8m0
        );
        paged_fp8.begin_request(1).unwrap();
        paged_fp8
            .allocate_suffix_blocks_for(1, (prompt.len() + decode_tokens.len()) as u32)
            .unwrap();
        paged_fp8.record_tokens_for(1, &prompt).unwrap();
        let mut gdp_fp8 = NemoChonkRecurrentState::zeros(&cfg).unwrap();
        let fp8_pre =
            forward_prefill_paged(&weights, &prompt, None, 1, 0, &mut paged_fp8, &mut gdp_fp8)
                .unwrap();
        let fp8_pre_logits = eval_f32(&fp8_pre.last_logits_f32);
        let cos_pre = cosine_sim(&bf16_pre_logits, &fp8_pre_logits);
        assert!(
            cos_pre > 0.998,
            "Paged FP8 vs BF16 prefill cosine={cos_pre}"
        );
        assert_eq!(argmax_idx(&bf16_pre_logits), argmax_idx(&fp8_pre_logits));

        for (step, &tok) in decode_tokens.iter().enumerate() {
            let pos = prompt.len() + step;
            paged_bf16.record_tokens_for(1, &[tok]).unwrap();
            paged_fp8.record_tokens_for(1, &[tok]).unwrap();

            let bf_out = forward_decode_paged_batched(
                &weights,
                &[&[tok]],
                &[1],
                &[pos],
                &mut paged_bf16,
                &mut [&mut gdp_bf16],
                false,
            )
            .unwrap();
            let fp_out = forward_decode_paged_batched(
                &weights,
                &[&[tok]],
                &[1],
                &[pos],
                &mut paged_fp8,
                &mut [&mut gdp_fp8],
                false,
            )
            .unwrap();
            let cos = cosine_sim(&eval_f32(&bf_out.logits_f32), &eval_f32(&fp_out.logits_f32));
            assert!(
                cos > 0.995,
                "Paged FP8 vs BF16 decode step {step} (pos={pos}, topk={topk}) cosine={cos}"
            );
        }

        // Legacy no-scale `commit_native_index_write` must fail atomically on an FP8
        // index pool without clobbering the live index or scale dependency handles.
        {
            let prev_idx = paged_fp8.index_pool_array(0).unwrap();
            let prev_scale = paged_fp8.index_scale_pool_array(0).unwrap().unwrap();
            let bogus_idx =
                MxArray::zeros(prev_idx.shape().unwrap().as_ref(), Some(DType::Uint8)).unwrap();
            let err = paged_fp8
                .commit_native_index_write(0, bogus_idx)
                .expect_err("legacy no-scale index commit must fail on Fp8E4M3Ue8m0 pool");
            assert!(err.contains("index scale"), "unexpected error: {err}");
            assert_eq!(
                paged_fp8.index_pool_array(0).unwrap().as_raw_ptr(),
                prev_idx.as_raw_ptr()
            );
            assert_eq!(
                paged_fp8
                    .index_scale_pool_array(0)
                    .unwrap()
                    .unwrap()
                    .as_raw_ptr(),
                prev_scale.as_raw_ptr()
            );
        }

        // 2. Multi-row [B=2, K=4] verify + GDP tape rollback + followup decode on Paged FP8 KV!
        let verify_cands: [[u32; 4]; 2] = [[15, 25, 35, 45], [55, 65, 75, 85]];
        let accepted = [2usize, 3usize];
        let followup: [[u32; 2]; 2] = [[91, 92], [101, 102]];
        let lane_prompts: [Vec<u32>; 2] = [
            (0..10).map(|i| (i * 5 + 1) % 128).collect(),
            (0..18).map(|i| (i * 3 + 2) % 128).collect(),
        ];

        let mut adp_ver = create_nemochonk_paged_adapter(&cfg, 64, 64, 8, KvFormat::Fp8).unwrap();
        let seq_ids = [10u32, 20u32];
        let mut gdp_ver = [
            NemoChonkRecurrentState::zeros(&cfg).unwrap(),
            NemoChonkRecurrentState::zeros(&cfg).unwrap(),
        ];
        for lane in 0..2 {
            let sid = seq_ids[lane];
            adp_ver.begin_request(sid).unwrap();
            adp_ver
                .allocate_suffix_blocks_for(sid, (lane_prompts[lane].len() + 8) as u32)
                .unwrap();
            adp_ver.record_tokens_for(sid, &lane_prompts[lane]).unwrap();
            let _ = forward_prefill_paged(
                &weights,
                &lane_prompts[lane],
                None,
                sid,
                0,
                &mut adp_ver,
                &mut gdp_ver[lane],
            )
            .unwrap();
        }

        // Reference: sequential paged FP8 decode of accepted prefix + followup tokens.
        let mut ref_followup: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
        for lane in 0..2 {
            let mut adp_ref =
                create_nemochonk_paged_adapter(&cfg, 32, 32, 8, KvFormat::Fp8).unwrap();
            adp_ref.begin_request(1).unwrap();
            adp_ref
                .allocate_suffix_blocks_for(1, (lane_prompts[lane].len() + 8) as u32)
                .unwrap();
            adp_ref.record_tokens_for(1, &lane_prompts[lane]).unwrap();
            let mut g_ref = NemoChonkRecurrentState::zeros(&cfg).unwrap();
            let _ = forward_prefill_paged(
                &weights,
                &lane_prompts[lane],
                None,
                1,
                0,
                &mut adp_ref,
                &mut g_ref,
            )
            .unwrap();
            let mut cur_pos = lane_prompts[lane].len();
            for &tok in &verify_cands[lane][..accepted[lane]] {
                adp_ref.record_tokens_for(1, &[tok]).unwrap();
                let _ = forward_decode_paged_batched(
                    &weights,
                    &[&[tok]],
                    &[1],
                    &[cur_pos],
                    &mut adp_ref,
                    &mut [&mut g_ref],
                    false,
                )
                .unwrap();
                cur_pos += 1;
            }
            for &tok in &followup[lane] {
                adp_ref.record_tokens_for(1, &[tok]).unwrap();
                let out = forward_decode_paged_batched(
                    &weights,
                    &[&[tok]],
                    &[1],
                    &[cur_pos],
                    &mut adp_ref,
                    &mut [&mut g_ref],
                    false,
                )
                .unwrap();
                ref_followup[lane].push(eval_f32(&out.logits_f32));
                cur_pos += 1;
            }
        }

        let start_pos = [lane_prompts[0].len(), lane_prompts[1].len()];
        for lane in 0..2 {
            adp_ver
                .record_tokens_for(seq_ids[lane], &verify_cands[lane])
                .unwrap();
        }
        let ver = {
            let [g0, g1] = &mut gdp_ver;
            forward_decode_paged_batched(
                &weights,
                &[&verify_cands[0], &verify_cands[1]],
                &seq_ids,
                &start_pos,
                &mut adp_ver,
                &mut [g0, g1],
                true,
            )
            .unwrap()
        };
        let tape = ver.gdp_tape.expect("save_tape=true must return gdp_tape");
        for lane in 0..2 {
            let rejected = (4 - accepted[lane]) as u32;
            adp_ver
                .rollback_last_tokens_for(seq_ids[lane], rejected)
                .unwrap();
            tape.commit_lane_step(
                lane,
                accepted[lane],
                &mut gdp_ver[lane],
                lane_prompts[lane].len() + accepted[lane],
            )
            .unwrap();
        }
        let v = cfg.vocab_size;
        for step in 0..2 {
            let t0 = [followup[0][step]];
            let t1 = [followup[1][step]];
            let fpos = [
                lane_prompts[0].len() + accepted[0] + step,
                lane_prompts[1].len() + accepted[1] + step,
            ];
            for lane in 0..2 {
                adp_ver
                    .record_tokens_for(seq_ids[lane], &[followup[lane][step]])
                    .unwrap();
            }
            let [g0, g1] = &mut gdp_ver;
            let out = forward_decode_paged_batched(
                &weights,
                &[&t0, &t1],
                &seq_ids,
                &fpos,
                &mut adp_ver,
                &mut [g0, g1],
                false,
            )
            .unwrap();
            let got_all = eval_f32(&out.logits_f32);
            for lane in 0..2 {
                let got = &got_all[lane * v..(lane + 1) * v];
                let diff = max_abs_diff(&ref_followup[lane][step], got);
                assert!(
                    diff < 5e-3,
                    "Paged FP8 post-rollback followup mismatch lane={lane} step={step}: max_diff={diff}"
                );
                assert_eq!(argmax_idx(&ref_followup[lane][step]), argmax_idx(got));
            }
        }
    }

    // 3. Flat MTP FP8-index parity vs BF16-index (`forward_mtp_kv_only`, `forward_mtp_kv_only_batched`,
    //    `propose_draft_tokens`, and `propose_mtp_batch_lazy` in BOTH dense and sparse overlay regimes!).
    let mtp_len = 24usize; // > topk = 16 -> exercises sparse MTP indexer + overlay!
    let mtp_toks: Vec<u32> = (0..mtp_len).map(|i| ((i * 13 + 7) % 128) as u32).collect();
    let mut flat_cache = NemoChonkFlatCache::new(&cfg).unwrap();
    let pre_h = forward_flat(&weights, &mtp_toks, None, &mut flat_cache)
        .unwrap()
        .hidden_h_final;
    let anchor_tok = 42u32;
    let mut shifted_ids = mtp_toks[1..].to_vec();
    shifted_ids.push(anchor_tok);

    let mut mtp_bf16 = NemoChonkMtpState::new_with_index_mode(1, false);
    let mut mtp_fp8 = NemoChonkMtpState::new_with_index_mode(1, true);
    assert!(!mtp_bf16.dsa_caches[0].uses_fp8_index());
    assert!(mtp_fp8.dsa_caches[0].uses_fp8_index());

    // Seed via `forward_mtp_kv_only` and verify FP8 index cache holds Uint8 keys + scales.
    forward_mtp_kv_only(&weights, &shifted_ids, &pre_h, &mut mtp_bf16).unwrap();
    forward_mtp_kv_only(&weights, &shifted_ids, &pre_h, &mut mtp_fp8).unwrap();
    assert_eq!(
        mtp_fp8.dsa_caches[0]
            .active_base_index_keys()
            .unwrap()
            .unwrap()
            .dtype()
            .unwrap(),
        DType::Uint8
    );
    assert_eq!(
        mtp_fp8.dsa_caches[0]
            .active_base_index_scales()
            .unwrap()
            .unwrap()
            .dtype()
            .unwrap(),
        DType::Uint8
    );

    let seed_h = pre_h
        .slice(
            &[(mtp_len - 1) as i64, 0],
            &[mtp_len as i64, cfg.dim as i64],
        )
        .unwrap();
    let drafts_bf16 = propose_draft_tokens(&weights, anchor_tok, &seed_h, &mtp_bf16, 3).unwrap();
    let drafts_fp8 = propose_draft_tokens(&weights, anchor_tok, &seed_h, &mtp_fp8, 3).unwrap();
    assert_eq!(
        drafts_bf16, drafts_fp8,
        "MTP flat FP8-index draft tokens must match BF16 FP8-roundtrip reference in sparse overlay mode"
    );

    // Batched multi-lane `forward_mtp_kv_only_batched` + `propose_mtp_batch_lazy` with FP8 index
    // compared apples-to-apples against BF16 FP8-roundtrip index (both using the same MXFP4 draft LM head)!
    let mut mtp_bf16_b0 = NemoChonkMtpState::new_with_index_mode(1, false);
    let mut mtp_bf16_b1 = NemoChonkMtpState::new_with_index_mode(1, false);
    let mut mtp_fp8_b0 = NemoChonkMtpState::new_with_index_mode(1, true);
    let mut mtp_fp8_b1 = NemoChonkMtpState::new_with_index_mode(1, true);
    let h_short = pre_h.slice_axis(0, 0, 10).unwrap();
    forward_mtp_kv_only_batched(
        &weights,
        &[&shifted_ids, &shifted_ids[..10]],
        &[&pre_h, &h_short],
        &mut [&mut mtp_bf16_b0, &mut mtp_bf16_b1],
    )
    .unwrap();
    forward_mtp_kv_only_batched(
        &weights,
        &[&shifted_ids, &shifted_ids[..10]],
        &[&pre_h, &h_short],
        &mut [&mut mtp_fp8_b0, &mut mtp_fp8_b1],
    )
    .unwrap();
    assert_eq!(mtp_fp8_b0.committed_len(), mtp_len);
    assert_eq!(mtp_fp8_b1.committed_len(), 10);

    let greedy_cfg = SamplingConfig {
        temperature: Some(0.0),
        ..Default::default()
    };
    let h_short_last = h_short.slice_axis(0, 9, 10).unwrap();
    let mut rng_bf0 = rand::rngs::StdRng::seed_from_u64(101);
    let mut rng_bf1 = rand::rngs::StdRng::seed_from_u64(202);
    let mut bf16_batch_lanes = [
        MtpBatchProposalLane {
            anchor: anchor_tok,
            seed_hidden: &seed_h,
            state: &mtp_bf16_b0,
            max_drafts: 3,
            sampling_config: greedy_cfg,
            rng: &mut rng_bf0,
        },
        MtpBatchProposalLane {
            anchor: shifted_ids[9],
            seed_hidden: &h_short_last,
            state: &mtp_bf16_b1,
            max_drafts: 3,
            sampling_config: greedy_cfg,
            rng: &mut rng_bf1,
        },
    ];
    let bf16_batch_props = propose_mtp_batch_lazy(&weights, &mut bf16_batch_lanes).unwrap();

    let mut rng0 = rand::rngs::StdRng::seed_from_u64(101);
    let mut rng1 = rand::rngs::StdRng::seed_from_u64(202);
    let mut batch_lanes = [
        MtpBatchProposalLane {
            anchor: anchor_tok,
            seed_hidden: &seed_h,
            state: &mtp_fp8_b0,
            max_drafts: 3,
            sampling_config: greedy_cfg,
            rng: &mut rng0,
        },
        MtpBatchProposalLane {
            anchor: shifted_ids[9],
            seed_hidden: &h_short_last,
            state: &mtp_fp8_b1,
            max_drafts: 3,
            sampling_config: greedy_cfg,
            rng: &mut rng1,
        },
    ];
    let batch_props = propose_mtp_batch_lazy(&weights, &mut batch_lanes).unwrap();
    for lane in 0..2 {
        let got_ids: Vec<u32> = batch_props[lane]
            .device_draft_ids
            .as_ref()
            .unwrap()
            .to_int32()
            .unwrap()
            .iter()
            .map(|&x| x as u32)
            .collect();
        let ref_ids: Vec<u32> = bf16_batch_props[lane]
            .device_draft_ids
            .as_ref()
            .unwrap()
            .to_int32()
            .unwrap()
            .iter()
            .map(|&x| x as u32)
            .collect();
        assert_eq!(
            got_ids, ref_ids,
            "Batched lazy FP8-index MTP proposal lane {lane} must match BF16 FP8-roundtrip reference"
        );
    }

    // Rollback (truncate) preserves FP8 index mode and exact prefix length.
    mtp_fp8_b0.truncate(12).unwrap();
    assert!(mtp_fp8_b0.dsa_caches[0].uses_fp8_index());
    assert_eq!(mtp_fp8_b0.committed_len(), 12);
    assert_eq!(
        mtp_fp8_b0.dsa_caches[0]
            .active_base_index_scales()
            .unwrap()
            .unwrap()
            .shape_at(0)
            .unwrap(),
        12
    );
}
