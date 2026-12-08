//! Unit & real-checkpoint tests for `hy_v4_flash::dfly2`:
//! 1. Config parsing, target compatibility checks, and invalid-config refusals.
//! 2. Synthetic tiny DFly2-B6 exact mathematical parity vs an independent
//!    step-by-step FP32 reference covering every equation in AngelSpec.
//! 3. Multi-lane batching parity (`N = 1` solo vs `N = 4` batched across
//!    distinct prompt lengths, caps, greedy & seeded stochastic sampling).
//! 4. Real `/Users/brooklyn/models/hy4-flash-dfly2-b6` checkpoint load,
//!    exact resident-byte estimation, `N = 1` vs `N = 4` parity, and
//!    Mixed Quant vs exact BF16 (`mlx_hy4_bf16_routed_decode`) cosine
//!    similarity & top-1 agreement.

use std::path::Path;

use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::exact_f32;
use crate::test_support::{Rng, Temp, error_stats, read_f32, tiny_cfg};
use mlx_core::array::{DType, MxArray};
use mlx_core::cache_limit::coordinator;
use mlx_core::models::hy_v4_flash::config::{Attn, HyV4FlashConfig};
use mlx_core::models::hy_v4_flash::dfly2::config::Dfly2Config;
use mlx_core::models::hy_v4_flash::dfly2::forward::{
    Dfly2DraftModel, Dfly2LaneInput, Dfly2LaneSampling, TargetLayerKv,
};
use mlx_core::models::hy_v4_flash::dfly2::weights::{
    Dfly2AttentiveCorrectionWeights, Dfly2AttnWeights, Dfly2Experts, Dfly2HiddenCorrectionWeights,
    Dfly2LayerWeights, Dfly2MoeWeights, Dfly2MtpFusionWeights, Dfly2Snapshot, Dfly2Weights,
    estimate_resident_bytes,
};
use mlx_core::models::hy_v4_flash::moe::{AffineExperts, AffineProj};
use mlx_core::models::hy_v4_flash::ops::{
    fast_rope_with_pos, rms_norm, rope_inv_freqs, rope_positions_f32,
};
use mlx_core::models::hy_v4_flash::sparse::{
    KeyRows, dfly2_mla_attention_reference, gather_sink_attention_rows,
};
use mlx_core::models::hy_v4_flash::weights::{Dense, quantize_sym_q8_array};
use mlx_core::models::moe_common::{Weight, inv_freqs};
use mlx_core::nn::Activations;
use mlx_core::sampling::SamplingConfig;

const REAL_DFLY2_DIR: &str = "/Users/brooklyn/models/hy4-flash-dfly2-b6";

fn f32_arr(vals: &[f32], shape: &[usize]) -> MxArray {
    let sh: Vec<i64> = shape.iter().map(|&x| x as i64).collect();
    MxArray::from_float32(vals, &sh).unwrap()
}

fn bf16_arr(vals: &[f32], shape: &[usize]) -> MxArray {
    f32_arr(vals, shape).astype(DType::BFloat16).unwrap()
}

fn symq8_or_bf16(rng: &mut Rng, rows: usize, cols: usize, scale: f32, mixed: bool) -> Dense {
    let a = bf16_arr(&rng.vec_f32(rows * cols, scale), &[rows, cols]);
    if mixed && cols.is_multiple_of(32) {
        quantize_sym_q8_array(&a).unwrap()
    } else {
        Dense::Array(a)
    }
}

fn split_kv_planes(keys: &MxArray) -> (MxArray, MxArray) {
    let n = keys.shape_at(0).unwrap();
    let d = keys.shape_at(1).unwrap();
    let half = d / 2;
    let k0 = keys.slice(&[0, 0], &[n, half]).unwrap();
    let k1 = keys.slice(&[0, half], &[n, d]).unwrap();
    (k0, k1)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn synthetic_cfg(
    d: usize,
    h: usize,
    q_lora: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    e: usize,
    ff: usize,
    lat: usize,
    hc_inter: usize,
    n_layers: usize,
    vocab: usize,
    causal_block: bool,
) -> Dfly2Config {
    Dfly2Config {
        block_size: 6,
        mask_token_id: (vocab - 1) as u32,
        vocab_size: vocab,
        hidden_size: d,
        num_hidden_layers: n_layers,
        num_attention_heads: h,
        rms_norm_eps: 1e-5,
        q_lora_rank: q_lora,
        kv_lora_rank: kv_lora,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: qk_rope,
        v_head_dim: v_head,
        rope_theta: 1e7,
        num_experts: e,
        num_experts_per_tok: 3,
        moe_intermediate_size: ff,
        routed_expert_hidden_size: lat,
        num_shared_experts: 1,
        route_norm: true,
        router_scaling_factor: 3.998,
        swiglu_limit: 10.0,
        target_kv_layers: (0..n_layers).collect(),
        target_index_topk: 64,
        hidden_correction_intermediate_size: hc_inter,
        attentive_correction_source_layer: n_layers - 1,
        causal_block,
    }
}

fn synthetic_weights(cfg: &Dfly2Config, seed: u64, mixed: bool, big_moe: bool) -> Dfly2Weights {
    let mut rng = Rng::new(seed);
    let d = cfg.hidden_size;
    let h = cfg.num_attention_heads;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let kv_row = cfg.kv_row();
    let head_qk = cfg.head_dim_qk();
    let hv = h * cfg.v_head_dim;
    let e = cfg.num_experts;
    let ff = cfg.moe_intermediate_size;
    let lat = cfg.routed_expert_hidden_size;
    let hc_inter = cfg.hidden_correction_intermediate_size;
    let s = 0.2f32;
    let moe_scale = if big_moe { 3.5f32 } else { 0.25f32 };

    let ones = |n: usize, r: &mut Rng| -> MxArray {
        let v: Vec<f32> = r.vec_f32(n, 0.25).into_iter().map(|x| 1.0 + x).collect();
        f32_arr(&v, &[n])
    };

    let mtp_fusion = Dfly2MtpFusionWeights {
        enorm: ones(d, &mut rng),
        hnorm: ones(d, &mut rng),
        gate: f32_arr(&rng.vec_f32(d, 0.5), &[d]),
        eh_proj: symq8_or_bf16(&mut rng, d, 2 * d, s, mixed),
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        let k_b = symq8_or_bf16(&mut rng, h * kv_lora, cfg.qk_nope_head_dim, s, mixed);
        let v_b = symq8_or_bf16(&mut rng, h * cfg.v_head_dim, kv_lora, s, mixed);
        let bias_v = rng.vec_f32(e, 0.3);
        let expert_bias = f32_arr(&bias_v, &[e]);

        let gate_up_bf16 = bf16_arr(&rng.vec_f32(e * 2 * ff * lat, moe_scale), &[e, 2 * ff, lat]);
        let down_bf16 = bf16_arr(&rng.vec_f32(e * lat * ff, s), &[e, lat, ff]);
        let experts = if mixed {
            let g_part = gate_up_bf16
                .slice(&[0, 0, 0], &[e as i64, ff as i64, lat as i64])
                .unwrap();
            let u_part = gate_up_bf16
                .slice(&[0, ff as i64, 0], &[e as i64, (2 * ff) as i64, lat as i64])
                .unwrap();
            let pg = AffineProj::quantize(&g_part, 64, 4).unwrap();
            let pu = AffineProj::quantize(&u_part, 64, 4).unwrap();
            let pd = AffineProj::quantize(&down_bf16, 64, 4).unwrap();
            Dfly2Experts::Affine4(AffineExperts::new([pg, pu, pd], 64, 4).unwrap())
        } else {
            Dfly2Experts::Bf16 {
                gate_up: gate_up_bf16,
                down: down_bf16,
            }
        };

        let mut self_attn = Dfly2AttnWeights {
            q_a_proj: symq8_or_bf16(&mut rng, q_lora, d, s, mixed),
            q_a_layernorm: ones(q_lora, &mut rng),
            q_b_proj: symq8_or_bf16(&mut rng, h * head_qk, q_lora, s, mixed),
            kv_a_proj_with_mqa: symq8_or_bf16(&mut rng, kv_row, d, s, mixed),
            kv_a_layernorm: ones(kv_lora, &mut rng),
            k_b,
            v_b,
            linear_gate: symq8_or_bf16(&mut rng, hv, d, s, mixed),
            o_proj: symq8_or_bf16(&mut rng, d, hv, s, mixed),
            post_proj_norm: ones(d, &mut rng),
            learnable_sink_param: f32_arr(&rng.vec_f32(h, 1.0), &[h]),
            q_kv_gate: None,
        };
        let mut mlp = Dfly2MoeWeights {
            gate: Dense::Array(f32_arr(&rng.vec_f32(e * d, 0.4), &[e, d])),
            expert_bias,
            expert_bias_host: bias_v,
            routed_down: symq8_or_bf16(&mut rng, lat, d, moe_scale, mixed),
            routed_up: symq8_or_bf16(&mut rng, d, lat, s, mixed),
            experts,
            shared_gate: symq8_or_bf16(&mut rng, ff, d, moe_scale, mixed),
            shared_up: symq8_or_bf16(&mut rng, ff, d, moe_scale, mixed),
            shared_down: symq8_or_bf16(&mut rng, d, ff, s, mixed),
            combine_output_norm: ones(d, &mut rng),
            down_shared_gu: None,
        };
        self_attn.fuse().unwrap();
        mlp.fuse().unwrap();
        layers.push(Dfly2LayerWeights {
            input_layernorm: ones(d, &mut rng),
            self_attn,
            post_attention_layernorm: ones(d, &mut rng),
            mlp,
        });
    }

    let ac_k_b = symq8_or_bf16(&mut rng, h * kv_lora, cfg.qk_nope_head_dim, s, mixed);
    let ac_v_b = symq8_or_bf16(&mut rng, h * cfg.v_head_dim, kv_lora, s, mixed);
    let mut hidden_correction = Dfly2HiddenCorrectionWeights {
        hidden_norm: ones(d, &mut rng),
        embed_norm: ones(d, &mut rng),
        gate_proj: symq8_or_bf16(&mut rng, hc_inter, 2 * d, moe_scale, mixed),
        up_proj: symq8_or_bf16(&mut rng, hc_inter, 2 * d, moe_scale, mixed),
        down_proj: symq8_or_bf16(&mut rng, d, hc_inter, s, mixed),
        attention: Dfly2AttentiveCorrectionWeights {
            q_in: symq8_or_bf16(&mut rng, q_lora, 2 * d, s, mixed),
            q_a_layernorm: ones(q_lora, &mut rng),
            q_b_proj: symq8_or_bf16(&mut rng, h * head_qk, q_lora, s, mixed),
            kv_in: symq8_or_bf16(&mut rng, kv_row, 2 * d, s, mixed),
            kv_a_layernorm: ones(kv_lora, &mut rng),
            k_b: ac_k_b,
            v_b: ac_v_b,
            o_proj: symq8_or_bf16(&mut rng, d, hv, s, mixed),
            learnable_sink_param: f32_arr(&rng.vec_f32(h, 1.0), &[h]),
            block_gate: symq8_or_bf16(&mut rng, h, 2 * d, s, mixed),
            block_gate_bias: f32_arr(&rng.vec_f32(h * 16, 0.7), &[h, 16]),
            block_rel_bias: f32_arr(&rng.vec_f32(h * 16, 0.7), &[h, 16]),
            block_sink: f32_arr(&rng.vec_f32(h, 1.0), &[h]),
        },
        z_proj: None,
    };
    hidden_correction.fuse().unwrap();

    Dfly2Weights {
        cfg: cfg.clone(),
        mtp_fusion,
        layers,
        model_norm: ones(d, &mut rng),
        hidden_correction,
        read_bytes: 0,
        bytes: 0,
        guard: coordinator().register(0),
    }
}

/// Independent, textbook FP32 reference implementation of DFly2-B6 for a single
/// lane (verifies EVERY formula directly from AngelSpec equations without
/// reusing any DFly2 production forward helpers).
fn reference_dfly2_single_lane(
    w: &Dfly2Weights,
    token_embd: &Dense,
    lm_head: &Dense,
    anchor: u32,
    position: usize,
    h_prev: Option<&MxArray>,
    target_kv: &[Option<(KeyRows<'_>, &MxArray)>],
) -> (MxArray, Vec<MxArray>, Vec<MxArray>, Vec<i32>) {
    let cfg = &w.cfg;
    let b = cfg.block_size;
    let d = cfg.hidden_size as i64;
    let h = cfg.num_attention_heads as i64;
    let kv_lora = cfg.kv_lora_rank as i64;
    let rope = cfg.qk_rope_head_dim as i64;
    let kv_row = kv_lora + rope;
    let qk_nope = cfg.qk_nope_head_dim as i64;
    let qk = qk_nope + rope;
    let v_head = cfg.v_head_dim as i64;
    let eps = cfg.rms_norm_eps;
    let scale = cfg.attn_scale();
    let inv = rope_inv_freqs(&inv_freqs(cfg.qk_rope_head_dim, cfg.rope_theta, None)).unwrap();

    let lin_f32 = |x: &MxArray, mat: &Dense| -> MxArray {
        let wf = mat.f32().unwrap();
        x.astype(DType::Float32)
            .unwrap()
            .matmul(&wf.transpose(Some(&[1, 0])).unwrap())
            .unwrap()
    };

    let mut ids = vec![cfg.mask_token_id; b];
    ids[0] = anchor;
    let pos: Vec<u64> = (0..b).map(|off| (position + off) as u64).collect();
    let pos_arr = rope_positions_f32(&pos).unwrap();
    let ids_arr = MxArray::from_uint32(&ids, &[b as i64]).unwrap();
    let emb = token_embd
        .rows(&ids_arr)
        .unwrap()
        .astype(DType::Float32)
        .unwrap();
    let e_anchor = emb.slice(&[0, 0], &[1, d]).unwrap();

    // 1. slot0 mtp_fusion (p >= 1 -> EMBED FIRST, HIDDEN SECOND; raw gate * eh_proj).
    let mut hidden = if position >= 1 {
        let hp = h_prev
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[1, d])
            .unwrap();
        let en = rms_norm(&e_anchor, &w.mtp_fusion.enorm, eps).unwrap();
        let hn = rms_norm(&hp, &w.mtp_fusion.hnorm, eps).unwrap();
        let cat = MxArray::concatenate(&en, &hn, -1).unwrap();
        let f = lin_f32(&cat, &w.mtp_fusion.eh_proj);
        let delta = f.mul(&w.mtp_fusion.gate.reshape(&[1, d]).unwrap()).unwrap();
        let s0 = e_anchor.add(&delta).unwrap();
        let rest = emb.slice(&[1, 0], &[b as i64, d]).unwrap();
        MxArray::concatenate(&s0, &rest, 0).unwrap()
    } else {
        emb.clone()
    };

    // 2. Layers
    for (li, layer) in w.layers.iter().enumerate() {
        // Gated MLA
        let r = hidden.clone();
        let x = rms_norm(&hidden, &layer.input_layernorm, eps).unwrap();
        let a = &layer.self_attn;
        let qr = rms_norm(&lin_f32(&x, &a.q_a_proj), &a.q_a_layernorm, eps).unwrap();
        let q_raw = lin_f32(&qr, &a.q_b_proj)
            .reshape(&[b as i64, h, qk])
            .unwrap();
        let q_nope = q_raw.slice(&[0, 0, 0], &[b as i64, h, qk_nope]).unwrap();
        let q_pe = fast_rope_with_pos(
            &q_raw.slice(&[0, 0, qk_nope], &[b as i64, h, qk]).unwrap(),
            &inv,
            &pos_arr,
        )
        .unwrap();
        let a_w_kc = a
            .k_b
            .f32()
            .unwrap()
            .reshape(&[h, kv_lora, qk_nope])
            .unwrap()
            .transpose(Some(&[0, 2, 1]))
            .unwrap();
        let q_abs = q_nope
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .matmul(&a_w_kc)
            .unwrap()
            .transpose(Some(&[1, 0, 2]))
            .unwrap();
        let q_full = MxArray::concatenate(&q_abs, &q_pe, -1).unwrap();

        let kv_raw = lin_f32(&x, &a.kv_a_proj_with_mqa);
        let c_d = rms_norm(
            &kv_raw.slice(&[0, 0], &[b as i64, kv_lora]).unwrap(),
            &a.kv_a_layernorm,
            eps,
        )
        .unwrap();
        let k_pe_d = fast_rope_with_pos(
            &kv_raw.slice(&[0, kv_lora], &[b as i64, kv_row]).unwrap(),
            &inv,
            &pos_arr,
        )
        .unwrap();
        let blk_kv = MxArray::concatenate(&c_d, &k_pe_d, -1)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        let o_lat = dfly2_mla_attention_reference(
            &q_full,
            target_kv[li],
            &blk_kv,
            kv_lora,
            &a.learnable_sink_param,
            scale,
            cfg.causal_block,
        )
        .unwrap();
        let a_w_vc_t = a
            .v_b
            .f32()
            .unwrap()
            .reshape(&[h, v_head, kv_lora])
            .unwrap()
            .transpose(Some(&[0, 2, 1]))
            .unwrap();
        let attn_v = o_lat
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .matmul(&a_w_vc_t)
            .unwrap()
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .reshape(&[b as i64, h * v_head])
            .unwrap();
        let gate_s = Activations::sigmoid(&lin_f32(&x, &a.linear_gate)).unwrap();
        let gated = attn_v.mul(&gate_s).unwrap();
        let attn_out = rms_norm(&lin_f32(&gated, &a.o_proj), &a.post_proj_norm, eps).unwrap();
        hidden = r.add(&attn_out).unwrap();

        // LatentMoE
        let r = hidden.clone();
        let x = rms_norm(&hidden, &layer.post_attention_layernorm, eps).unwrap();
        let m = &layer.mlp;
        let logits_v = read_f32(&lin_f32(&x, &m.gate));
        let bias_v = &m.expert_bias_host;
        let ne = cfg.num_experts;
        let k_top = cfg.num_experts_per_tok;
        let z_v = read_f32(&lin_f32(&x, &m.routed_down));
        let lat = cfg.routed_expert_hidden_size;
        let ff = cfg.moe_intermediate_size;

        let Dfly2Experts::Bf16 { gate_up, down } = &m.experts else {
            panic!("reference requires BF16 experts");
        };
        let gu_v = read_f32(gate_up);
        let dn_v = read_f32(down);

        let mut routed_lat_v = vec![0.0f32; b * lat];
        for row in 0..b {
            let mut scored: Vec<(usize, f32, f32)> = (0..ne)
                .map(|ei| {
                    let sc = 1.0 / (1.0 + (-logits_v[row * ne + ei]).exp());
                    (ei, sc, sc + bias_v[ei])
                })
                .collect();
            scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            let picked = &scored[..k_top];
            let sum_unbiased: f32 = picked.iter().map(|t| t.1).sum();
            let z_row = &z_v[row * lat..(row + 1) * lat];
            for &(ei, sc, _) in picked {
                let weight = sc / (sum_unbiased + 1e-20) * cfg.router_scaling_factor;
                let mut act = vec![0.0f32; ff];
                let g_base = ei * 2 * ff * lat;
                let u_base = g_base + ff * lat;
                for j in 0..ff {
                    let mut dg = 0.0f32;
                    let mut du = 0.0f32;
                    for c in 0..lat {
                        dg += z_row[c] * gu_v[g_base + j * lat + c];
                        du += z_row[c] * gu_v[u_base + j * lat + c];
                    }
                    // Asymmetric SwiGLU clamp: min(g, limit) and clamp(u, -limit, +limit)
                    let gc = dg.min(cfg.swiglu_limit);
                    let uc = du.clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
                    let silu_g = gc / (1.0 + (-gc).exp());
                    act[j] = silu_g * uc;
                }
                let d_base = ei * lat * ff;
                for c in 0..lat {
                    let mut acc = 0.0f32;
                    for j in 0..ff {
                        acc += act[j] * dn_v[d_base + c * ff + j];
                    }
                    routed_lat_v[row * lat + c] += weight * acc;
                }
            }
        }
        let routed_lat = f32_arr(&routed_lat_v, &[b, lat]);
        let routed_out = lin_f32(&routed_lat, &m.routed_up);

        // Unclamped shared expert!
        let sh_g = lin_f32(&x, &m.shared_gate);
        let sh_u = lin_f32(&x, &m.shared_up);
        let shared_out = lin_f32(
            &Activations::silu(&sh_g).unwrap().mul(&sh_u).unwrap(),
            &m.shared_down,
        );
        let comb = rms_norm(
            &routed_out.add(&shared_out).unwrap(),
            &m.combine_output_norm,
            eps,
        )
        .unwrap();
        hidden = r.add(&comb).unwrap();
    }

    // 3. Final model.norm
    let h_norm = rms_norm(&hidden, &w.model_norm, eps).unwrap();

    // 4. Hidden correction + AttentiveCorrection
    let hc = &w.hidden_correction;
    let ac = &hc.attention;
    let acorr_src = cfg.attentive_correction_source_layer;
    let block_lat = |z: &MxArray, p: u64| -> MxArray {
        let kv_raw = lin_f32(z, &ac.kv_in);
        let cb = rms_norm(
            &kv_raw.slice(&[0, 0], &[1, kv_lora]).unwrap(),
            &ac.kv_a_layernorm,
            eps,
        )
        .unwrap();
        let kp = fast_rope_with_pos(
            &kv_raw.slice(&[0, kv_lora], &[1, kv_row]).unwrap(),
            &inv,
            &rope_positions_f32(&[p]).unwrap(),
        )
        .unwrap();
        MxArray::concatenate(&cb, &kp, -1).unwrap()
    };

    // Slot 0 (HIDDEN FIRST, EMBED SECOND)
    let h0 = h_norm.slice(&[0, 0], &[1, d]).unwrap();
    let z0 = MxArray::concatenate(
        &rms_norm(&h0, &hc.hidden_norm, eps).unwrap(),
        &rms_norm(&e_anchor, &hc.embed_norm, eps).unwrap(),
        -1,
    )
    .unwrap();
    let mut bkv_rows = vec![read_f32(&block_lat(&z0, position as u64))];
    let mut prev_tok = anchor;
    let rel_bias_v = read_f32(&ac.block_rel_bias);
    let gate_bias_v = read_f32(&ac.block_gate_bias);
    let bsink_v = read_f32(&ac.block_sink);
    let rb_cols = ac.block_rel_bias.shape_at(1).unwrap() as usize;
    let gb_cols = ac.block_gate_bias.shape_at(1).unwrap() as usize;

    let mut out_h_corr = Vec::new();
    let mut out_logits = Vec::new();
    let mut out_ids = Vec::new();

    for s in 1..b {
        let hs = h_norm.slice(&[s as i64, 0], &[s as i64 + 1, d]).unwrap();
        let ep = token_embd
            .rows(&MxArray::from_uint32(&[prev_tok], &[1]).unwrap())
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let zs = MxArray::concatenate(
            &rms_norm(&hs, &hc.hidden_norm, eps).unwrap(),
            &rms_norm(&ep, &hc.embed_norm, eps).unwrap(),
            -1,
        )
        .unwrap();
        let pos_s = (position + s) as u64;
        bkv_rows.push(read_f32(&block_lat(&zs, pos_s)));

        // Unclamped SwiGLU
        let hg = lin_f32(&zs, &hc.gate_proj);
        let hu = lin_f32(&zs, &hc.up_proj);
        let delta_mlp = lin_f32(
            &Activations::silu(&hg).unwrap().mul(&hu).unwrap(),
            &hc.down_proj,
        );

        // Query
        let qr = rms_norm(&lin_f32(&zs, &ac.q_in), &ac.q_a_layernorm, eps).unwrap();
        let qraw = lin_f32(&qr, &ac.q_b_proj).reshape(&[1, h, qk]).unwrap();
        let qn = qraw.slice(&[0, 0, 0], &[1, h, qk_nope]).unwrap();
        let qp = fast_rope_with_pos(
            &qraw.slice(&[0, 0, qk_nope], &[1, h, qk]).unwrap(),
            &inv,
            &rope_positions_f32(&[pos_s]).unwrap(),
        )
        .unwrap();
        let ac_w_kc = ac
            .k_b
            .f32()
            .unwrap()
            .reshape(&[h, kv_lora, qk_nope])
            .unwrap()
            .transpose(Some(&[0, 2, 1]))
            .unwrap();
        let qa = qn
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .matmul(&ac_w_kc)
            .unwrap()
            .transpose(Some(&[1, 0, 2]))
            .unwrap();
        let query = MxArray::concatenate(&qa, &qp, -1).unwrap();

        // Context read (target L41, zero if position == 0)
        let read_ctx = match target_kv[acorr_src] {
            Some((keys, idx)) if position > 0 => gather_sink_attention_rows(
                &query,
                keys,
                idx,
                kv_lora,
                &ac.learnable_sink_param,
                scale,
            )
            .unwrap(),
            _ => MxArray::zeros(&[1, h, kv_lora], Some(DType::Float32)).unwrap(),
        };

        // Gated causal block read directly in scalar FP32
        let q_v = read_f32(&query);
        let gate_lin_v = read_f32(&lin_f32(&zs, &ac.block_gate));
        let mut read_blk_v = vec![0.0f32; (h * kv_lora) as usize];
        for hi in 0..h as usize {
            let mut lgt = vec![0.0f32; s + 1];
            let mut mx = bsink_v[hi];
            for k in 0..=s {
                let mut dot = 0.0f32;
                for c in 0..kv_row as usize {
                    dot += q_v[hi * kv_row as usize + c] * bkv_rows[k][c];
                }
                let val = dot * scale + rel_bias_v[hi * rb_cols + (s - k)];
                lgt[k] = val;
                if val > mx {
                    mx = val;
                }
            }
            let mut den = (bsink_v[hi] - mx).exp();
            let mut exps = vec![0.0f32; s + 1];
            for k in 0..=s {
                exps[k] = (lgt[k] - mx).exp();
                den += exps[k];
            }
            let gate = (gate_lin_v[hi] + gate_bias_v[hi * gb_cols + s]).tanh();
            for c in 0..kv_lora as usize {
                let mut acc = 0.0f32;
                for k in 0..=s {
                    acc += (exps[k] / den) * bkv_rows[k][c];
                }
                read_blk_v[hi * kv_lora as usize + c] = gate * acc;
            }
        }
        let read_blk = f32_arr(&read_blk_v, &[1, h as usize, kv_lora as usize]);
        let read = read_ctx.add(&read_blk).unwrap();
        let ac_w_vc_t = ac
            .v_b
            .f32()
            .unwrap()
            .reshape(&[h, v_head, kv_lora])
            .unwrap()
            .transpose(Some(&[0, 2, 1]))
            .unwrap();
        let out_v = read
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .matmul(&ac_w_vc_t)
            .unwrap()
            .transpose(Some(&[1, 0, 2]))
            .unwrap()
            .reshape(&[1, h * v_head])
            .unwrap();
        let delta_attn = lin_f32(&out_v, &ac.o_proj); // NO linear_gate, NO post_proj_norm!

        let h_corr = hs.add(&delta_mlp).unwrap().add(&delta_attn).unwrap();
        let logits = lin_f32(&h_corr, lm_head);
        let lv = read_f32(&logits);
        let best = lv
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap()
            .0 as i32;
        prev_tok = best as u32;
        out_h_corr.push(h_corr);
        out_logits.push(logits);
        out_ids.push(best);
    }

    (
        h_norm.reshape(&[1, b as i64, d]).unwrap(),
        out_h_corr,
        out_logits,
        out_ids,
    )
}

#[test]
fn config_parses_real_schema_and_rejects_invalid() {
    let valid_json = r#"{
        "architectures": ["HY4DFlyDraftModel"],
        "model_type": "hy4_angelspec_draft",
        "block_size": 6,
        "sample_from_anchor": false,
        "vocab_size": 120832,
        "hidden_size": 3072,
        "num_hidden_layers": 3,
        "num_attention_heads": 32,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "gated_mla": true,
        "gating_type": "elementwise",
        "learnable_sink": true,
        "attn_post_proj_norm": true,
        "draft_mlp_type": "moe",
        "num_experts": 128,
        "num_experts_per_tok": 3,
        "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536,
        "num_shared_experts": 1,
        "route_norm": true,
        "router_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "sandwich_norm": true,
        "target_layer_ids": [32, 36, 40],
        "mask_token_id": 120009,
        "rope_parameters": { "rope_theta": 10000000.0 },
        "mtp_fusion": "slot0",
        "enable_hidden_correction": true,
        "hidden_correction_intermediate_size": 3072,
        "target_kv_layers": [33, 37, 41],
        "target_index_layer": [33, 37, 41],
        "target_index_topk": 2048,
        "attentive_correction": true,
        "attentive_correction_source_layer": -1,
        "attentive_correction_block_keys": true,
        "attentive_correction_block_mode": "gated",
        "attentive_correction_block_kv_in": "hidden_embed"
    }"#;
    let cfg = Dfly2Config::from_json_str(valid_json).unwrap();
    assert_eq!(cfg.block_size, 6);
    assert_eq!(cfg.num_drafts(), 5);
    assert_eq!(cfg.mask_token_id, 120009);
    assert_eq!(cfg.attentive_correction_source_layer, 2);
    assert_eq!(cfg.acorr_target_kv_layer(), 41);
    assert!(
        !cfg.causal_block,
        "bidirectional intra-block must be default"
    );
    assert!((cfg.attn_scale() - 0.0625).abs() < 1e-7);

    // Invalid configs must fail cleanly.
    assert!(
        Dfly2Config::from_json_str(&valid_json.replace(
            "\"sample_from_anchor\": false",
            "\"sample_from_anchor\": true"
        ))
        .is_err()
    );
    assert!(
        Dfly2Config::from_json_str(&valid_json.replace(
            "\"target_index_layer\": [33, 37, 41]",
            "\"target_index_layer\": [32, 36, 40]"
        ))
        .is_err()
    );
    assert!(
        Dfly2Config::from_json_str(
            &valid_json.replace("\"mtp_fusion\": \"slot0\"", "\"mtp_fusion\": \"all\"")
        )
        .is_err()
    );

    // Target compatibility validation catches sliding layers & dim mismatch.
    let target = tiny_cfg();
    let indexed_layer = target
        .trunk()
        .iter()
        .position(|l| l.attn == Attn::Indexed)
        .unwrap();
    let sliding_layer = target
        .trunk()
        .iter()
        .position(|l| l.attn == Attn::Sliding)
        .unwrap();
    let mut compat = synthetic_cfg(
        target.dim,
        2,
        8,
        target.mla.kv_lora_rank,
        8,
        target.mla.rope_dim,
        8,
        4,
        16,
        16,
        16,
        1,
        target.vocab_size,
        false,
    );
    compat.target_kv_layers = vec![indexed_layer];
    assert!(compat.validate_against_target(&target).is_ok());

    compat.target_kv_layers = vec![sliding_layer];
    assert!(compat.validate_against_target(&target).is_err());

    compat.target_kv_layers = vec![indexed_layer];
    compat.hidden_size += 1;
    assert!(compat.validate_against_target(&target).is_err());
}

#[test]
fn synthetic_tiny_dfly2_matches_step_by_step_fp32_reference() {
    exact_f32();
    let vocab = 64usize;
    let d = 64usize;
    let kv_lora = 32usize;
    let qk_rope = 8usize;
    let kv_row = kv_lora + qk_rope;

    for causal_block in [false, true] {
        let cfg = synthetic_cfg(
            d,
            4,
            32,
            kv_lora,
            16,
            qk_rope,
            16,
            4,
            64,
            64,
            64,
            2,
            vocab,
            causal_block,
        );
        // big_moe = true drives routed/shared pre-activations well past ±10 so
        // asymmetric routed SwiGLU clamp vs unclamped shared & hidden_correction is exercised!
        let weights = synthetic_weights(&cfg, 0xDF12_1001 + u64::from(causal_block), false, true);
        let mut rng = Rng::new(0xDF12_2002);
        let token_embd = Dense::Array(bf16_arr(&rng.vec_f32(vocab * d, 0.8), &[vocab, d]));
        let lm_head = Dense::Array(bf16_arr(&rng.vec_f32(vocab * d, 0.4), &[vocab, d]));
        let model = Dfly2DraftModel::new(weights, None).unwrap();

        // Target KV (split paged planes for layer 0 & 1, plus whole test).
        let n_ctx = 20usize;
        let k0_full = f32_arr(&rng.vec_f32(n_ctx * kv_row, 0.6), &[n_ctx, kv_row])
            .astype(DType::Float16)
            .unwrap();
        let k1_full = f32_arr(&rng.vec_f32(n_ctx * kv_row, 0.6), &[n_ctx, kv_row])
            .astype(DType::Float16)
            .unwrap();
        let (k0_a, k0_b) = split_kv_planes(&k0_full);
        let (k1_a, k1_b) = split_kv_planes(&k1_full);
        let topk_0 = MxArray::from_int32(&[0, 3, -1, 7, 11, 15, 18, -1], &[1, 8]).unwrap();
        let topk_1 = MxArray::from_int32(&[1, 4, 6, -1, 10, 14, 19, 2], &[1, 8]).unwrap();
        let h_prev = f32_arr(&rng.vec_f32(d, 0.8), &[1, d]);

        // Test both position == 0 (no mtp_fusion, no context read) and position == 19 (full path).
        for &(pos, use_ctx) in &[(0usize, false), (19usize, true)] {
            let anchor = if use_ctx { 13u32 } else { 5u32 };
            let ref_kv = if use_ctx {
                vec![
                    Some((KeyRows::Split(&k0_a, &k0_b), &topk_0)),
                    Some((KeyRows::Split(&k1_a, &k1_b), &topk_1)),
                ]
            } else {
                vec![None, None]
            };
            let (ref_bb, ref_hc, ref_lgt, ref_ids) = reference_dfly2_single_lane(
                model.weights(),
                &token_embd,
                &lm_head,
                anchor,
                pos,
                use_ctx.then_some(&h_prev),
                &ref_kv,
            );

            let target_kv = if use_ctx {
                vec![
                    TargetLayerKv::Present {
                        keys: KeyRows::Split(&k0_a, &k0_b),
                        topk: &topk_0,
                    },
                    TargetLayerKv::Present {
                        keys: KeyRows::Split(&k1_a, &k1_b),
                        topk: &topk_1,
                    },
                ]
            } else {
                vec![TargetLayerKv::Empty, TargetLayerKv::Empty]
            };
            let mut lane = Dfly2LaneInput {
                anchor,
                cache_len: pos,
                rope_pos: pos as u64,
                h_prev: use_ctx.then_some(&h_prev),
                target_kv: &target_kv,
                max_drafts: 5,
                sampling: Dfly2LaneSampling::Greedy,
            };
            let (props, trace) = model
                .propose_batch_traced(&token_embd, &lm_head, std::slice::from_mut(&mut lane))
                .unwrap();
            let tr = trace.unwrap();

            let tag = format!("causal={causal_block} pos={pos}");
            let (bb_mabs, bb_rel) = error_stats(&read_f32(&tr.backbone_hidden), &read_f32(&ref_bb));
            assert!(
                bb_mabs < 2e-3 || bb_rel < 5e-4,
                "{tag} backbone_hidden: max_abs={bb_mabs:e} rel={bb_rel:e}"
            );
            for s in 0..5 {
                let (hc_mabs, hc_rel) =
                    error_stats(&read_f32(&tr.corrected_hidden[s]), &read_f32(&ref_hc[s]));
                assert!(
                    hc_mabs < 2e-3 || hc_rel < 5e-4,
                    "{tag} slot {} h_corr: max_abs={hc_mabs:e} rel={hc_rel:e}",
                    s + 1
                );
                let (lg_mabs, lg_rel) =
                    error_stats(&read_f32(&tr.slot_logits[s]), &read_f32(&ref_lgt[s]));
                assert!(
                    lg_mabs < 2e-3 || lg_rel < 5e-4,
                    "{tag} slot {} logits: max_abs={lg_mabs:e} rel={lg_rel:e}",
                    s + 1
                );
            }
            assert_eq!(props[0].draft_ids, ref_ids, "{tag} draft_ids");

            // Sub-cap (max_drafts = 3 and 0) must return exact prefix of max_drafts = 5.
            let mut lane_cap3 = Dfly2LaneInput {
                anchor,
                cache_len: pos,
                rope_pos: pos as u64,
                h_prev: use_ctx.then_some(&h_prev),
                target_kv: &target_kv,
                max_drafts: 3,
                sampling: Dfly2LaneSampling::Greedy,
            };
            let prop3 = model
                .propose_one(&token_embd, &lm_head, &mut lane_cap3)
                .unwrap();
            assert_eq!(prop3.draft_ids, &ref_ids[..3], "{tag} cap=3 prefix");

            let mut lane_cap0 = Dfly2LaneInput {
                anchor,
                cache_len: pos,
                rope_pos: pos as u64,
                h_prev: use_ctx.then_some(&h_prev),
                target_kv: &target_kv,
                max_drafts: 0,
                sampling: Dfly2LaneSampling::Greedy,
            };
            let prop0 = model
                .propose_one(&token_embd, &lm_head, &mut lane_cap0)
                .unwrap();
            assert!(prop0.draft_ids.is_empty() && prop0.draft_dists.is_empty());
        }
    }
}

#[test]
fn multi_lane_batching_n1_vs_n4_is_identical() {
    exact_f32();
    // Use real Metal kernel dimensions for MLA (kv_lora=512, qk_nope=192, qk_rope=64)
    // and mixed-quant Affine4 g64 + SymQ8 g32 + BF16!
    let vocab = 128usize;
    let d = 128usize;
    let kv_lora = 512usize;
    let qk_nope = 192usize;
    let qk_rope = 64usize;
    let kv_row = kv_lora + qk_rope;
    let cfg = synthetic_cfg(
        d, 8, 64, kv_lora, qk_nope, qk_rope, 64, 8, 64, 64, 128, 2, vocab, false,
    );
    let weights = synthetic_weights(&cfg, 0xDF12_3003, true, false);
    let mut rng = Rng::new(0xDF12_4004);
    let token_embd = Dense::Array(bf16_arr(&rng.vec_f32(vocab * d, 0.7), &[vocab, d]));
    let lm_head = Dense::Array(bf16_arr(&rng.vec_f32(vocab * d, 0.5), &[vocab, d]));
    let model = Dfly2DraftModel::new(weights, Some(&lm_head)).unwrap();

    // 4 lanes with distinct prompt lengths & positions (including p=0) and distinct caps.
    let positions = [0usize, 17, 65, 130];
    let anchors = [3u32, 19, 42, 99];
    let caps = [5usize, 3, 5, 4];

    let n_keys = 160usize;
    let kv_l0 = f32_arr(&rng.vec_f32(n_keys * kv_row, 0.5), &[n_keys, kv_row])
        .astype(DType::Float16)
        .unwrap();
    let kv_l1 = f32_arr(&rng.vec_f32(n_keys * kv_row, 0.5), &[n_keys, kv_row])
        .astype(DType::Float16)
        .unwrap();
    let (l0_k0, l0_k1) = split_kv_planes(&kv_l0);
    let (l1_k0, l1_k1) = split_kv_planes(&kv_l1);

    let h_prevs: Vec<MxArray> = (0..4)
        .map(|_| f32_arr(&rng.vec_f32(d, 0.7), &[1, d]))
        .collect();
    let topks: Vec<[MxArray; 2]> = positions
        .iter()
        .enumerate()
        .map(|(lane_i, &p)| {
            let make = |salt: usize| {
                let kmax = 32usize;
                let v: Vec<i32> = (0..kmax)
                    .map(|j| {
                        if p == 0 || j % 7 == 0 {
                            -1
                        } else {
                            ((lane_i * 11 + j * 5 + salt) % p) as i32
                        }
                    })
                    .collect();
                MxArray::from_int32(&v, &[1, kmax as i64]).unwrap()
            };
            [make(0), make(3)]
        })
        .collect();
    let lane_kvs: Vec<[TargetLayerKv<'_>; 2]> = (0..4)
        .map(|i| {
            if positions[i] == 0 {
                [TargetLayerKv::Empty, TargetLayerKv::Empty]
            } else {
                [
                    TargetLayerKv::Present {
                        keys: KeyRows::Split(&l0_k0, &l0_k1),
                        topk: &topks[i][0],
                    },
                    TargetLayerKv::Present {
                        keys: KeyRows::Split(&l1_k0, &l1_k1),
                        topk: &topks[i][1],
                    },
                ]
            }
        })
        .collect();

    // 1. Greedy N=1 solo vs N=4 batched.
    let mut solo_greedy = Vec::with_capacity(4);
    for i in 0..4 {
        let mut lane = Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: (positions[i] >= 1).then_some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: caps[i],
            sampling: Dfly2LaneSampling::Greedy,
        };
        solo_greedy.push(model.propose_one(&token_embd, &lm_head, &mut lane).unwrap());
    }
    let mut batch_greedy: Vec<Dfly2LaneInput<'_>> = (0..4)
        .map(|i| Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: (positions[i] >= 1).then_some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: caps[i],
            sampling: Dfly2LaneSampling::Greedy,
        })
        .collect();
    let got_greedy = model
        .propose_batch(&token_embd, &lm_head, &mut batch_greedy)
        .unwrap();
    for i in 0..4 {
        assert_eq!(got_greedy[i].draft_ids.len(), caps[i]);
        assert_eq!(
            got_greedy[i].draft_ids, solo_greedy[i].draft_ids,
            "greedy lane {i} (pos={}, cap={}) N=4 vs N=1 mismatch",
            positions[i], caps[i]
        );
    }

    // 2. Mixed greedy + seeded stochastic N=1 solo vs N=4 batched.
    let stoch_cfg = SamplingConfig {
        temperature: Some(0.9),
        top_k: Some(16),
        top_p: Some(0.95),
        min_p: Some(0.0),
    };
    let mut solo_rngs: Vec<StdRng> = (0..4)
        .map(|i| StdRng::seed_from_u64(900 + i as u64))
        .collect();
    let mut batch_rngs: Vec<StdRng> = (0..4)
        .map(|i| StdRng::seed_from_u64(900 + i as u64))
        .collect();

    let mut solo_mixed = Vec::with_capacity(4);
    for (i, rng_i) in solo_rngs.iter_mut().enumerate() {
        let mut lane = Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: (positions[i] >= 1).then_some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: caps[i],
            sampling: if i % 2 == 0 {
                Dfly2LaneSampling::Stochastic {
                    config: stoch_cfg,
                    rng: rng_i,
                    sparse_top_k: None,
                }
            } else {
                Dfly2LaneSampling::Greedy
            },
        };
        solo_mixed.push(model.propose_one(&token_embd, &lm_head, &mut lane).unwrap());
    }
    let mut batch_mixed: Vec<Dfly2LaneInput<'_>> = batch_rngs
        .iter_mut()
        .enumerate()
        .map(|(i, rng_i)| Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: (positions[i] >= 1).then_some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: caps[i],
            sampling: if i % 2 == 0 {
                Dfly2LaneSampling::Stochastic {
                    config: stoch_cfg,
                    rng: rng_i,
                    sparse_top_k: None,
                }
            } else {
                Dfly2LaneSampling::Greedy
            },
        })
        .collect();
    let got_mixed = model
        .propose_batch(&token_embd, &lm_head, &mut batch_mixed)
        .unwrap();
    for i in 0..4 {
        assert_eq!(
            got_mixed[i].draft_ids, solo_mixed[i].draft_ids,
            "mixed stochastic lane {i} N=4 vs N=1 mismatch"
        );
        let want_dists = if i % 2 == 0 { caps[i] } else { 0 };
        assert_eq!(got_mixed[i].draft_dists.len(), want_dists);
    }
}

#[test]
fn real_checkpoint_load_and_mixed_vs_bf16_parity() {
    let dir = Path::new(REAL_DFLY2_DIR);
    if !dir.join("model.safetensors").exists() {
        eprintln!("skipping real DFly2 checkpoint test ({REAL_DFLY2_DIR} not present)");
        return;
    }
    exact_f32();

    // 1. Config & header-only resident byte estimate.
    let cfg = Dfly2Config::load(dir).unwrap();
    assert_eq!(cfg.block_size, 6);
    assert_eq!(cfg.num_hidden_layers, 3);
    assert_eq!(cfg.target_kv_layers, vec![33, 37, 41]);
    assert_eq!(cfg.acorr_target_kv_layer(), 41);
    assert!(!cfg.causal_block);

    let est_bytes = estimate_resident_bytes(dir).unwrap();
    assert!(
        (1_600_000_000..=2_100_000_000).contains(&est_bytes),
        "unexpected resident bytes estimate: {est_bytes}"
    );

    // 2. Load real Mixed-Quant weights and verify exact byte accounting.
    let target_cfg = target_cfg_for_dfly2(&cfg);
    let t0 = std::time::Instant::now();
    let mixed_w = Dfly2Weights::load(dir, &target_cfg).unwrap();
    let load_secs = t0.elapsed().as_secs_f64();
    assert_eq!(
        mixed_w.bytes, est_bytes,
        "estimate_resident_bytes ({est_bytes}) must equal loaded resident bytes ({})",
        mixed_w.bytes
    );
    eprintln!(
        "DFly2-B6 real mixed-quant load: {:.2} s, resident = {:.3} GiB ({} B), read = {:.3} GiB",
        load_secs,
        mixed_w.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        mixed_w.bytes,
        mixed_w.read_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // 3. Synthetic target embedding & small synthetic LM head for fast smoke + parity.
    //    Use full 120832 vocab for token_embd indexing (sparse small table via a 256-row
    //    head for logits? Wait: anchors & mask_token_id=120009 require rows >= 120010,
    //    or we can use a compact 4096-vocab head for parity & a full-vocab embedding row
    //    lookup backed by a 120832-row table!).
    //    Better: construct synthetic token_embd [120832, 3072] as SymQ8? No, even faster:
    //    a 120832 x 3072 BF16 array is 742 MB, totally fine on Mac unified memory, or
    //    even better: 4096-vocab head for logits AND test mask_token_id with full embd!
    let mut rng = Rng::new(0xDF12_9009);
    let d = cfg.hidden_size;
    let kv_row = cfg.kv_row();
    // Compact synthetic embeddings: build 256-row base tiled to 120832 rows in BF16 (~742 MB, fast)
    // and use a 4096-row BF16 synthetic LM head (~25 MB) so sampled tokens stay in 0..4096.
    let emb_tile = bf16_arr(&rng.vec_f32(256 * d, 0.35), &[256, d]);
    let tile_idx: Vec<i32> = (0..cfg.vocab_size as i32).map(|i| i % 256).collect();
    let emb_arr = emb_tile
        .take(
            &MxArray::from_int32(&tile_idx, &[cfg.vocab_size as i64]).unwrap(),
            0,
        )
        .unwrap();
    let small_vocab = 4096usize;
    let lm_head_arr = bf16_arr(&rng.vec_f32(small_vocab * d, 0.2), &[small_vocab, d]);
    MxArray::eval_arrays_with_context(&[&emb_arr, &lm_head_arr], "init real dfly2 test embd")
        .unwrap();
    let token_embd = Dense::Array(emb_arr);
    let lm_head = Dense::Array(lm_head_arr);

    // Shared synthetic target KV (split paged planes) for 3 layers [33, 37, 41].
    let n_keys = 128usize;
    let kvs: Vec<(MxArray, MxArray)> = (0..3)
        .map(|_| {
            let full = f32_arr(&rng.vec_f32(n_keys * kv_row, 0.4), &[n_keys, kv_row])
                .astype(DType::Float16)
                .unwrap();
            split_kv_planes(&full)
        })
        .collect();
    let positions = [40usize, 55, 82, 110];
    let anchors = [12u32, 77, 131, 205];
    let h_prevs: Vec<MxArray> = (0..4)
        .map(|_| f32_arr(&rng.vec_f32(d, 0.5), &[1, d]))
        .collect();
    let topks: Vec<[MxArray; 3]> = (0..4)
        .map(|lane| {
            let mk = |li: usize| {
                let v: Vec<i32> = (0..32)
                    .map(|j| ((lane * 7 + li * 5 + j * 3) % positions[lane]) as i32)
                    .collect();
                MxArray::from_int32(&v, &[1, 32]).unwrap()
            };
            [mk(0), mk(1), mk(2)]
        })
        .collect();
    let lane_kvs: Vec<[TargetLayerKv<'_>; 3]> = (0..4)
        .map(|i| {
            [
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&kvs[0].0, &kvs[0].1),
                    topk: &topks[i][0],
                },
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&kvs[1].0, &kvs[1].1),
                    topk: &topks[i][1],
                },
                TargetLayerKv::Present {
                    keys: KeyRows::Split(&kvs[2].0, &kvs[2].1),
                    topk: &topks[i][2],
                },
            ]
        })
        .collect();

    let mixed_model = Dfly2DraftModel::new(mixed_w, None).unwrap();

    // Verify N=1 solo vs N=4 batched on REAL mixed-quant weights.
    let mut solo_lane = Dfly2LaneInput {
        anchor: anchors[0],
        cache_len: positions[0],
        rope_pos: positions[0] as u64,
        h_prev: Some(&h_prevs[0]),
        target_kv: &lane_kvs[0],
        max_drafts: 5,
        sampling: Dfly2LaneSampling::Greedy,
    };
    let solo_prop = mixed_model
        .propose_one(&token_embd, &lm_head, &mut solo_lane)
        .unwrap();
    let mut mixed_lanes: Vec<Dfly2LaneInput<'_>> = (0..4)
        .map(|i| Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: Some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: 5,
            sampling: Dfly2LaneSampling::Greedy,
        })
        .collect();
    let (mixed_props, mixed_trace) = mixed_model
        .propose_batch_traced(&token_embd, &lm_head, &mut mixed_lanes)
        .unwrap();
    let mixed_tr = mixed_trace.unwrap();
    assert_eq!(
        mixed_props[0].draft_ids, solo_prop.draft_ids,
        "real DFly2-B6 lane 0 N=4 vs N=1 draft_ids mismatch"
    );
    let mixed_bb = read_f32(&mixed_tr.backbone_hidden);
    assert!(
        mixed_bb.iter().all(|v| v.is_finite()),
        "real DFly2-B6 mixed backbone produced non-finite values"
    );
    let mixed_hc: Vec<Vec<f32>> = mixed_tr.corrected_hidden.iter().map(read_f32).collect();
    let mixed_lgt: Vec<Vec<f32>> = mixed_tr.slot_logits.iter().map(read_f32).collect();
    for (s, (hc, lg)) in mixed_hc.iter().zip(&mixed_lgt).enumerate() {
        assert!(
            hc.iter().all(|v| v.is_finite()),
            "mixed h_corr slot {s} non-finite"
        );
        assert!(
            lg.iter().all(|v| v.is_finite()),
            "mixed logits slot {s} non-finite"
        );
    }
    // Drop mixed model before loading 6.24 GB BF16 model to keep peak RAM low!
    drop(mixed_tr);
    drop(mixed_model);
    mlx_core::array::clear_cache();

    // 4. Load exact BF16 weights and compare Mixed Quant vs exact BF16.
    let bf16_w = Dfly2Weights::load_bf16_for_test(dir).unwrap();
    let bf16_model = Dfly2DraftModel::new(bf16_w, None).unwrap();
    let mut bf16_lanes: Vec<Dfly2LaneInput<'_>> = (0..4)
        .map(|i| Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: Some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: 5,
            sampling: Dfly2LaneSampling::Greedy,
        })
        .collect();
    let (bf16_props, bf16_trace) = bf16_model
        .propose_batch_traced(&token_embd, &lm_head, &mut bf16_lanes)
        .unwrap();
    let bf16_tr = bf16_trace.unwrap();
    let bf16_bb = read_f32(&bf16_tr.backbone_hidden);
    let bb_cos = cosine_sim(&mixed_bb, &bf16_bb);

    let mut slot1_hc_cos = 0.0f64;
    let mut slot1_lg_cos = 0.0f64;
    let mut slot1_matches = 0usize;
    let mut min_hc_cos = 1.0f64;
    let mut min_lg_cos = 1.0f64;
    for s in 0..5 {
        let hc_cos = cosine_sim(&mixed_hc[s], &read_f32(&bf16_tr.corrected_hidden[s]));
        let lg_cos = cosine_sim(&mixed_lgt[s], &read_f32(&bf16_tr.slot_logits[s]));
        let mut s_match = 0usize;
        for i in 0..4 {
            if mixed_props[i].draft_ids[s] == bf16_props[i].draft_ids[s] {
                s_match += 1;
            }
        }
        if s == 0 {
            slot1_hc_cos = hc_cos;
            slot1_lg_cos = lg_cos;
            slot1_matches = s_match;
        }
        eprintln!(
            "  slot {}: hcorr_cos={hc_cos:.6}, logits_cos={lg_cos:.6}, top1={s_match}/4",
            s + 1
        );
        min_hc_cos = min_hc_cos.min(hc_cos);
        min_lg_cos = min_lg_cos.min(lg_cos);
    }

    // Verify direct layer-0 Q4 & SymQ8 kernel fidelity on identical inputs
    // (free of cascading random-LM-head argmax flips).
    let (exp_cos, q8_qb_cos, q8_rd_cos) = {
        let mixed_w2 = Dfly2Weights::load(dir, &target_cfg).unwrap();
        let l0_m = &mixed_w2.layers[0];
        let l0_b = &bf16_model.weights().layers[0];
        let ids_t = MxArray::from_uint32(
            &[
                0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
            ],
            &[6, 3],
        )
        .unwrap();
        let w_t = f32_arr(
            &[
                1.5, 1.3, 1.198, 1.4, 1.4, 1.198, 1.6, 1.2, 1.198, 1.5, 1.3, 1.198, 1.4, 1.4,
                1.198, 1.6, 1.2, 1.198,
            ],
            &[6, 3],
        );
        let z_test = f32_arr(
            &rng.vec_f32(6 * cfg.routed_expert_hidden_size, 0.5),
            &[6, cfg.routed_expert_hidden_size],
        );
        let Dfly2Experts::Bf16 { gate_up, down } = &l0_b.mlp.experts else {
            unreachable!()
        };
        let r_q4 = match &l0_m.mlp.experts {
            Dfly2Experts::Affine4(a4) => {
                let p = a4.projs();
                mlx_core::models::hy_v4_flash::ops::affine4_routed_decode(
                    &z_test,
                    &ids_t,
                    &w_t,
                    &p[0].w,
                    &p[0].s,
                    &p[0].b,
                    &p[1].w,
                    &p[1].s,
                    &p[1].b,
                    &p[2].w,
                    &p[2].s,
                    &p[2].b,
                    cfg.swiglu_limit,
                )
                .unwrap()
                .unwrap()
            }
            Dfly2Experts::Nvfp4(nv) => {
                let inv = 1.0 / f64::from(nv.scale);
                let z_bf16 = z_test.astype(DType::BFloat16).unwrap();
                let z_in = if nv.scale != 1.0 {
                    z_bf16.mul_scalar(inv).unwrap()
                } else {
                    z_bf16
                };
                let w_in = if nv.scale != 1.0 {
                    w_t.mul_scalar(inv).unwrap()
                } else {
                    w_t.clone()
                };
                mlx_core::kernels::hy4::moe_routed_few(
                    &z_in,
                    &ids_t,
                    &w_in,
                    &nv.gate_w,
                    &nv.gate_s,
                    &nv.up_w,
                    &nv.up_s,
                    &nv.down_w,
                    &nv.down_s,
                    mlx_core::kernels::hy4::MoeWeightMode::Nvfp4,
                    cfg.swiglu_limit,
                )
                .unwrap()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
            }
            Dfly2Experts::SymQ8(q8) => {
                let z_bf16 = z_test.astype(DType::BFloat16).unwrap();
                mlx_core::kernels::hy4::moe_routed_few(
                    &z_bf16,
                    &ids_t,
                    &w_t,
                    &q8.gate_w,
                    &q8.gate_s,
                    &q8.up_w,
                    &q8.up_s,
                    &q8.down_w,
                    &q8.down_s,
                    mlx_core::kernels::hy4::MoeWeightMode::SymQ8,
                    cfg.swiglu_limit,
                )
                .unwrap()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
            }
            Dfly2Experts::Bf16 { .. } => unreachable!(),
        };
        let r_bf = mlx_core::models::hy_v4_flash::ops::try_bf16_routed_decode(
            &z_test,
            &ids_t,
            &w_t,
            gate_up,
            None,
            down,
            cfg.swiglu_limit,
        )
        .unwrap()
        .unwrap();
        let exp_cos = cosine_sim(&read_f32(&r_q4), &read_f32(&r_bf));
        let qx = f32_arr(
            &rng.vec_f32(6 * cfg.q_lora_rank, 0.5),
            &[6, cfg.q_lora_rank],
        );
        let q8_qb_cos = cosine_sim(
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&qx, &l0_m.self_attn.q_b_proj)
                    .unwrap(),
            ),
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&qx, &l0_b.self_attn.q_b_proj)
                    .unwrap(),
            ),
        );
        let x_test = f32_arr(&rng.vec_f32(6 * d, 0.5), &[6, d]);
        let q8_rd_cos = cosine_sim(
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&x_test, &l0_m.mlp.routed_down)
                    .unwrap(),
            ),
            &read_f32(
                &mlx_core::models::hy_v4_flash::moe::qlinear(&x_test, &l0_b.mlp.routed_down)
                    .unwrap(),
            ),
        );
        eprintln!(
            "  layer0 direct: affine4_experts_cos={exp_cos:.6}, q_b_symq8_cos={q8_qb_cos:.6}, routed_down_symq8_cos={q8_rd_cos:.6}"
        );
        (exp_cos, q8_qb_cos, q8_rd_cos)
    };

    let mut total_slots = 0usize;
    let mut exact_matches = 0usize;
    for i in 0..4 {
        for (a, b) in mixed_props[i]
            .draft_ids
            .iter()
            .zip(&bf16_props[i].draft_ids)
        {
            total_slots += 1;
            if a == b {
                exact_matches += 1;
            }
        }
    }
    let top1_agree = exact_matches as f64 / total_slots as f64;
    eprintln!(
        "DFly2-B6 Mixed vs BF16 parity: backbone_cos={bb_cos:.6}, slot1_hcorr_cos={slot1_hc_cos:.6}, slot1_logits_cos={slot1_lg_cos:.6}, min_hcorr_cos={min_hc_cos:.6}, min_logits_cos={min_lg_cos:.6}, slot1_top1={slot1_matches}/4, all_top1={exact_matches}/{total_slots} ({:.1}%)",
        top1_agree * 100.0
    );
    assert!(
        exp_cos > 0.985,
        "layer0 affine4 experts cosine {exp_cos} too low"
    );
    assert!(
        q8_qb_cos > 0.9999,
        "layer0 q_b SymQ8 cosine {q8_qb_cos} too low"
    );
    assert!(
        q8_rd_cos > 0.9999,
        "layer0 routed_down SymQ8 cosine {q8_rd_cos} too low"
    );
    assert!(bb_cos > 0.96, "3-layer backbone cosine {bb_cos} too low");
    assert!(
        slot1_hc_cos > 0.96,
        "slot 1 corrected hidden cosine {slot1_hc_cos} too low"
    );
    assert!(
        slot1_lg_cos > 0.96,
        "slot 1 logits cosine {slot1_lg_cos} too low"
    );
    assert!(
        slot1_matches >= 3,
        "slot 1 top-1 agreement {slot1_matches}/4 too low"
    );
    assert!(
        top1_agree >= 0.50,
        "autoregressive top-1 agreement {exact_matches}/{total_slots} ({:.1}%) too low",
        top1_agree * 100.0
    );
}

/// Builds a synthetic `HyV4FlashConfig` compatible with `cfg`: every layer index
/// in `cfg.target_kv_layers` is `Attn::Indexed` and all other trunk layers are
/// `Attn::Sliding`.
fn target_cfg_for_dfly2(cfg: &Dfly2Config) -> HyV4FlashConfig {
    let mut target = tiny_cfg();
    let max_kv_layer = cfg.target_kv_layers.iter().copied().max().unwrap_or(0);
    let n_layers = (max_kv_layer + 1).max(2);
    let template = target.layers[0].clone();
    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let mut lc = template.clone();
        lc.attn = if cfg.target_kv_layers.contains(&l) {
            Attn::Indexed
        } else {
            Attn::Sliding
        };
        lc.mtp = false;
        layers.push(lc);
    }
    target.n_layers = n_layers;
    target.layers = layers;
    target.vocab_size = cfg.vocab_size;
    target.dim = cfg.hidden_size;
    target.mla.kv_lora_rank = cfg.kv_lora_rank;
    target.mla.rope_dim = cfg.qk_rope_head_dim;
    target.rope_sections =
        mlx_core::models::hy_v4_flash::config::default_rope_sections(cfg.qk_rope_head_dim);
    target
}

fn dfly2_config_json(cfg: &Dfly2Config) -> String {
    let mut m = serde_json::Map::new();
    let mut put = |k: &str, v: serde_json::Value| {
        m.insert(k.to_string(), v);
    };
    put("architectures", serde_json::json!(["HY4DFlyDraftModel"]));
    put("model_type", serde_json::json!("hy4_angelspec_draft"));
    put("block_size", serde_json::json!(cfg.block_size));
    put("sample_from_anchor", serde_json::json!(false));
    put("vocab_size", serde_json::json!(cfg.vocab_size));
    put("hidden_size", serde_json::json!(cfg.hidden_size));
    put(
        "num_hidden_layers",
        serde_json::json!(cfg.num_hidden_layers),
    );
    put(
        "num_attention_heads",
        serde_json::json!(cfg.num_attention_heads),
    );
    put("rms_norm_eps", serde_json::json!(cfg.rms_norm_eps));
    put("hidden_act", serde_json::json!("silu"));
    put("q_lora_rank", serde_json::json!(cfg.q_lora_rank));
    put("kv_lora_rank", serde_json::json!(cfg.kv_lora_rank));
    put("qk_nope_head_dim", serde_json::json!(cfg.qk_nope_head_dim));
    put("qk_rope_head_dim", serde_json::json!(cfg.qk_rope_head_dim));
    put("v_head_dim", serde_json::json!(cfg.v_head_dim));
    put("gated_mla", serde_json::json!(true));
    put("gating_type", serde_json::json!("elementwise"));
    put("learnable_sink", serde_json::json!(true));
    put("attn_post_proj_norm", serde_json::json!(true));
    put("draft_mlp_type", serde_json::json!("moe"));
    put("num_experts", serde_json::json!(cfg.num_experts));
    put(
        "num_experts_per_tok",
        serde_json::json!(cfg.num_experts_per_tok),
    );
    put(
        "moe_intermediate_size",
        serde_json::json!(cfg.moe_intermediate_size),
    );
    put(
        "routed_expert_hidden_size",
        serde_json::json!(cfg.routed_expert_hidden_size),
    );
    put(
        "num_shared_experts",
        serde_json::json!(cfg.num_shared_experts),
    );
    put("route_norm", serde_json::json!(cfg.route_norm));
    put(
        "router_scaling_factor",
        serde_json::json!(cfg.router_scaling_factor),
    );
    put("swiglu_limit", serde_json::json!(cfg.swiglu_limit));
    put("sandwich_norm", serde_json::json!(true));
    put("mask_token_id", serde_json::json!(cfg.mask_token_id));
    put(
        "rope_parameters",
        serde_json::json!({ "rope_theta": cfg.rope_theta }),
    );
    put("mtp_fusion", serde_json::json!("slot0"));
    put("enable_hidden_correction", serde_json::json!(true));
    put(
        "hidden_correction_intermediate_size",
        serde_json::json!(cfg.hidden_correction_intermediate_size),
    );
    put("target_kv_layers", serde_json::json!(cfg.target_kv_layers));
    put(
        "target_index_layer",
        serde_json::json!(cfg.target_kv_layers),
    );
    put(
        "target_index_topk",
        serde_json::json!(cfg.target_index_topk),
    );
    put("attentive_correction", serde_json::json!(true));
    put(
        "attentive_correction_source_layer",
        serde_json::json!(cfg.attentive_correction_source_layer as isize),
    );
    put("attentive_correction_block_keys", serde_json::json!(true));
    put(
        "attentive_correction_block_mode",
        serde_json::json!("gated"),
    );
    put(
        "attentive_correction_block_kv_in",
        serde_json::json!("hidden_embed"),
    );
    put("causal_block", serde_json::json!(cfg.causal_block));
    serde_json::Value::Object(m).to_string()
}

/// Writes a complete synthetic DFly2 checkpoint (`config.json` +
/// `model.safetensors`) to `dir` and returns sentinel F32 tensors
/// `(model_norm, layer0_expert_bias, block_sink)` for exact reload assertions.
fn write_synthetic_dfly2_dir(
    dir: &Path,
    cfg: &Dfly2Config,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    std::fs::write(dir.join("config.json"), dfly2_config_json(cfg)).unwrap();

    let mut rng = Rng::new(seed);
    struct StBuilder {
        header: serde_json::Map<String, serde_json::Value>,
        blob: Vec<u8>,
    }
    impl StBuilder {
        fn push_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
            let start = self.blob.len() as u64;
            let mut rounded = Vec::with_capacity(vals.len());
            for &v in vals {
                let b = (v.to_bits() >> 16) as u16;
                self.blob.extend_from_slice(&b.to_le_bytes());
                rounded.push(f32::from_bits(u32::from(b) << 16));
            }
            let end = self.blob.len() as u64;
            self.header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            rounded
        }

        fn push_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let start = self.blob.len() as u64;
            for &v in vals {
                self.blob.extend_from_slice(&v.to_le_bytes());
            }
            let end = self.blob.len() as u64;
            self.header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
    }
    let mut st = StBuilder {
        header: serde_json::Map::new(),
        blob: Vec::new(),
    };

    let d = cfg.hidden_size;
    let h = cfg.num_attention_heads;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let kv_row = cfg.kv_row();
    let head_qk = cfg.head_dim_qk();
    let kv_b_rows = h * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let hv = h * cfg.v_head_dim;
    let e = cfg.num_experts;
    let ff = cfg.moe_intermediate_size;
    let lat = cfg.routed_expert_hidden_size;
    let hc_inter = cfg.hidden_correction_intermediate_size;

    // Global (5)
    let norm_vals: Vec<f32> = (0..d).map(|i| 1.0 + (i as f32) * 0.01).collect();
    let expected_model_norm = st.push_bf16("model.norm.weight", &[d], &norm_vals);
    st.push_bf16("model.mtp_fusion.enorm.weight", &[d], &rng.vec_f32(d, 0.5));
    st.push_bf16("model.mtp_fusion.hnorm.weight", &[d], &rng.vec_f32(d, 0.5));
    st.push_bf16("model.mtp_fusion.gate", &[d], &rng.vec_f32(d, 0.5));
    st.push_bf16(
        "model.mtp_fusion.eh_proj.weight",
        &[d, 2 * d],
        &rng.vec_f32(d * 2 * d, 0.2),
    );

    // Layers (22 * L)
    let mut expected_expert_bias = Vec::new();
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        st.push_bf16(
            &format!("{p}.input_layernorm.weight"),
            &[d],
            &rng.vec_f32(d, 0.5),
        );
        st.push_bf16(
            &format!("{p}.self_attn.q_a_proj.weight"),
            &[q_lora, d],
            &rng.vec_f32(q_lora * d, 0.2),
        );
        st.push_bf16(
            &format!("{p}.self_attn.q_a_layernorm.weight"),
            &[q_lora],
            &rng.vec_f32(q_lora, 0.5),
        );
        st.push_bf16(
            &format!("{p}.self_attn.q_b_proj.weight"),
            &[h * head_qk, q_lora],
            &rng.vec_f32(h * head_qk * q_lora, 0.2),
        );
        st.push_bf16(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            &[kv_row, d],
            &rng.vec_f32(kv_row * d, 0.2),
        );
        st.push_bf16(
            &format!("{p}.self_attn.kv_a_layernorm.weight"),
            &[kv_lora],
            &rng.vec_f32(kv_lora, 0.5),
        );
        st.push_bf16(
            &format!("{p}.self_attn.kv_b_proj.weight"),
            &[kv_b_rows, kv_lora],
            &rng.vec_f32(kv_b_rows * kv_lora, 0.2),
        );
        st.push_bf16(
            &format!("{p}.self_attn.linear_gate.weight"),
            &[hv, d],
            &rng.vec_f32(hv * d, 0.2),
        );
        st.push_bf16(
            &format!("{p}.self_attn.o_proj.weight"),
            &[d, hv],
            &rng.vec_f32(d * hv, 0.2),
        );
        st.push_bf16(
            &format!("{p}.self_attn.post_proj_norm.weight"),
            &[d],
            &rng.vec_f32(d, 0.5),
        );
        st.push_f32(
            &format!("{p}.self_attn.learnable_sink_param"),
            &[h],
            &rng.vec_f32(h, 0.5),
        );

        st.push_bf16(
            &format!("{p}.post_attention_layernorm.weight"),
            &[d],
            &rng.vec_f32(d, 0.5),
        );
        st.push_f32(
            &format!("{p}.mlp.gate.weight"),
            &[e, d],
            &rng.vec_f32(e * d, 0.2),
        );
        let bias_v: Vec<f32> = (0..e).map(|i| -0.25 + (i as f32) * 0.125).collect();
        if l == 0 {
            expected_expert_bias = bias_v.clone();
        }
        st.push_f32(&format!("{p}.mlp.expert_bias"), &[e], &bias_v);
        st.push_bf16(
            &format!("{p}.mlp.routed_expert_down_proj.weight"),
            &[lat, d],
            &rng.vec_f32(lat * d, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.routed_expert_up_proj.weight"),
            &[d, lat],
            &rng.vec_f32(d * lat, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.experts.gate_up_proj"),
            &[e, 2 * ff, lat],
            &rng.vec_f32(e * 2 * ff * lat, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.experts.down_proj"),
            &[e, lat, ff],
            &rng.vec_f32(e * lat * ff, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.shared_experts.gate_proj.weight"),
            &[ff, d],
            &rng.vec_f32(ff * d, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.shared_experts.up_proj.weight"),
            &[ff, d],
            &rng.vec_f32(ff * d, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.shared_experts.down_proj.weight"),
            &[d, ff],
            &rng.vec_f32(d * ff, 0.2),
        );
        st.push_bf16(
            &format!("{p}.mlp.combine_output_norm.weight"),
            &[d],
            &rng.vec_f32(d, 0.5),
        );
    }

    // Hidden correction + AttentiveCorrection (17)
    st.push_bf16(
        "model.hidden_correction.hidden_norm.weight",
        &[d],
        &rng.vec_f32(d, 0.5),
    );
    st.push_bf16(
        "model.hidden_correction.embed_norm.weight",
        &[d],
        &rng.vec_f32(d, 0.5),
    );
    st.push_bf16(
        "model.hidden_correction.gate_proj.weight",
        &[hc_inter, 2 * d],
        &rng.vec_f32(hc_inter * 2 * d, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.up_proj.weight",
        &[hc_inter, 2 * d],
        &rng.vec_f32(hc_inter * 2 * d, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.down_proj.weight",
        &[d, hc_inter],
        &rng.vec_f32(d * hc_inter, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.attention.q_in.weight",
        &[q_lora, 2 * d],
        &rng.vec_f32(q_lora * 2 * d, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.attention.q_a_layernorm.weight",
        &[q_lora],
        &rng.vec_f32(q_lora, 0.5),
    );
    st.push_bf16(
        "model.hidden_correction.attention.q_b_proj.weight",
        &[h * head_qk, q_lora],
        &rng.vec_f32(h * head_qk * q_lora, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.attention.kv_in.weight",
        &[kv_row, 2 * d],
        &rng.vec_f32(kv_row * 2 * d, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.attention.kv_a_layernorm.weight",
        &[kv_lora],
        &rng.vec_f32(kv_lora, 0.5),
    );
    st.push_bf16(
        "model.hidden_correction.attention.kv_b_proj.weight",
        &[kv_b_rows, kv_lora],
        &rng.vec_f32(kv_b_rows * kv_lora, 0.2),
    );
    st.push_bf16(
        "model.hidden_correction.attention.o_proj.weight",
        &[d, hv],
        &rng.vec_f32(d * hv, 0.2),
    );
    st.push_f32(
        "model.hidden_correction.attention.learnable_sink_param",
        &[h],
        &rng.vec_f32(h, 0.5),
    );
    st.push_bf16(
        "model.hidden_correction.attention.block_gate.weight",
        &[h, 2 * d],
        &rng.vec_f32(h * 2 * d, 0.2),
    );
    let expected_block_sink: Vec<f32> = (0..h).map(|i| 0.75 + (i as f32) * 0.5).collect();
    st.push_f32(
        "model.hidden_correction.attention.block_sink",
        &[h],
        &expected_block_sink,
    );
    st.push_f32(
        "model.hidden_correction.attention.block_gate_bias",
        &[h, cfg.block_size],
        &rng.vec_f32(h * cfg.block_size, 0.5),
    );
    st.push_f32(
        "model.hidden_correction.attention.block_rel_bias",
        &[h, cfg.block_size],
        &rng.vec_f32(h * cfg.block_size, 0.5),
    );

    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(st.header)).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + st.blob.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&st.blob);
    std::fs::write(dir.join("model.safetensors"), &file_bytes).unwrap();

    (
        expected_model_norm,
        expected_expert_bias,
        expected_block_sink,
    )
}

#[test]
fn snapshot_pins_fd_and_config_against_on_disk_replacement() {
    let tmp = Temp::new("dfly2-snapshot");
    let mut cfg = synthetic_cfg(
        64, // d
        2,  // h
        32, // q_lora
        64, // kv_lora
        32, // qk_nope
        32, // qk_rope
        32, // v_head
        4,  // e
        64, // ff
        64, // lat
        64, // hc_inter
        1,  // n_layers
        64, // vocab
        false,
    );
    // Layer 0 is Sliding, layer 1 is Indexed in `target_cfg`.
    cfg.target_kv_layers = vec![1];
    let target_cfg = target_cfg_for_dfly2(&cfg);
    assert_eq!(target_cfg.trunk()[0].attn, Attn::Sliding);
    assert_eq!(target_cfg.trunk()[1].attn, Attn::Indexed);

    let (want_norm, want_bias, want_sink) =
        write_synthetic_dfly2_dir(tmp.path(), &cfg, 0x5EED_1234);

    // 1. Open and pin one snapshot before admission.
    let snapshot = Dfly2Snapshot::open(tmp.path(), &target_cfg).unwrap();
    let estimated_bytes = snapshot.estimated_bytes;
    assert_eq!(snapshot.cfg, cfg);
    assert!(estimated_bytes > 0);

    // 2. Poison both `config.json` (sliding target layer + bogus dims) AND
    //    atomically replace `model.safetensors` with garbage on disk.
    let mut bad_cfg = cfg.clone();
    bad_cfg.target_kv_layers = vec![0]; // Sliding!
    bad_cfg.hidden_size = 9999; // Mismatched dim!
    std::fs::write(tmp.join("config.json"), dfly2_config_json(&bad_cfg)).unwrap();

    let poison_st = tmp.join("model.safetensors.poison");
    std::fs::write(&poison_st, b"NOT_A_VALID_SAFETENSORS_FILE_POISONED").unwrap();
    std::fs::rename(&poison_st, tmp.join("model.safetensors")).unwrap();

    // Opening a fresh snapshot against the mutated directory MUST now fail.
    assert!(
        Dfly2Snapshot::open(tmp.path(), &target_cfg).is_err(),
        "poisoned directory must fail fresh snapshot validation"
    );

    // 3. Loading from the already-pinned snapshot MUST succeed and read the
    //    exact original validated checkpoint from the pinned file descriptor.
    let loaded = Dfly2Weights::load_from_snapshot(snapshot).unwrap();
    assert_eq!(loaded.cfg, cfg);
    assert_eq!(loaded.bytes, estimated_bytes);
    assert_eq!(read_f32(&loaded.model_norm), want_norm);
    assert_eq!(loaded.layers[0].mlp.expert_bias_host, want_bias);
    assert_eq!(
        read_f32(&loaded.hidden_correction.attention.block_sink),
        want_sink
    );
}

/// Scalar FP32 reference for one lane of AttentiveCorrection context + causal
/// gated block read (`[H, 512]`).
#[allow(clippy::too_many_arguments)]
fn acorr_single_lane_fp32_ref(
    q_lane: &[f32],
    k_f16_as_f32: Option<&[f32]>,
    n_keys: usize,
    idx_row: &[i32],
    ctx_sinks: &[f32],
    blk_lane: &[f32],
    blk_cap: usize,
    gate_lin_lane: &[f32],
    rel_bias: &[f32],
    gate_bias: &[f32],
    max_slots: usize,
    block_sink: &[f32],
    h: usize,
    slot_idx: usize,
    scale: f32,
) -> Vec<f32> {
    const D_V: usize = 512;
    const D_K: usize = 576;
    let mut out = vec![0.0f32; h * D_V];
    for hi in 0..h {
        let qh = &q_lane[hi * D_K..(hi + 1) * D_K];

        // Context read
        let mut o_ctx = vec![0.0f32; D_V];
        if let Some(kv) = k_f16_as_f32 {
            let mut valid_scores = Vec::new();
            let mut valid_slots = Vec::new();
            for &slot in idx_row {
                if slot >= 0 && (slot as usize) < n_keys {
                    let s = slot as usize;
                    let ks = &kv[s * D_K..(s + 1) * D_K];
                    let mut dot = 0.0f64;
                    for c in 0..D_K {
                        dot += f64::from(qh[c]) * f64::from(ks[c]);
                    }
                    valid_scores.push(dot * f64::from(scale));
                    valid_slots.push(s);
                }
            }
            if !valid_scores.is_empty() {
                let mut mx = f64::from(ctx_sinks[hi]);
                for &sc in &valid_scores {
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut den = (f64::from(ctx_sinks[hi]) - mx).exp();
                let mut exps = Vec::with_capacity(valid_scores.len());
                for &sc in &valid_scores {
                    let e = (sc - mx).exp();
                    exps.push(e);
                    den += e;
                }
                let mut acc = vec![0.0f64; D_V];
                for (&s, &e) in valid_slots.iter().zip(&exps) {
                    let p = e / den;
                    let ks = &kv[s * D_K..s * D_K + D_V];
                    for c in 0..D_V {
                        acc[c] += p * f64::from(ks[c]);
                    }
                }
                for c in 0..D_V {
                    o_ctx[c] = acc[c] as f32;
                }
            }
        }

        // Gated causal block read over 0..=slot_idx
        let s_len = slot_idx + 1;
        assert!(blk_cap >= s_len);
        let mut lgt = vec![0.0f64; s_len];
        let mut mx = f64::from(block_sink[hi]);
        for k in 0..s_len {
            let bk = &blk_lane[k * D_K..(k + 1) * D_K];
            let mut dot = 0.0f64;
            for c in 0..D_K {
                dot += f64::from(qh[c]) * f64::from(bk[c]);
            }
            let val = dot * f64::from(scale) + f64::from(rel_bias[hi * max_slots + (slot_idx - k)]);
            lgt[k] = val;
            if val > mx {
                mx = val;
            }
        }
        let mut den = (f64::from(block_sink[hi]) - mx).exp();
        let mut exps = vec![0.0f64; s_len];
        for k in 0..s_len {
            exps[k] = (lgt[k] - mx).exp();
            den += exps[k];
        }
        let gate =
            (f64::from(gate_lin_lane[hi]) + f64::from(gate_bias[hi * max_slots + slot_idx])).tanh();
        for c in 0..D_V {
            let mut acc = 0.0f64;
            for k in 0..s_len {
                acc += (exps[k] / den) * f64::from(blk_lane[k * D_K + c]);
            }
            out[hi * D_V + c] = o_ctx[c] + (gate * acc) as f32;
        }
    }
    out
}

#[test]
fn acorr_attend_and_block_merge_match_fp32_reference_and_are_row_invariant() {
    // SAFETY: pure process-wide Metal availability probe.
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    exact_f32();

    const D_V: usize = 512;
    const D_K: usize = 576;
    const H: usize = 32;
    const N: usize = 4;
    const MAX_SLOTS: usize = 6;
    const N_KEYS: usize = 320;
    const SCALE: f32 = 0.0625;

    let mut rng = Rng::new(0xAC0B_5577);
    let q_v = rng.vec_f32(N * H * D_K, 0.25);
    let q_all = f32_arr(&q_v, &[N, H, D_K]);
    let kv_f16 = f32_arr(&rng.vec_f32(N_KEYS * D_K, 0.25), &[N_KEYS, D_K])
        .astype(DType::Float16)
        .unwrap();
    let kv_f32_v = read_f32(&kv_f16.astype(DType::Float32).unwrap());
    let (k0_split, k1_split) = split_kv_planes(&kv_f16);
    let ctx_sinks_v = rng.vec_f32(H, 0.8);
    let ctx_sinks = f32_arr(&ctx_sinks_v, &[H]);
    let blk_v = rng.vec_f32(N * MAX_SLOTS * D_K, 0.3);
    let blk_all_f32 = f32_arr(&blk_v, &[N, MAX_SLOTS, D_K]);
    let gate_lin_v = rng.vec_f32(N * H, 0.6);
    let gate_lin_all = f32_arr(&gate_lin_v, &[N, H]);
    let rel_bias_v = rng.vec_f32(H * MAX_SLOTS, 0.5);
    let rel_bias = f32_arr(&rel_bias_v, &[H, MAX_SLOTS]);
    let gate_bias_v = rng.vec_f32(H * MAX_SLOTS, 0.5);
    let gate_bias = f32_arr(&gate_bias_v, &[H, MAX_SLOTS]);
    let block_sink_v = rng.vec_f32(H, 0.8);
    let block_sink = f32_arr(&block_sink_v, &[H]);

    for &slot_idx in &[1usize, 5usize] {
        let s_len = slot_idx + 1;
        let blk_cur = blk_all_f32
            .slice(&[0, 0, 0], &[N as i64, s_len as i64, D_K as i64])
            .unwrap();
        let blk_cur_v = read_f32(&blk_cur);

        // 1. All-empty attend (k0=null, k1=null, idx=null) -> pure block read <= 1e-5 & bitwise N=1==N=4.
        let h_empty = unsafe {
            mlx_sys::mlx_hy4_dfly2_acorr_attend(
                q_all.as_raw_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                blk_cur.as_raw_ptr(),
                gate_lin_all.as_raw_ptr(),
                rel_bias.as_raw_ptr(),
                gate_bias.as_raw_ptr(),
                block_sink.as_raw_ptr(),
                slot_idx as i32,
                SCALE,
            )
        };
        assert!(
            !h_empty.is_null(),
            "acorr_attend empty must succeed on Metal"
        );
        let out_empty = MxArray::from_handle(h_empty, "test acorr_attend_empty").unwrap();
        let out_empty_v = read_f32(&out_empty);

        for lane in 0..N {
            let ref_lane = acorr_single_lane_fp32_ref(
                &q_v[lane * H * D_K..(lane + 1) * H * D_K],
                None,
                0,
                &[],
                &ctx_sinks_v,
                &blk_cur_v[lane * s_len * D_K..(lane + 1) * s_len * D_K],
                s_len,
                &gate_lin_v[lane * H..(lane + 1) * H],
                &rel_bias_v,
                &gate_bias_v,
                MAX_SLOTS,
                &block_sink_v,
                H,
                slot_idx,
                SCALE,
            );
            let got_lane = &out_empty_v[lane * H * D_V..(lane + 1) * H * D_V];
            let (mabs, _) = error_stats(got_lane, &ref_lane);
            assert!(
                mabs <= 1e-5,
                "slot={slot_idx} empty lane {lane}: max_abs={mabs:e} > 1e-5"
            );

            // Solo N=1 bitwise invariance check.
            let q1 = q_all
                .slice(
                    &[lane as i64, 0, 0],
                    &[lane as i64 + 1, H as i64, D_K as i64],
                )
                .unwrap();
            let b1 = blk_cur
                .slice(
                    &[lane as i64, 0, 0],
                    &[lane as i64 + 1, s_len as i64, D_K as i64],
                )
                .unwrap();
            let g1 = gate_lin_all
                .slice(&[lane as i64, 0], &[lane as i64 + 1, H as i64])
                .unwrap();
            let h1 = unsafe {
                mlx_sys::mlx_hy4_dfly2_acorr_attend(
                    q1.as_raw_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    b1.as_raw_ptr(),
                    g1.as_raw_ptr(),
                    rel_bias.as_raw_ptr(),
                    gate_bias.as_raw_ptr(),
                    block_sink.as_raw_ptr(),
                    slot_idx as i32,
                    SCALE,
                )
            };
            let solo_v = read_f32(&MxArray::from_handle(h1, "solo empty").unwrap());
            let got_bits: Vec<u32> = got_lane.iter().map(|x| x.to_bits()).collect();
            let solo_bits: Vec<u32> = solo_v.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                got_bits, solo_bits,
                "slot={slot_idx} empty lane {lane} N=4 vs N=1"
            );
        }

        // 2. acorr_block_merge with explicit FP32 read_ctx and read_ctx=null -> max_abs <= 1e-5 & bitwise N=1==N=4.
        let rc_v = rng.vec_f32(N * H * D_V, 0.4);
        let rc_all = f32_arr(&rc_v, &[N, H, D_V]);
        let h_bm = unsafe {
            mlx_sys::mlx_hy4_dfly2_acorr_block_merge(
                rc_all.as_raw_ptr(),
                q_all.as_raw_ptr(),
                blk_cur.as_raw_ptr(),
                gate_lin_all.as_raw_ptr(),
                rel_bias.as_raw_ptr(),
                gate_bias.as_raw_ptr(),
                block_sink.as_raw_ptr(),
                slot_idx as i32,
                SCALE,
            )
        };
        assert!(!h_bm.is_null(), "acorr_block_merge must succeed on Metal");
        let out_bm_v = read_f32(&MxArray::from_handle(h_bm, "test block_merge").unwrap());
        for lane in 0..N {
            let blk_ref = acorr_single_lane_fp32_ref(
                &q_v[lane * H * D_K..(lane + 1) * H * D_K],
                None,
                0,
                &[],
                &ctx_sinks_v,
                &blk_cur_v[lane * s_len * D_K..(lane + 1) * s_len * D_K],
                s_len,
                &gate_lin_v[lane * H..(lane + 1) * H],
                &rel_bias_v,
                &gate_bias_v,
                MAX_SLOTS,
                &block_sink_v,
                H,
                slot_idx,
                SCALE,
            );
            let want: Vec<f32> = rc_v[lane * H * D_V..(lane + 1) * H * D_V]
                .iter()
                .zip(&blk_ref)
                .map(|(a, b)| a + b)
                .collect();
            let got_lane = &out_bm_v[lane * H * D_V..(lane + 1) * H * D_V];
            let (mabs, _) = error_stats(got_lane, &want);
            assert!(
                mabs <= 1e-5,
                "slot={slot_idx} block_merge lane {lane}: max_abs={mabs:e} > 1e-5"
            );

            // Solo N=1 bitwise invariance check.
            let rc1 = rc_all
                .slice(
                    &[lane as i64, 0, 0],
                    &[lane as i64 + 1, H as i64, D_V as i64],
                )
                .unwrap();
            let q1 = q_all
                .slice(
                    &[lane as i64, 0, 0],
                    &[lane as i64 + 1, H as i64, D_K as i64],
                )
                .unwrap();
            let b1 = blk_cur
                .slice(
                    &[lane as i64, 0, 0],
                    &[lane as i64 + 1, s_len as i64, D_K as i64],
                )
                .unwrap();
            let g1 = gate_lin_all
                .slice(&[lane as i64, 0], &[lane as i64 + 1, H as i64])
                .unwrap();
            let h1 = unsafe {
                mlx_sys::mlx_hy4_dfly2_acorr_block_merge(
                    rc1.as_raw_ptr(),
                    q1.as_raw_ptr(),
                    b1.as_raw_ptr(),
                    g1.as_raw_ptr(),
                    rel_bias.as_raw_ptr(),
                    gate_bias.as_raw_ptr(),
                    block_sink.as_raw_ptr(),
                    slot_idx as i32,
                    SCALE,
                )
            };
            let solo_v = read_f32(&MxArray::from_handle(h1, "solo block_merge").unwrap());
            let got_bits: Vec<u32> = got_lane.iter().map(|x| x.to_bits()).collect();
            let solo_bits: Vec<u32> = solo_v.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                got_bits, solo_bits,
                "slot={slot_idx} block_merge lane {lane} N=4 vs N=1"
            );
        }

        // 3. Shared context attend (Whole & Split, single-split kmax=32 & multi-split kmax=256),
        //    including an all-`-1` empty lane (lane 0) alongside present lanes (lanes 1..3)!
        for &kmax in &[32usize, 256usize] {
            let mut idx_v = vec![-1i32; N * kmax];
            // lane 0: all -1 (empty lane)
            // lane 1: first 12 valid, rest -1
            for j in 0..12.min(kmax) {
                idx_v[kmax + j] = ((j * 7 + 3) % N_KEYS) as i32;
            }
            // lane 2: all valid
            for j in 0..kmax {
                idx_v[2 * kmax + j] = ((j * 5 + 11) % N_KEYS) as i32;
            }
            // lane 3: sparse valid with interleaved -1
            for j in 0..kmax {
                if j % 3 != 0 {
                    idx_v[3 * kmax + j] = ((j * 13 + 1) % N_KEYS) as i32;
                }
            }
            let idx_all = MxArray::from_int32(&idx_v, &[N as i64, kmax as i64]).unwrap();

            let h_whole = unsafe {
                mlx_sys::mlx_hy4_dfly2_acorr_attend(
                    q_all.as_raw_ptr(),
                    kv_f16.as_raw_ptr(),
                    std::ptr::null_mut(),
                    idx_all.as_raw_ptr(),
                    ctx_sinks.as_raw_ptr(),
                    blk_cur.as_raw_ptr(),
                    gate_lin_all.as_raw_ptr(),
                    rel_bias.as_raw_ptr(),
                    gate_bias.as_raw_ptr(),
                    block_sink.as_raw_ptr(),
                    slot_idx as i32,
                    SCALE,
                )
            };
            let h_split = unsafe {
                mlx_sys::mlx_hy4_dfly2_acorr_attend(
                    q_all.as_raw_ptr(),
                    k0_split.as_raw_ptr(),
                    k1_split.as_raw_ptr(),
                    idx_all.as_raw_ptr(),
                    ctx_sinks.as_raw_ptr(),
                    blk_cur.as_raw_ptr(),
                    gate_lin_all.as_raw_ptr(),
                    rel_bias.as_raw_ptr(),
                    gate_bias.as_raw_ptr(),
                    block_sink.as_raw_ptr(),
                    slot_idx as i32,
                    SCALE,
                )
            };
            assert!(!h_whole.is_null() && !h_split.is_null());
            let out_whole_v = read_f32(&MxArray::from_handle(h_whole, "attend whole").unwrap());
            let out_split_v = read_f32(&MxArray::from_handle(h_split, "attend split").unwrap());
            // Whole and Split must match bit-for-bit!
            let whole_bits: Vec<u32> = out_whole_v.iter().map(|x| x.to_bits()).collect();
            let split_bits: Vec<u32> = out_split_v.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                whole_bits, split_bits,
                "slot={slot_idx} kmax={kmax} whole vs split"
            );

            // Lane 0 (all -1) must be bitwise identical to the AllEmpty kernel output!
            let lane0_got: Vec<u32> = out_split_v[0..H * D_V]
                .iter()
                .map(|x| x.to_bits())
                .collect();
            let lane0_empty: Vec<u32> = out_empty_v[0..H * D_V]
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(
                lane0_got, lane0_empty,
                "slot={slot_idx} kmax={kmax} all-(-1) lane must match AllEmpty bitwise"
            );

            for lane in 0..N {
                let got_lane = &out_split_v[lane * H * D_V..(lane + 1) * H * D_V];
                let ref_lane = acorr_single_lane_fp32_ref(
                    &q_v[lane * H * D_K..(lane + 1) * H * D_K],
                    Some(&kv_f32_v),
                    N_KEYS,
                    &idx_v[lane * kmax..(lane + 1) * kmax],
                    &ctx_sinks_v,
                    &blk_cur_v[lane * s_len * D_K..(lane + 1) * s_len * D_K],
                    s_len,
                    &gate_lin_v[lane * H..(lane + 1) * H],
                    &rel_bias_v,
                    &gate_bias_v,
                    MAX_SLOTS,
                    &block_sink_v,
                    H,
                    slot_idx,
                    SCALE,
                );
                let (mabs, rel) = error_stats(got_lane, &ref_lane);
                let tol = if lane == 0 { 1e-5 } else { 2e-3 };
                assert!(
                    mabs <= tol || rel <= 1e-3,
                    "slot={slot_idx} kmax={kmax} lane {lane}: max_abs={mabs:e} rel={rel:e}"
                );

                // Compare against solo N=1 (and for lane 1 at kmax=256 also check unpadded kmax=12!).
                let q1 = q_all
                    .slice(
                        &[lane as i64, 0, 0],
                        &[lane as i64 + 1, H as i64, D_K as i64],
                    )
                    .unwrap();
                let b1 = blk_cur
                    .slice(
                        &[lane as i64, 0, 0],
                        &[lane as i64 + 1, s_len as i64, D_K as i64],
                    )
                    .unwrap();
                let g1 = gate_lin_all
                    .slice(&[lane as i64, 0], &[lane as i64 + 1, H as i64])
                    .unwrap();
                let idx1 = idx_all
                    .slice(&[lane as i64, 0], &[lane as i64 + 1, kmax as i64])
                    .unwrap();
                let h1 = unsafe {
                    mlx_sys::mlx_hy4_dfly2_acorr_attend(
                        q1.as_raw_ptr(),
                        k0_split.as_raw_ptr(),
                        k1_split.as_raw_ptr(),
                        idx1.as_raw_ptr(),
                        ctx_sinks.as_raw_ptr(),
                        b1.as_raw_ptr(),
                        g1.as_raw_ptr(),
                        rel_bias.as_raw_ptr(),
                        gate_bias.as_raw_ptr(),
                        block_sink.as_raw_ptr(),
                        slot_idx as i32,
                        SCALE,
                    )
                };
                let solo_v = read_f32(&MxArray::from_handle(h1, "solo attend").unwrap());
                let got_bits: Vec<u32> = got_lane.iter().map(|x| x.to_bits()).collect();
                let solo_bits: Vec<u32> = solo_v.iter().map(|x| x.to_bits()).collect();
                assert_eq!(
                    got_bits, solo_bits,
                    "slot={slot_idx} kmax={kmax} lane {lane} N=4 vs N=1 bitwise mismatch"
                );
            }
        }
    }
}

#[test]
fn sparse_top_k_draft_proposal_matches_support_and_n1_vs_n4_parity() {
    exact_f32();
    let vocab = 128usize;
    let d = 128usize;
    let kv_lora = 512usize;
    let qk_nope = 192usize;
    let qk_rope = 64usize;
    let kv_row = kv_lora + qk_rope;
    let cfg = synthetic_cfg(
        d, 8, 64, kv_lora, qk_nope, qk_rope, 64, 8, 64, 64, 128, 2, vocab, false,
    );
    let weights = synthetic_weights(&cfg, 0xDF12_7788, true, false);
    let mut rng = Rng::new(0xDF12_8899);
    let token_embd = Dense::Array(bf16_arr(&rng.vec_f32(vocab * d, 0.7), &[vocab, d]));
    let lm_head = Dense::Array(bf16_arr(&rng.vec_f32(vocab * d, 0.5), &[vocab, d]));
    let model = Dfly2DraftModel::new(weights, Some(&lm_head)).unwrap();

    let positions = [0usize, 17, 65, 130];
    let anchors = [3u32, 19, 42, 99];
    let caps = [5usize, 3, 5, 4];

    let n_keys = 160usize;
    let kv_l0 = f32_arr(&rng.vec_f32(n_keys * kv_row, 0.5), &[n_keys, kv_row])
        .astype(DType::Float16)
        .unwrap();
    let kv_l1 = f32_arr(&rng.vec_f32(n_keys * kv_row, 0.5), &[n_keys, kv_row])
        .astype(DType::Float16)
        .unwrap();
    let (l0_k0, l0_k1) = split_kv_planes(&kv_l0);
    let (l1_k0, l1_k1) = split_kv_planes(&kv_l1);

    let h_prevs: Vec<MxArray> = (0..4)
        .map(|_| f32_arr(&rng.vec_f32(d, 0.7), &[1, d]))
        .collect();
    let topks: Vec<[MxArray; 2]> = positions
        .iter()
        .enumerate()
        .map(|(lane_i, &p)| {
            let make = |salt: usize| {
                let kmax = 32usize;
                let v: Vec<i32> = (0..kmax)
                    .map(|j| {
                        if p == 0 || j % 7 == 0 {
                            -1
                        } else {
                            ((lane_i * 11 + j * 5 + salt) % p) as i32
                        }
                    })
                    .collect();
                MxArray::from_int32(&v, &[1, kmax as i64]).unwrap()
            };
            [make(0), make(3)]
        })
        .collect();
    let lane_kvs: Vec<[TargetLayerKv<'_>; 2]> = (0..4)
        .map(|i| {
            if positions[i] == 0 {
                [TargetLayerKv::Empty, TargetLayerKv::Empty]
            } else {
                [
                    TargetLayerKv::Present {
                        keys: KeyRows::Split(&l0_k0, &l0_k1),
                        topk: &topks[i][0],
                    },
                    TargetLayerKv::Present {
                        keys: KeyRows::Split(&l1_k0, &l1_k1),
                        topk: &topks[i][1],
                    },
                ]
            }
        })
        .collect();

    let sparse_cfg = SamplingConfig {
        temperature: Some(0.8),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: Some(0.0),
    };
    let dense_cfg = SamplingConfig {
        temperature: Some(0.8),
        top_k: None,
        top_p: Some(0.95),
        min_p: Some(0.0),
    };

    let mut solo_rngs: Vec<StdRng> = (0..4)
        .map(|i| StdRng::seed_from_u64(1234 + i as u64))
        .collect();
    let mut batch_rngs: Vec<StdRng> = (0..4)
        .map(|i| StdRng::seed_from_u64(1234 + i as u64))
        .collect();

    fn make_sampling<'a>(
        i: usize,
        r: &'a mut StdRng,
        sparse_cfg: SamplingConfig,
        dense_cfg: SamplingConfig,
    ) -> Dfly2LaneSampling<'a> {
        match i {
            0 | 1 => Dfly2LaneSampling::Stochastic {
                config: sparse_cfg,
                rng: r,
                sparse_top_k: Some(20),
            },
            2 => Dfly2LaneSampling::Stochastic {
                config: dense_cfg,
                rng: r,
                sparse_top_k: None,
            },
            _ => Dfly2LaneSampling::Greedy,
        }
    }

    let mut solo_props = Vec::with_capacity(4);
    for (i, rng_i) in solo_rngs.iter_mut().enumerate() {
        let mut lane = Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: (positions[i] >= 1).then_some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: caps[i],
            sampling: make_sampling(i, rng_i, sparse_cfg, dense_cfg),
        };
        solo_props.push(model.propose_one(&token_embd, &lm_head, &mut lane).unwrap());
    }

    let mut batch_lanes: Vec<Dfly2LaneInput<'_>> = batch_rngs
        .iter_mut()
        .enumerate()
        .map(|(i, rng_i)| Dfly2LaneInput {
            anchor: anchors[i],
            cache_len: positions[i],
            rope_pos: positions[i] as u64,
            h_prev: (positions[i] >= 1).then_some(&h_prevs[i]),
            target_kv: &lane_kvs[i],
            max_drafts: caps[i],
            sampling: make_sampling(i, rng_i, sparse_cfg, dense_cfg),
        })
        .collect();
    let batch_props = model
        .propose_batch(&token_embd, &lm_head, &mut batch_lanes)
        .unwrap();

    for i in 0..4 {
        assert_eq!(batch_props[i].draft_ids.len(), caps[i]);
        assert_eq!(
            batch_props[i].draft_ids, solo_props[i].draft_ids,
            "lane {i} N=4 vs N=1 draft_ids mismatch"
        );
        match i {
            0 | 1 => {
                assert!(
                    batch_props[i].draft_dists.is_empty(),
                    "sparse lane {i} must not emit dense draft_dists"
                );
                assert!(
                    batch_props[i].draft_sparse_dists_for_test().is_empty(),
                    "sparse lane {i} must keep sparse distributions on device (no host draft_sparse_dists)"
                );
                assert!(
                    solo_props[i].draft_sparse_dists_for_test().is_empty(),
                    "solo sparse lane {i} must keep sparse distributions on device"
                );
                let b_dev = batch_props[i]
                    .device_draft_sparse_for_test()
                    .expect("sparse lane must populate device_draft_sparse");
                let s_dev = solo_props[i]
                    .device_draft_sparse_for_test()
                    .expect("solo sparse lane must populate device_draft_sparse");
                assert!(
                    b_dev.ids.is_available() && b_dev.probs.is_available(),
                    "lane {i} device_draft_sparse must already be evaluated by DFly2"
                );
                assert_eq!(b_dev.vocab_size, vocab);
                assert_eq!(s_dev.vocab_size, vocab);
                assert_eq!(b_dev.ids.shape().unwrap().as_ref(), &[caps[i] as i64, 20]);
                assert_eq!(b_dev.probs.shape().unwrap().as_ref(), &[caps[i] as i64, 20]);
                let b_ids_all = b_dev.ids.to_int32().unwrap();
                let s_ids_all = s_dev.ids.to_int32().unwrap();
                let b_probs_all = b_dev.probs.to_float32().unwrap();
                let s_probs_all = s_dev.probs.to_float32().unwrap();
                for (step, &sampled) in batch_props[i].draft_ids.iter().enumerate().take(caps[i]) {
                    let span = step * 20..(step + 1) * 20;
                    let b_ids = &b_ids_all.as_ref()[span.clone()];
                    let s_ids = &s_ids_all.as_ref()[span.clone()];
                    let b_probs = &b_probs_all.as_ref()[span.clone()];
                    let s_probs = &s_probs_all.as_ref()[span];
                    assert_eq!(b_ids, s_ids, "lane {i} step {step} sparse ids N=4 vs N=1");
                    if mlx_core::accelerator::host_has_metal() {
                        assert_eq!(
                            b_probs, s_probs,
                            "lane {i} step {step} sparse probs N=4 vs N=1"
                        );
                    } else {
                        for (&bp, &sp) in b_probs.iter().zip(s_probs) {
                            assert!(
                                (bp - sp).abs() < 0.05,
                                "lane {i} step {step} sparse probs N=4 ({b_probs:?}) vs N=1 ({s_probs:?})"
                            );
                        }
                    }
                    let sum: f64 = b_probs.iter().map(|&p| f64::from(p)).sum();
                    assert!(
                        (sum - 1.0).abs() < 1e-5,
                        "lane {i} step {step} probs sum={sum}"
                    );
                    let pos_in_support = b_ids
                        .iter()
                        .position(|&id| id == sampled)
                        .expect("sampled draft token must lie in sparse top-k support");
                    assert!(
                        b_probs[pos_in_support] > 0.0,
                        "sampled draft token must have positive probability"
                    );
                }
            }
            2 => {
                assert_eq!(batch_props[i].draft_dists.len(), caps[i]);
                assert!(batch_props[i].draft_sparse_dists_for_test().is_empty());
                assert!(batch_props[i].device_draft_sparse_for_test().is_none());
                assert!(solo_props[i].device_draft_sparse_for_test().is_none());
            }
            _ => {
                assert!(batch_props[i].draft_dists.is_empty());
                assert!(batch_props[i].draft_sparse_dists_for_test().is_empty());
                assert!(batch_props[i].device_draft_sparse_for_test().is_none());
                assert!(solo_props[i].device_draft_sparse_for_test().is_none());
            }
        }
    }
}
