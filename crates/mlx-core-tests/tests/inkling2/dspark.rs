#[allow(unused_imports)]
pub(crate) use mlx_core::array::attention::scaled_dot_product_attention;
#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::{DeviceSparseRows, DsparkProposal};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::dspark_turn::sampled_rows_take;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::ChatParams;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::apply_sublayer_rms_norm;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_MODE, LinearProj, QuantizedLinear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Activations, Embedding, Linear, RoPE};
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::{self, is_greedy_temperature};
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf::{
    GgufLoadOptions, GgufMetaValue, is_inkling2_dspark_gguf, load_gguf_tensors, parse_gguf,
};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use rand::RngExt;
#[allow(unused_imports)]
pub(crate) use std::collections::HashMap;
#[allow(unused_imports)]
pub(crate) use std::fs;
#[allow(unused_imports)]
pub(crate) use std::path::{Path, PathBuf};

mod tests {
    use super::*;

    #[test]
    fn draft_layer_kv_slab_matches_concat_for_global_and_local() {
        let n_kv = 2i64;
        let hd = 16i64;
        let swa = 64i64;
        let mut seed = 0x51AB_1234u64;
        let mut make_chunk = |len: i64| -> (MxArray, MxArray) {
            let count = (n_kv * len * hd) as usize;
            let mut kv = Vec::with_capacity(count);
            let mut vv = Vec::with_capacity(count);
            for _ in 0..count {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                kv.push(((seed >> 40) as f32) / 16777216.0 - 0.5);
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                vv.push(((seed >> 40) as f32) / 16777216.0 - 0.5);
            }
            (
                MxArray::from_float32(&kv, &[1, n_kv, len, hd])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                MxArray::from_float32(&vv, &[1, n_kv, len, hd])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            )
        };

        for &is_local in &[false, true] {
            let mut slab = DraftLayerKV::default();
            let mut ref_k: Option<MxArray> = None;
            let mut ref_v: Option<MxArray> = None;

            // Exercise initial prefill chunk (> swa for local), incremental appends across
            // multiple 256-token slab growth/compaction boundaries!
            let chunks = [
                80i64, 1, 3, 7, 5, 4, 8, 6, 7, 3, 5, 7, 7, 7, 7, 7, 128, 7, 5, 3, 200, 4, 7,
            ];
            for &keep in &chunks {
                let (k_in, v_in) = make_chunk(keep);
                slab.append(&k_in, &v_in, is_local, swa).unwrap();

                let (mut ck, mut cv) = match (ref_k.take(), ref_v.take()) {
                    (Some(pk), Some(pv)) => (
                        MxArray::concatenate(&pk, &k_in, 2).unwrap(),
                        MxArray::concatenate(&pv, &v_in, 2).unwrap(),
                    ),
                    _ => (k_in, v_in),
                };
                if is_local {
                    let len = ck.shape().unwrap()[2];
                    if len > swa {
                        ck = ck
                            .slice(&[0, 0, len - swa, 0], &[1, n_kv, len, hd])
                            .unwrap();
                        cv = cv
                            .slice(&[0, 0, len - swa, 0], &[1, n_kv, len, hd])
                            .unwrap();
                    }
                }
                let (sk, sv) = slab.view().unwrap().expect("slab non-empty");
                assert_eq!(
                    sk.to_float32().unwrap().as_ref(),
                    ck.to_float32().unwrap().as_ref(),
                    "DraftLayerKV K mismatch (is_local={is_local}, keep={keep})"
                );
                assert_eq!(
                    sv.to_float32().unwrap().as_ref(),
                    cv.to_float32().unwrap().as_ref(),
                    "DraftLayerKV V mismatch (is_local={is_local}, keep={keep})"
                );
                ref_k = Some(ck);
                ref_v = Some(cv);
            }
        }
    }

    #[test]
    fn fold_markov_head_f64_matches_exact_double_precision() {
        let vocab = 12usize;
        let hidden = 8usize;
        let rank = 4usize;

        let lm_vals: Vec<f32> = (0..(vocab * hidden))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
            .collect();
        let proj_vals: Vec<f32> = (0..(hidden * rank))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let bias_vals: Vec<f32> = (0..hidden).map(|i| (i as f32 - 3.5) * 0.1).collect();

        let mut lm_lin = Linear::new(hidden as u32, vocab as u32, Some(false)).unwrap();
        lm_lin
            .set_weight(
                &MxArray::from_float32(&lm_vals, &[vocab as i64, hidden as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            )
            .unwrap();
        let lm_proj = LinearProj::Standard(lm_lin);
        let hw = MxArray::from_float32(&proj_vals, &[hidden as i64, rank as i64]).unwrap();
        let hb = MxArray::from_float32(&bias_vals, &[hidden as i64]).unwrap();

        let (fw_t, fb) = fold_markov_head_f64(&lm_proj, &hw, &hb, vocab, hidden, rank).unwrap();
        assert_eq!(fw_t.shape().unwrap().as_ref(), &[rank as i64, vocab as i64]);
        assert_eq!(fb.shape().unwrap().as_ref(), &[1, vocab as i64]);

        let got_w = fw_t
            .transpose(None)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let got_b = fb.astype(DType::Float32).unwrap().to_float32().unwrap();
        let lm_bf16_vals = lm_proj
            .dequantized_weight()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        for v in 0..vocab {
            let mut exp_b = 0.0_f64;
            for h in 0..hidden {
                exp_b += f64::from(lm_bf16_vals[v * hidden + h]) * f64::from(bias_vals[h]);
            }
            assert!(
                (got_b[v] - exp_b as f32).abs() < 2e-2,
                "bias[{v}]: got {} expected {exp_b}",
                got_b[v]
            );
            for r in 0..rank {
                let mut exp_w = 0.0_f64;
                for h in 0..hidden {
                    exp_w += f64::from(lm_bf16_vals[v * hidden + h])
                        * f64::from(proj_vals[h * rank + r]);
                }
                let got = got_w[v * rank + r];
                assert!(
                    (got - exp_w as f32).abs() < 2e-2,
                    "weight[{v},{r}]: got {got} expected {exp_w}"
                );
            }
        }
    }

    #[test]
    fn markov_gate_matches_formula() {
        let rank = 4i64;
        let raw_vals: Vec<f32> = vec![
            0.5, -0.5, 1.0, -1.0, // gate
            0.25, -0.25, 0.75, -0.75, // cand
            0.1, -0.2, 0.3, -0.4, // out
        ];
        let state_vals: Vec<f32> = vec![0.2, -0.3, 0.4, -0.5];
        let raw = MxArray::from_float32(&raw_vals, &[1, 3 * rank]).unwrap();
        let state = MxArray::from_float32(&state_vals, &[1, rank])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (next_state, latent) = markov_gate(&raw, &state, rank).unwrap();
        let ns = next_state
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let lat = latent.astype(DType::Float32).unwrap().to_float32().unwrap();
        for c in 0..4 {
            let g = 1.0_f32 / (1.0 + (-raw_vals[c]).exp());
            let cand = raw_vals[4 + c].tanh();
            let exp_ns = g * state_vals[c] + (1.0 - g) * cand;
            let exp_lat = raw_vals[8 + c].tanh();
            assert!(
                (ns[c] - exp_ns).abs() < 2e-2,
                "state[{c}]: {} vs {exp_ns}",
                ns[c]
            );
            assert!(
                (lat[c] - exp_lat).abs() < 2e-2,
                "latent[{c}]: {} vs {exp_lat}",
                lat[c]
            );
        }
    }

    #[test]
    fn mix_rmsnorm_weights_and_normalizes() {
        let t0 = MxArray::from_float32(&[1.0, 0.0, 0.0, 0.0], &[1, 4]).unwrap();
        let t1 = MxArray::from_float32(&[0.0, 3.0, 0.0, 0.0], &[1, 4]).unwrap();
        let w = MxArray::from_float32(&[1.0, 1.0, 1.0, 1.0], &[4]).unwrap();
        let out = mix_rmsnorm(&[&t0, &t1], &[0.5, 0.5], &w, 1e-6)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        // mixed = [0.5, 1.5, 0, 0], mean_sq = (0.25 + 2.25)/4 = 0.625, inv_rms = 1/sqrt(0.625)
        let inv_rms = 1.0_f32 / (0.625_f32 + 1e-6).sqrt();
        assert!((out[0] - 0.5 * inv_rms).abs() < 2e-2);
        assert!((out[1] - 1.5 * inv_rms).abs() < 2e-2);
        assert!(out[2].abs() < 1e-4);
        assert!(out[3].abs() < 1e-4);
    }

    #[test]
    fn real_dspark_gguf_auto_discovery_and_metadata() {
        let dir = Path::new("/Users/brooklyn/.mlx-node/models/inkling-2-mini-gguf");
        if !dir.exists() {
            return;
        }
        let found = crate::support::discover_inkling2_dspark_gguf(dir)
            .expect("should discover dspark GGUF");
        assert!(
            found
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .contains("dspark")
        );
        let gguf = parse_gguf(&found).expect("parse dspark GGUF");
        let target_cfg = Inkling2Config::from_json_str(
            &serde_json::json!({
                "model_type": "inkling2",
                "hidden_size": 2304,
                "num_hidden_layers": 48,
                "num_physical_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "sliding_window": 1024,
                "n_layers_per_attn_res_block": 6,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            })
            .to_string(),
            true,
        )
        .unwrap();
        let dcfg =
            Inkling2DsparkDraftConfig::from_gguf_metadata(&gguf.metadata, &target_cfg).unwrap();
        assert_eq!(dcfg.num_hidden_layers, 3);
        assert_eq!(dcfg.block_size, 8);
        assert_eq!(dcfg.num_draft_tokens(), 7);
        assert_eq!(dcfg.markov_rank, 256);
        assert_eq!(dcfg.target_layer_ids, vec![5, 23, 41, 48]);
        assert_eq!(dcfg.sliding_window, 1024);
        assert_eq!(dcfg.sliding_window_pattern, vec![true, false, true]);
    }

    #[test]
    fn real_dspark_mtp_safetensors_auto_discovery_and_metadata() {
        let dir = Path::new("/Users/brooklyn/.mlx-node/models/inkling-2-mini");
        if !dir.join("mtp.safetensors").exists() {
            return;
        }
        let found =
            crate::support::discover_inkling2_dspark(dir).expect("should discover mtp.safetensors");
        assert_eq!(
            found.file_name().and_then(|s| s.to_str()),
            Some("mtp.safetensors")
        );
        let config_raw = fs::read_to_string(dir.join("config.json")).unwrap();
        let target_cfg = Inkling2Config::from_json_str(&config_raw, false).unwrap();
        let dcfg =
            Inkling2DsparkDraftConfig::from_mtp_config_json(&dir.join("config.json"), &target_cfg)
                .unwrap();
        assert_eq!(dcfg.num_hidden_layers, 3);
        assert_eq!(dcfg.block_size, 8);
        assert_eq!(dcfg.num_draft_tokens(), 7);
        assert_eq!(dcfg.markov_rank, 256);
        assert_eq!(dcfg.target_layer_ids, vec![5, 23, 41, 48]);
        assert_eq!(dcfg.sliding_window, 1024);
        assert_eq!(dcfg.sliding_window_pattern, vec![true, false, true]);
    }

    #[test]
    fn adaptive_draft_depth_scales_up_down_and_respects_bounds() {
        let mut ctrl = AdaptiveDraftDepth::new(7);
        assert_eq!(ctrl.current_depth(7), 3);
        assert_eq!(ctrl.current_depth(2), 2);

        // Sustained full-accept streaks ramp smoothly up to max_k = 7.
        ctrl.observe(3, 3);
        ctrl.observe(3, 3);
        assert_eq!(ctrl.current_depth(7), 4);
        ctrl.observe(4, 4);
        ctrl.observe(4, 4);
        assert_eq!(ctrl.current_depth(7), 5);
        ctrl.observe(5, 5);
        ctrl.observe(5, 5);
        assert_eq!(ctrl.current_depth(7), 6);
        ctrl.observe(6, 6);
        ctrl.observe(6, 6);
        assert_eq!(ctrl.current_depth(7), 7);
        // Never exceeds max_k.
        ctrl.observe(7, 7);
        ctrl.observe(7, 7);
        assert_eq!(ctrl.current_depth(7), 7);

        // Low-accept regime contracts smoothly back down to min_k = 3.
        for _ in 0..8 {
            ctrl.observe(ctrl.current_depth(7), 1);
        }
        assert_eq!(ctrl.current_depth(7), 3);
        assert!(ctrl.ema_accept() < 1.85);

        // Zero-drafted (AR tail/fallback) observations are ignored.
        ctrl.observe(0, 0);
        assert_eq!(ctrl.current_depth(7), 3);

        // Externally-capped right-censored full-accept tail cycles do not perturb EMA or scale up.
        let mut tail_ctrl = AdaptiveDraftDepth::new(7);
        let ema_before = tail_ctrl.ema_accept();
        tail_ctrl.observe(1, 1);
        tail_ctrl.observe(2, 2);
        assert_eq!(tail_ctrl.current_depth(7), 3);
        assert_eq!(tail_ctrl.ema_accept(), ema_before);
    }

    #[test]
    fn dspark_discovery_orders_by_target_format_and_skips_truncated_mtp_safetensors() {
        fn build_dspark_gguf_header() -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
            out.extend_from_slice(&4u64.to_le_bytes()); // kv_count
            let write_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            };
            // general.architecture = "dflash"
            write_str(&mut out, "general.architecture");
            out.extend_from_slice(&8u32.to_le_bytes());
            write_str(&mut out, "dflash");
            // dflash.dspark.markov_rank = 256
            write_str(&mut out, "dflash.dspark.markov_rank");
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&256u32.to_le_bytes());
            // tokenizer.ggml.pre = "inkling2"
            write_str(&mut out, "tokenizer.ggml.pre");
            out.extend_from_slice(&8u32.to_le_bytes());
            write_str(&mut out, "inkling2");
            // dflash.target_layers = [5, 23, 41, 48]
            write_str(&mut out, "dflash.target_layers");
            out.extend_from_slice(&9u32.to_le_bytes()); // array
            out.extend_from_slice(&4u32.to_le_bytes()); // u32 elem
            out.extend_from_slice(&4u64.to_le_bytes()); // len
            for &id in &[5u32, 23, 41, 48] {
                out.extend_from_slice(&id.to_le_bytes());
            }
            out
        }

        let tmp = std::env::temp_dir().join(format!(
            "inkling2-dspark-discovery-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"inkling2_loop","mtp_config":{"markov_rank":256,"target_layer_ids":[5,23,41,48]}}"#,
        )
        .unwrap();
        let gguf_path = tmp.join("dspark-Inkling-2-Mini-Q8_0.gguf");
        fs::write(&gguf_path, build_dspark_gguf_header()).unwrap();

        // 1. Truncated/non-safetensors mtp.safetensors MUST NOT hide the valid GGUF companion!
        let mtp_path = tmp.join("mtp.safetensors");
        fs::write(&mtp_path, b"truncated-garbage").unwrap();
        assert!(!is_inkling2_mtp_safetensors(&mtp_path));
        let cands_st = discover_inkling2_dspark_candidates(&tmp, false);
        assert_eq!(cands_st, vec![gguf_path.clone()]);

        // 2. Structurally valid mtp.safetensors + valid GGUF:
        //    - SafeTensors target (prefer_gguf=false) -> [mtp.safetensors, dspark-*.gguf]
        //    - GGUF target (prefer_gguf=true) -> [dspark-*.gguf, mtp.safetensors]
        let hdr = br#"{"fuse_weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#;
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr);
        st_bytes.extend_from_slice(&[0u8; 32]);
        fs::write(&mtp_path, st_bytes).unwrap();
        assert!(is_inkling2_mtp_safetensors(&mtp_path));

        let cands_prefer_st = resolve_inkling2_dspark_candidates(&tmp, &tmp, false, None).unwrap();
        assert_eq!(cands_prefer_st, vec![mtp_path.clone(), gguf_path.clone()]);

        let cands_prefer_gguf = resolve_inkling2_dspark_candidates(&tmp, &tmp, true, None).unwrap();
        assert_eq!(cands_prefer_gguf, vec![gguf_path, mtp_path]);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dspark_sampled_top_k_zero_and_batched_non_greedy_match_sequential_with_zero_mid_loop_syncs()
    {
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        let hidden = 32usize;
        let inter = 64usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 8usize;
        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let vocab = 64usize;
        let unpadded = 60usize;
        let rank = 32usize;
        let block_size = 8usize;
        let num_layers = 2usize;

        let seed = std::cell::Cell::new(0xD59A_1234u64);
        let det_f32 = |shape: &[i64], scale: f32, bias: f32| -> MxArray {
            let count: usize = shape.iter().map(|&d| d as usize).product();
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                let s = seed.get().wrapping_mul(6364136223846793005).wrapping_add(1);
                seed.set(s);
                let u = ((s >> 40) as f32) / 16777216.0 - 0.5;
                vals.push(u * scale + bias);
            }
            MxArray::from_float32(&vals, shape).unwrap()
        };
        let det_bf16 = |shape: &[i64], scale: f32, bias: f32| -> MxArray {
            det_f32(shape, scale, bias).astype(DType::BFloat16).unwrap()
        };
        let make_lin = |out_d: usize, in_d: usize, scale: f32| -> LinearProj {
            let w = det_bf16(&[out_d as i64, in_d as i64], scale, 0.0);
            LinearProj::Standard(Linear::from_weights(&w, None).unwrap())
        };

        let embed_w = det_bf16(&[vocab as i64, hidden as i64], 0.3, 0.0);
        let target_embed = Embedding::from_weight(&embed_w).unwrap();
        let target_embed_norm = det_f32(&[hidden as i64], 0.05, 1.0);
        let lm_w = det_bf16(&[vocab as i64, hidden as i64], 0.4, 0.0);
        let target_lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).unwrap());

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(Inkling2DsparkLayer {
                is_local: l == 0,
                input_layernorm: det_f32(&[hidden as i64], 0.05, 1.0),
                post_attention_layernorm: det_f32(&[hidden as i64], 0.05, 1.0),
                dflare_norm: det_f32(&[hidden as i64], 0.05, 1.0),
                q_norm: det_f32(&[hd as i64], 0.05, 1.0),
                k_norm: det_f32(&[hd as i64], 0.05, 1.0),
                k_ctx_norm: det_f32(&[hd as i64], 0.05, 1.0),
                fused_qkv: None,
                q_proj: make_lin(q_dim, hidden, 0.15),
                k_proj: make_lin(kv_dim, hidden, 0.15),
                v_proj: make_lin(kv_dim, hidden, 0.15),
                fused_kv_ctx: None,
                k_ctx_proj: make_lin(kv_dim, hidden, 0.15),
                v_ctx_proj: make_lin(kv_dim, hidden, 0.15),
                o_proj: make_lin(hidden, q_dim, 0.15),
                fused_gate_up: None,
                gate_proj: make_lin(inter, hidden, 0.15),
                up_proj: make_lin(inter, hidden, 0.15),
                down_proj: make_lin(hidden, inter, 0.15),
            });
        }

        let fold_w_bf16 = det_bf16(&[unpadded as i64, rank as i64], 0.25, 0.0);
        let fold_weight_t = Some(det_bf16(&[rank as i64, vocab as i64], 0.25, 0.0));
        let fold_weight_q8 = {
            #[cfg(target_os = "macos")]
            {
                if unsafe { mlx_sys::mlx_metal_is_available() } {
                    Some(quantize_fold_weight_q8(&fold_w_bf16).unwrap())
                } else {
                    None
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = &fold_w_bf16;
                None
            }
        };

        let markov_head = Inkling2MarkovHead {
            markov_rank: rank,
            dflare_norm: det_f32(&[hidden as i64], 0.05, 1.0),
            markov_w1: det_bf16(&[vocab as i64, rank as i64], 0.25, 0.0),
            rnn_bias_f32: det_f32(&[1, (3 * rank) as i64], 0.1, 0.0),
            rnn_proj_rec_w_t: det_bf16(&[(2 * rank) as i64, (3 * rank) as i64], 0.15, 0.0),
            rnn_proj_ctx_w_t: det_bf16(&[(2 * hidden) as i64, (3 * rank) as i64], 0.15, 0.0),
            fold_weight_q8,
            fold_weight_t,
            fold_bias: det_bf16(&[1, vocab as i64], 0.1, 0.0),
            one_scalar: MxArray::scalar_float(1.0).unwrap(),
        };

        let draft = Inkling2DsparkModel {
            config: Inkling2DsparkDraftConfig {
                hidden_size: hidden,
                intermediate_size: inter,
                num_hidden_layers: num_layers,
                num_attention_heads: n_q,
                num_key_value_heads: n_kv,
                head_dim: hd,
                rope_theta: 10_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab,
                unpadded_vocab_size: unpadded,
                block_size,
                target_layer_ids: vec![1, 2],
                markov_rank: rank,
                sliding_window: 32,
                sliding_window_pattern: vec![true, false],
                final_logit_softcapping: 30.0,
                max_position_embeddings: 128,
            },
            layers,
            output_norm: det_f32(&[hidden as i64], 0.05, 1.0),
            mask_embd: det_bf16(&[1, hidden as i64], 0.2, 0.0),
            fuse_alpha: vec![vec![0.6, 0.4], vec![0.3, 0.7], vec![0.5, 0.5]],
            markov_head,
            rope: RoPE::new(hd as i32, Some(false), Some(10_000.0), Some(1.0)),
        };

        // Seed 3 distinct lane contexts (lengths 4, 7, 5).
        let mut ctxs = Vec::new();
        for len in [4usize, 7, 5] {
            let mut ctx = Inkling2DsparkContext::new(num_layers);
            let t0 = det_bf16(&[len as i64, hidden as i64], 0.4, 0.0);
            let t1 = det_bf16(&[len as i64, hidden as i64], 0.4, 0.0);
            ctx.append_taps(&draft, &[t0, t1], len).unwrap();
            ctx.eval_state().unwrap();
            ctxs.push(ctx);
        }

        let params_topk0 =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.85),
                top_k: Some(0),
                top_p: Some(1.0),
                ..Default::default()
            });
        let params_sparse =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.75),
                top_k: Some(8),
                top_p: Some(0.95),
                ..Default::default()
            });
        let params_greedy =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                ..Default::default()
            });

        // 1. Single-lane `top_k = 0` must stay completely lazy on GPU (0 mid-loop syncs!).
        let syncs_before =
            mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        let mut rng_solo = StdRng::seed_from_u64(0x1111_2222);
        let solo_prop = ctxs[0]
            .propose_block(
                &draft,
                &target_embed,
                &target_embed_norm,
                &target_lm_head,
                5,
                7,
                &params_topk0,
                &mut rng_solo,
            )
            .unwrap();
        let syncs_after =
            mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            syncs_before, syncs_after,
            "propose_block must not synchronize"
        );
        assert!(
            solo_prop.draft_ids.is_empty(),
            "top_k=0 propose_block must defer host ID readback"
        );
        let solo_dev_ids = solo_prop
            .device_draft_ids
            .as_ref()
            .expect("top_k=0 must return device_draft_ids");
        assert!(
            !solo_dev_ids.is_available(),
            "top_k=0 device_draft_ids must remain lazy (0 mid-loop eval syncs!)"
        );
        assert_eq!(solo_prop.draft_dists.len(), 7);
        assert!(solo_prop.device_draft_sparse.is_none());

        // 2. Batched multi-lane non-greedy (DenseSampled + DeviceSparse + Greedy) with ragged depths
        //    must keep 0 mid-loop syncs, preserve exact per-lane RNG draw order, and match
        //    sequential `propose_block` tokens & probabilities!
        let mut rng_b0 = StdRng::seed_from_u64(0xAAAA_0001);
        let mut rng_b1 = StdRng::seed_from_u64(0xBBBB_0002);
        let mut rng_b2 = StdRng::seed_from_u64(0xCCCC_0003);
        let mut rng_s0 = StdRng::seed_from_u64(0xAAAA_0001);
        let mut rng_s1 = StdRng::seed_from_u64(0xBBBB_0002);
        let mut rng_s2 = StdRng::seed_from_u64(0xCCCC_0003);

        let lanes = [
            BatchedDsparkLane {
                ctx: &ctxs[0],
                anchor_id: 5,
                max_drafts: 5,
                params: &params_topk0,
            },
            BatchedDsparkLane {
                ctx: &ctxs[1],
                anchor_id: 12,
                max_drafts: 7,
                params: &params_sparse,
            },
            BatchedDsparkLane {
                ctx: &ctxs[2],
                anchor_id: 19,
                max_drafts: 4,
                params: &params_greedy,
            },
        ];
        let mut batched_rngs: [&mut dyn rand::Rng; 3] = [&mut rng_b0, &mut rng_b1, &mut rng_b2];
        let mut batched_props = draft
            .propose_blocks_batched(
                &target_embed,
                &target_embed_norm,
                &target_lm_head,
                &lanes,
                &mut batched_rngs,
            )
            .unwrap();
        assert_eq!(batched_props.len(), 3);
        for (i, prop) in batched_props.iter().enumerate() {
            let dev = prop
                .device_draft_ids
                .as_ref()
                .expect("batched lane must return device_draft_ids");
            assert!(
                !dev.is_available(),
                "batched lane {i} must stay lazy (0 mid-loop syncs!)"
            );
        }

        let mut seq_rngs: [&mut dyn rand::Rng; 3] = [&mut rng_s0, &mut rng_s1, &mut rng_s2];
        let mut seq_props = Vec::with_capacity(3);
        for (lane, rng) in lanes.iter().zip(seq_rngs.iter_mut()) {
            seq_props.push(
                lane.ctx
                    .propose_block(
                        &draft,
                        &target_embed,
                        &target_embed_norm,
                        &target_lm_head,
                        lane.anchor_id,
                        lane.max_drafts,
                        lane.params,
                        *rng,
                    )
                    .unwrap(),
            );
        }

        // Exact RNG draw count & order preserved per lane!
        assert_eq!(rng_b0.random::<u64>(), rng_s0.random::<u64>());
        assert_eq!(rng_b1.random::<u64>(), rng_s1.random::<u64>());
        assert_eq!(rng_b2.random::<u64>(), rng_s2.random::<u64>());

        // Materialize and verify exact token & distribution parity across all 3 lanes!
        for (i, (bp, sp)) in batched_props
            .iter_mut()
            .zip(seq_props.iter_mut())
            .enumerate()
        {
            bp.materialize_draft_ids_only().unwrap();
            sp.materialize_draft_ids_only().unwrap();
            assert_eq!(
                bp.draft_ids, sp.draft_ids,
                "lane {i} batched draft_ids must match sequential reference"
            );
            assert_eq!(bp.draft_dists.len(), sp.draft_dists.len());
            for (step, (bd, sd)) in bp.draft_dists.iter().zip(&sp.draft_dists).enumerate() {
                let bv = bd.to_float32().unwrap();
                let sv = sd.to_float32().unwrap();
                let max_diff = bv
                    .iter()
                    .zip(sv.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "lane {i} step {step} dense dist max_diff={max_diff}"
                );
            }
            match (&bp.device_draft_sparse, &sp.device_draft_sparse) {
                (Some(bs), Some(ss)) => {
                    assert_eq!(bs.vocab_size, ss.vocab_size);
                    assert_eq!(
                        bs.ids.to_int32().unwrap().as_ref(),
                        ss.ids.to_int32().unwrap().as_ref(),
                        "lane {i} sparse ids mismatch"
                    );
                    let bpv = bs.probs.to_float32().unwrap();
                    let spv = ss.probs.to_float32().unwrap();
                    let max_diff = bpv
                        .iter()
                        .zip(spv.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(max_diff < 1e-4, "lane {i} sparse probs max_diff={max_diff}");
                }
                (None, None) => {}
                _ => panic!("lane {i} sparse presence mismatch"),
            }
        }

        // 3. Multi-lane 2D batched `DenseSampled` with identical `SamplingConfig` (covering
        //    both no-filter `top_p=1.0` and filtered `top_p=0.9, min_p=0.05`) + `DeviceSparse`
        //    out-of-bounds guard (`top_k >= unpadded_vocab`) must stay lazy and match solo!
        let params_dense_filtered =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.8),
                top_k: Some(0),
                top_p: Some(0.9),
                min_p: Some(0.05),
                ..Default::default()
            });
        let params_sparse_wide =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.75),
                top_k: Some(64), // > unpadded_vocab (60): must guard argpartition cleanly!
                top_p: Some(0.95),
                ..Default::default()
            });

        for (label, shared_params) in [
            ("dense_unfiltered_2d", &params_topk0),
            ("dense_filtered_2d", &params_dense_filtered),
        ] {
            let mut rb0 = StdRng::seed_from_u64(0x1111_0001);
            let mut rb1 = StdRng::seed_from_u64(0x2222_0002);
            let mut rb2 = StdRng::seed_from_u64(0x3333_0003);
            let mut rs0 = StdRng::seed_from_u64(0x1111_0001);
            let mut rs1 = StdRng::seed_from_u64(0x2222_0002);
            let mut rs2 = StdRng::seed_from_u64(0x3333_0003);

            let dense_lanes = [
                BatchedDsparkLane {
                    ctx: &ctxs[0],
                    anchor_id: 5,
                    max_drafts: 6,
                    params: shared_params,
                },
                BatchedDsparkLane {
                    ctx: &ctxs[1],
                    anchor_id: 12,
                    max_drafts: 4,
                    params: shared_params,
                },
                BatchedDsparkLane {
                    ctx: &ctxs[2],
                    anchor_id: 19,
                    max_drafts: 5,
                    params: &params_sparse_wide,
                },
            ];
            let mut b_rngs: [&mut dyn rand::Rng; 3] = [&mut rb0, &mut rb1, &mut rb2];
            let mut b_props = draft
                .propose_blocks_batched(
                    &target_embed,
                    &target_embed_norm,
                    &target_lm_head,
                    &dense_lanes,
                    &mut b_rngs,
                )
                .unwrap();
            for (i, prop) in b_props.iter().enumerate() {
                assert!(
                    !prop.device_draft_ids.as_ref().unwrap().is_available(),
                    "{label} lane {i} must remain lazy"
                );
            }
            let mut s_rngs: [&mut dyn rand::Rng; 3] = [&mut rs0, &mut rs1, &mut rs2];
            let mut s_props = Vec::with_capacity(3);
            for (lane, rng) in dense_lanes.iter().zip(s_rngs.iter_mut()) {
                s_props.push(
                    lane.ctx
                        .propose_block(
                            &draft,
                            &target_embed,
                            &target_embed_norm,
                            &target_lm_head,
                            lane.anchor_id,
                            lane.max_drafts,
                            lane.params,
                            *rng,
                        )
                        .unwrap(),
                );
            }
            assert_eq!(rb0.random::<u64>(), rs0.random::<u64>());
            assert_eq!(rb1.random::<u64>(), rs1.random::<u64>());
            assert_eq!(rb2.random::<u64>(), rs2.random::<u64>());
            for (i, (bp, sp)) in b_props.iter_mut().zip(s_props.iter_mut()).enumerate() {
                bp.materialize_draft_ids_only().unwrap();
                sp.materialize_draft_ids_only().unwrap();
                assert_eq!(bp.draft_ids, sp.draft_ids, "{label} lane {i} draft_ids");
                for (step, (bd, sd)) in bp.draft_dists.iter().zip(&sp.draft_dists).enumerate() {
                    let bv = bd.to_float32().unwrap();
                    let sv = sd.to_float32().unwrap();
                    let max_diff = bv
                        .iter()
                        .zip(sv.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_diff < 1e-4,
                        "{label} lane {i} step {step} dense dist max_diff={max_diff}"
                    );
                }
                if let (Some(bs), Some(ss)) = (&bp.device_draft_sparse, &sp.device_draft_sparse) {
                    assert_eq!(bs.ids.shape_at(1).unwrap(), unpadded as i64);
                    assert_eq!(
                        bs.ids.to_int32().unwrap().as_ref(),
                        ss.ids.to_int32().unwrap().as_ref(),
                        "{label} lane {i} wide sparse ids"
                    );
                }
            }
        }
    }
}
