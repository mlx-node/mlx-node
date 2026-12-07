use std::collections::HashMap;
use std::ffi::CString;

use mlx_core::array::{DType, MxArray};
use mlx_core::convert_gemma_import::test_hooks::{
    import_gemma_prequantized, top_level_quant_metadata, validate_e2b_qat_schedule,
    verify_override_coverage,
};
use serde_json::json;

#[test]
fn validate_e2b_qat_schedule_accepts_e2b() {
    // The exact E2B mobile-transformers language module_quant_configs.
    let config = serde_json::json!({
        "quantization_config": {
            "quant_method": "gemma",
            "module_quant_configs": {
                "^lm_head$": { "num_bits": 2 },
                "language_model\\.embed_tokens$": { "num_bits": 2 },
                "language_model\\.embed_tokens_per_layer$": { "num_bits": 4 },
                "language_model\\.layers\\.(\\d|1[0-4])\\.mlp\\.": { "num_bits": 4 },
                "language_model\\.layers\\.\\d+\\.mlp\\.": { "num_bits": 2 },
                "language_model\\.layers\\.\\d+\\.self_attn\\.": { "num_bits": 4 },
                "language_model\\.layers\\.\\d+\\.per_layer_input_gate$": { "num_bits": 8 },
                "vision_tower": { "num_bits": 8 }
            }
        }
    });
    assert!(validate_e2b_qat_schedule(&config).is_ok());
}

#[test]
fn validate_e2b_qat_schedule_rejects_wrong_mlp_boundary() {
    // E4B-like: a different MLP 4-bit boundary (\d|1[0-9]) means the E2B
    // (\d|1[0-4]) key is absent, so the importer's hardcoded `layer <= 14`
    // schedule would be wrong. Must be rejected, not silently mis-repacked.
    let config = serde_json::json!({
        "quantization_config": {
            "quant_method": "gemma",
            "module_quant_configs": {
                "^lm_head$": { "num_bits": 2 },
                "language_model\\.embed_tokens$": { "num_bits": 2 },
                "language_model\\.embed_tokens_per_layer$": { "num_bits": 4 },
                "language_model\\.layers\\.(\\d|1[0-9])\\.mlp\\.": { "num_bits": 4 },
                "language_model\\.layers\\.\\d+\\.mlp\\.": { "num_bits": 2 },
                "language_model\\.layers\\.\\d+\\.self_attn\\.": { "num_bits": 4 }
            }
        }
    });
    assert!(validate_e2b_qat_schedule(&config).is_err());
}

#[test]
fn validate_e2b_qat_schedule_rejects_wrong_bits() {
    // Right keys, wrong bit width (lm_head 4-bit instead of 2-bit).
    let config = serde_json::json!({
        "quantization_config": {
            "quant_method": "gemma",
            "module_quant_configs": {
                "^lm_head$": { "num_bits": 4 },
                "language_model\\.embed_tokens$": { "num_bits": 2 },
                "language_model\\.embed_tokens_per_layer$": { "num_bits": 4 },
                "language_model\\.layers\\.(\\d|1[0-4])\\.mlp\\.": { "num_bits": 4 },
                "language_model\\.layers\\.\\d+\\.mlp\\.": { "num_bits": 2 },
                "language_model\\.layers\\.\\d+\\.self_attn\\.": { "num_bits": 4 }
            }
        }
    });
    assert!(validate_e2b_qat_schedule(&config).is_err());
}

#[test]
fn validate_e2b_qat_schedule_rejects_missing_map() {
    let config = serde_json::json!({ "quantization_config": { "quant_method": "gemma" } });
    assert!(validate_e2b_qat_schedule(&config).is_err());
}

/// Byte-pack a row of `q_signed` the way Google does (low bits first).
fn google_byte_pack(q_signed: &[i32], bits: u32) -> Vec<u8> {
    let values_per_byte = 8 / bits as usize;
    let offset = 1i32 << (bits - 1);
    let mask = (1u32 << bits) - 1;
    assert_eq!(q_signed.len() % values_per_byte, 0);
    let mut out = Vec::with_capacity(q_signed.len() / values_per_byte);
    for chunk in q_signed.chunks(values_per_byte) {
        let mut byte = 0u8;
        for (slot, &q) in chunk.iter().enumerate() {
            let raw = ((q + offset) as u32) & mask;
            byte |= (raw as u8) << (slot * bits as usize);
        }
        out.push(byte);
    }
    out
}

fn packed_u8_array(
    q_signed: &[i32],
    out_features: usize,
    in_features: usize,
    bits: u32,
) -> MxArray {
    let mut packed = Vec::new();
    for o in 0..out_features {
        packed.extend(google_byte_pack(
            &q_signed[o * in_features..(o + 1) * in_features],
            bits,
        ));
    }
    let bytes_per_row = in_features / (8 / bits as usize);
    MxArray::from_uint8(&packed, &[out_features as i64, bytes_per_row as i64]).unwrap()
}

fn f32_array(data: &[f32], shape: &[i64]) -> MxArray {
    MxArray::from_float32(data, shape).unwrap()
}

/// Dequantize an MLX affine triplet via the FFI → flat f32.
fn affine_dequant(
    weight: &MxArray,
    scales: &MxArray,
    biases: &MxArray,
    bits: u32,
    group_size: usize,
) -> Vec<f32> {
    let mode = CString::new("affine").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            group_size as i32,
            bits as i32,
            -1,
            mode.as_ptr(),
        )
    };
    assert!(!handle.is_null());
    let d = MxArray::from_handle(handle, "dequant").unwrap();
    d.eval();
    d.to_float32().unwrap().to_vec()
}

/// Build a deterministic q_signed grid in `[-2^(b-1), 2^(b-1)-1]`.
fn make_q(out_features: usize, in_features: usize, bits: u32) -> Vec<i32> {
    let lo = 1i32 << (bits - 1);
    let modulo = 1i32 << bits;
    let mut q = vec![0i32; out_features * in_features];
    for o in 0..out_features {
        for c in 0..in_features {
            q[o * in_features + c] = ((o * 7 + c * 5) as i32 % modulo) - lo;
        }
    }
    q
}

fn per_row_scales(out_features: usize, base: f32) -> Vec<f32> {
    (0..out_features).map(|o| base * (o as f32 + 1.0)).collect()
}

#[test]
fn test_4bit_linear_routing() {
    let (out_f, in_f, bits) = (4usize, 128usize, 4u32);
    let q = make_q(out_f, in_f, bits);
    let scales = per_row_scales(out_f, 0.001);
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
        packed_u8_array(&q, out_f, in_f, bits),
    );
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );

    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();

    let base = "language_model.model.layers.0.self_attn.q_proj";
    let w = out.get(&format!("{base}.weight")).unwrap();
    let s = out.get(&format!("{base}.scales")).unwrap();
    let b = out.get(&format!("{base}.biases")).unwrap();
    assert_eq!(w.dtype().unwrap(), DType::Uint32);
    assert_eq!(s.dtype().unwrap(), DType::Float32);
    assert_eq!(b.dtype().unwrap(), DType::Float32);

    let deq = affine_dequant(w, s, b, bits, 128);
    for o in 0..out_f {
        for c in 0..in_f {
            let expected = q[o * in_f + c] as f32 * scales[o];
            assert!((deq[o * in_f + c] - expected).abs() < 1e-6);
        }
    }
    // override keyed by post-sanitize prefix (bare module tail).
    let route = ov.get("layers.0.self_attn.q_proj").unwrap();
    assert_eq!(route["bits"], 4);
    assert_eq!(route["group_size"], 128);
    assert_eq!(route["mode"], "affine");
}

#[test]
fn test_2bit_linear_routing() {
    // mlp.down on layer 20 → 2-bit.
    let (out_f, in_f, bits) = (4usize, 256usize, 2u32);
    let q = make_q(out_f, in_f, bits);
    let scales = per_row_scales(out_f, 0.01);
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.20.mlp.down_proj.weight".to_string(),
        packed_u8_array(&q, out_f, in_f, bits),
    );
    raw.insert(
        "model.language_model.layers.20.mlp.down_proj.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );

    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let base = "language_model.model.layers.20.mlp.down_proj";
    let w = out.get(&format!("{base}.weight")).unwrap();
    let s = out.get(&format!("{base}.scales")).unwrap();
    let b = out.get(&format!("{base}.biases")).unwrap();
    let deq = affine_dequant(w, s, b, bits, 128);
    for o in 0..out_f {
        for c in 0..in_f {
            let expected = q[o * in_f + c] as f32 * scales[o];
            assert!((deq[o * in_f + c] - expected).abs() < 1e-6);
        }
    }
    assert_eq!(ov["layers.20.mlp.down_proj"]["bits"], 2);
}

#[test]
fn test_mlp_layer_schedule_4bit_below_15() {
    // mlp on layer 14 must be 4-bit (boundary).
    let (out_f, in_f, bits) = (2usize, 128usize, 4u32);
    let q = make_q(out_f, in_f, bits);
    let scales = per_row_scales(out_f, 0.002);
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.14.mlp.up_proj.weight".to_string(),
        packed_u8_array(&q, out_f, in_f, bits),
    );
    raw.insert(
        "model.language_model.layers.14.mlp.up_proj.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );
    let (_out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    assert_eq!(ov["layers.14.mlp.up_proj"]["bits"], 4);
}

#[test]
fn test_lm_head_top_level_namespace() {
    // lm_head is TOP-LEVEL in the source (no `model.` prefix); 2-bit.
    let (out_f, in_f, bits) = (4usize, 128usize, 2u32);
    let q = make_q(out_f, in_f, bits);
    let scales = per_row_scales(out_f, 0.003);
    let mut raw = HashMap::new();
    raw.insert(
        "lm_head.weight".to_string(),
        packed_u8_array(&q, out_f, in_f, bits),
    );
    raw.insert(
        "lm_head.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    // lm_head stays under language_model.model.* (matches sanitize catch-all).
    assert!(out.contains_key("language_model.model.lm_head.weight"));
    assert!(out.contains_key("language_model.model.lm_head.scales"));
    assert!(out.contains_key("language_model.model.lm_head.biases"));
    assert_eq!(ov["lm_head"]["bits"], 2);
}

#[test]
fn test_embed_tokens_per_row() {
    let (vocab, dim, bits) = (6usize, 128usize, 2u32);
    let q = make_q(vocab, dim, bits);
    let scales = per_row_scales(vocab, 0.004);
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.embed_tokens.embedding_quantized".to_string(),
        packed_u8_array(&q, vocab, dim, bits),
    );
    raw.insert(
        "model.language_model.embed_tokens.embedding_scale".to_string(),
        f32_array(&scales, &[vocab as i64, 1]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let base = "language_model.model.embed_tokens";
    let w = out.get(&format!("{base}.weight")).unwrap();
    let s = out.get(&format!("{base}.scales")).unwrap();
    let b = out.get(&format!("{base}.biases")).unwrap();
    let deq = affine_dequant(w, s, b, bits, 128);
    for o in 0..vocab {
        for c in 0..dim {
            let expected = q[o * dim + c] as f32 * scales[o];
            assert!((deq[o * dim + c] - expected).abs() < 1e-6);
        }
    }
    assert_eq!(ov["embed_tokens"]["bits"], 2);
    assert_eq!(ov["embed_tokens"]["group_size"], 128);
}

#[test]
fn test_embed_tokens_per_layer_g128_different_block_scales() {
    // PLE: in_features = 512 → 2 source 256-blocks → 4 g128 sub-groups.
    let (vocab, in_features, bits) = (3usize, 512usize, 4u32);
    let num_src_groups = in_features / 256; // 2
    let q = make_q(vocab, in_features, bits);
    // DIFFERENT scale per 256-block.
    let mut group_scale = vec![0f32; vocab * num_src_groups];
    for o in 0..vocab {
        group_scale[o * num_src_groups] = 0.002 * (o as f32 + 1.0);
        group_scale[o * num_src_groups + 1] = 0.05 * (o as f32 + 1.0);
    }
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.embed_tokens_per_layer.embedding_quantized".to_string(),
        packed_u8_array(&q, vocab, in_features, bits),
    );
    raw.insert(
        "model.language_model.embed_tokens_per_layer.embedding_scale".to_string(),
        f32_array(&group_scale, &[vocab as i64, num_src_groups as i64]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let base = "language_model.model.embed_tokens_per_layer";
    let w = out.get(&format!("{base}.weight")).unwrap();
    let s = out.get(&format!("{base}.scales")).unwrap();
    let b = out.get(&format!("{base}.biases")).unwrap();
    // scales must have 4 groups per row, with block-correct placement.
    let s_vec = s.to_float32().unwrap().to_vec();
    for o in 0..vocab {
        assert_eq!(s_vec[o * 4], group_scale[o * num_src_groups]);
        assert_eq!(s_vec[o * 4 + 1], group_scale[o * num_src_groups]);
        assert_eq!(s_vec[o * 4 + 2], group_scale[o * num_src_groups + 1]);
        assert_eq!(s_vec[o * 4 + 3], group_scale[o * num_src_groups + 1]);
    }
    let deq = affine_dequant(w, s, b, bits, 128);
    for o in 0..vocab {
        for c in 0..in_features {
            let src_g = c / 256;
            let expected = q[o * in_features + c] as f32 * group_scale[o * num_src_groups + src_g];
            assert!(
                (deq[o * in_features + c] - expected).abs() < 1e-6,
                "PLE mismatch [{o},{c}]"
            );
        }
    }
    assert_eq!(ov["embed_tokens_per_layer"]["bits"], 4);
    assert_eq!(ov["embed_tokens_per_layer"]["group_size"], 128);
}

#[test]
fn test_i8_gate_dequant_to_bf16() {
    // per_layer_input_gate: I8 8-bit → bf16 `.weight`, no scales/biases/override.
    let (out_f, in_f) = (4usize, 16usize);
    let mut q = vec![0i8; out_f * in_f];
    for o in 0..out_f {
        for c in 0..in_f {
            q[o * in_f + c] = ((o * 3 + c) as i32 % 256 - 128) as i8;
        }
    }
    let scales = per_row_scales(out_f, 0.01);
    let w = MxArray::from_int8(&q, &[out_f as i64, in_f as i64]).unwrap();
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.0.per_layer_input_gate.weight".to_string(),
        w,
    );
    raw.insert(
        "model.language_model.layers.0.per_layer_input_gate.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let base = "language_model.model.layers.0.per_layer_input_gate";
    let wt = out.get(&format!("{base}.weight")).unwrap();
    assert_eq!(wt.dtype().unwrap(), DType::BFloat16);
    assert!(!out.contains_key(&format!("{base}.scales")));
    assert!(!out.contains_key(&format!("{base}.biases")));
    assert!(ov.is_empty(), "I8 dequant must emit no override");
    // Value parity within bf16 tolerance.
    let got = wt
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    for o in 0..out_f {
        for c in 0..in_f {
            let expected = q[o * in_f + c] as f32 * scales[o];
            let tol = expected.abs() * 0.01 + 1e-3;
            assert!(
                (got[o * in_f + c] - expected).abs() <= tol,
                "i8 dequant [{o},{c}] got {} expected {expected}",
                got[o * in_f + c]
            );
        }
    }
}

#[test]
fn test_vision_tower_i8_keeps_linear_infix() {
    // Vision linears are I8 and keep their `.linear.weight` key (loader renames)
    // and the bare vision_tower.* prefix (NOT under language_model).
    let (out_f, in_f) = (3usize, 8usize);
    let mut q = vec![0i8; out_f * in_f];
    for (i, v) in q.iter_mut().enumerate() {
        *v = (i as i32 % 50 - 25) as i8;
    }
    let scales = per_row_scales(out_f, 0.02);
    let w = MxArray::from_int8(&q, &[out_f as i64, in_f as i64]).unwrap();
    let mut raw = HashMap::new();
    raw.insert(
        "model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight".to_string(),
        w,
    );
    raw.insert(
        "model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let key = "vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight";
    let wt = out
        .get(key)
        .expect("vision linear key preserves .linear infix + bare prefix");
    assert_eq!(wt.dtype().unwrap(), DType::BFloat16);
    assert!(ov.is_empty());
    // not under language_model.model.*
    assert!(
        !out.keys()
            .any(|k| k.contains("language_model.model.vision_tower"))
    );
}

#[test]
fn test_dropped_and_skipped_tensors_absent() {
    let mut raw = HashMap::new();
    // Dropped: activation/cache scales.
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.input_activation_scale".to_string(),
        f32_array(&[1.0], &[1]),
    );
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.output_activation_scale".to_string(),
        f32_array(&[1.0], &[1]),
    );
    raw.insert(
        "model.language_model.layers.0.self_attn.k_cache_scale".to_string(),
        f32_array(&[1.0], &[1]),
    );
    raw.insert(
        "model.language_model.layers.0.self_attn.v_cache_scale".to_string(),
        f32_array(&[1.0], &[1]),
    );
    // Skipped: audio, per_dim_scale, relative_k_proj, rotary_emb.
    raw.insert(
        "model.audio_tower.layers.0.self_attn.q_proj.linear.weight".to_string(),
        MxArray::from_int8(&[1i8, 2, 3, 4], &[2, 2]).unwrap(),
    );
    raw.insert(
        "model.audio_tower.layers.0.self_attn.per_dim_scale".to_string(),
        f32_array(&[1.0, 2.0], &[2]),
    );
    raw.insert(
        "model.audio_tower.layers.0.self_attn.relative_k_proj.weight".to_string(),
        f32_array(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
    );
    raw.insert(
        "model.language_model.rotary_emb.inv_freq".to_string(),
        f32_array(&[1.0, 2.0], &[2]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    assert!(
        out.is_empty(),
        "all inputs were dropped/skipped, got {:?}",
        out.keys().collect::<Vec<_>>()
    );
    assert!(ov.is_empty());
}

#[test]
fn test_float_passthrough_casts_to_target() {
    // A bf16/f32 norm `.weight` flows through and is cast to target dtype.
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.0.input_layernorm.weight".to_string(),
        f32_array(&[1.0, 2.0, 3.0], &[3]),
    );
    raw.insert(
        "model.language_model.layers.0.layer_scalar".to_string(),
        f32_array(&[0.5], &[1]),
    );
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let norm = out
        .get("language_model.model.layers.0.input_layernorm.weight")
        .unwrap();
    assert_eq!(norm.dtype().unwrap(), DType::BFloat16);
    assert!(out.contains_key("language_model.model.layers.0.layer_scalar"));
    assert!(ov.is_empty());
}

// Optional end-to-end spot-check on the real checkpoint (gated on presence):
// run `import_gemma_prequantized` over a single real q_proj module and assert
// the emitted affine triplet dequantizes to the Task-1 golden row.
const CKPT: &str =
    "/Users/brooklyn/.mlx-node/models/gemma-4-e2b-it-qat-mobile-transformers/model.safetensors";

fn read_real_tensor(path: &str, name: &str) -> Option<(String, Vec<usize>, Vec<u8>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);
    let mut hdr = vec![0u8; header_len as usize];
    f.seek(SeekFrom::Start(8)).ok()?;
    f.read_exact(&mut hdr).ok()?;
    let json: serde_json::Value = serde_json::from_slice(&hdr).ok()?;
    let v = json.get(name)?;
    let dtype = v["dtype"].as_str()?.to_string();
    let shape: Vec<usize> = v["shape"]
        .as_array()?
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let offs = v["data_offsets"].as_array()?;
    let begin = offs[0].as_u64()?;
    let end = offs[1].as_u64()?;
    let data_base = 8 + header_len;
    f.seek(SeekFrom::Start(data_base + begin)).ok()?;
    let mut buf = vec![0u8; (end - begin) as usize];
    f.read_exact(&mut buf).ok()?;
    Some((dtype, shape, buf))
}

#[test]
#[allow(clippy::excessive_precision)]
fn test_real_checkpoint_q_proj_end_to_end() {
    if !std::path::Path::new(CKPT).exists() {
        eprintln!("SKIP test_real_checkpoint_q_proj_end_to_end: checkpoint absent");
        return;
    }
    let w_name = "model.language_model.layers.0.self_attn.q_proj.weight";
    let s_name = "model.language_model.layers.0.self_attn.q_proj.weight_scale";
    let (w_dtype, w_shape, w_bytes) = read_real_tensor(CKPT, w_name).unwrap();
    let (s_dtype, s_shape, s_bytes) = read_real_tensor(CKPT, s_name).unwrap();
    assert_eq!(w_dtype, "U8");
    assert_eq!(s_dtype, "F32");

    let weight = MxArray::from_uint8(&w_bytes, &[w_shape[0] as i64, w_shape[1] as i64]).unwrap();
    let scales_f32: Vec<f32> = s_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let scale = MxArray::from_float32(&scales_f32, &[s_shape[0] as i64, 1]).unwrap();

    let mut raw = HashMap::new();
    raw.insert(w_name.to_string(), weight);
    raw.insert(s_name.to_string(), scale);
    let (out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();

    let base = "language_model.model.layers.0.self_attn.q_proj";
    let w = out.get(&format!("{base}.weight")).unwrap();
    let s = out.get(&format!("{base}.scales")).unwrap();
    let b = out.get(&format!("{base}.biases")).unwrap();
    assert_eq!(ov["layers.0.self_attn.q_proj"]["bits"], 4);

    let deq = affine_dequant(w, s, b, 4, 128);
    let in_f = w_shape[1] * 2; // 4-bit → 2 vals/byte
    // Row-0 golden (first 16 vals), copied from the Task-1 numpy golden.
    let golden_row0: [f32; 16] = [
        -1.94451609e-03,
        1.36116126e-02,
        1.94451609e-03,
        3.88903217e-03,
        7.77806435e-03,
        -3.88903217e-03,
        5.83354826e-03,
        -1.94451609e-03,
        -1.94451609e-03,
        0.0,
        -5.83354826e-03,
        -1.94451609e-03,
        5.83354826e-03,
        3.88903217e-03,
        -1.16670965e-02,
        0.0,
    ];
    for (i, &g) in golden_row0.iter().enumerate() {
        assert!(
            (deq[i] - g).abs() < 1e-6,
            "real q_proj row0 dequant[{i}] = {} != golden {g}",
            deq[i]
        );
    }
    let _ = in_f;
}

#[test]
fn test_key_namespace_full_prefix_stripped() {
    // Feed the longest HF wrapper prefix and assert the canonical output key.
    let (out_f, in_f, bits) = (2usize, 128usize, 4u32);
    let q = make_q(out_f, in_f, bits);
    let scales = per_row_scales(out_f, 0.001);
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
        packed_u8_array(&q, out_f, in_f, bits),
    );
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight_scale".to_string(),
        f32_array(&scales, &[out_f as i64, 1]),
    );
    let (out, _ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    assert!(out.contains_key("language_model.model.layers.0.self_attn.q_proj.weight"));
}

#[test]
fn top_level_metadata_uniform_gs_mode_modal_bits() {
    // Mixed 2/4-bit overrides at uniform group 128 / affine → the top
    // level records the modal bit-width (4: two modules vs one).
    let mut ov = HashMap::new();
    ov.insert(
        "layers.0.self_attn.q_proj".to_string(),
        json!({ "bits": 4, "group_size": 128, "mode": "affine" }),
    );
    ov.insert(
        "layers.0.self_attn.k_proj".to_string(),
        json!({ "bits": 4, "group_size": 128, "mode": "affine" }),
    );
    ov.insert(
        "layers.20.mlp.down_proj".to_string(),
        json!({ "bits": 2, "group_size": 128, "mode": "affine" }),
    );
    let (bits, group_size, mode) = top_level_quant_metadata(&ov).unwrap();
    assert_eq!(bits, 4);
    assert_eq!(group_size, 128);
    assert_eq!(mode, "affine");
}

#[test]
fn top_level_metadata_bits_tie_breaks_wider() {
    let mut ov = HashMap::new();
    ov.insert(
        "lm_head".to_string(),
        json!({ "bits": 2, "group_size": 128, "mode": "affine" }),
    );
    ov.insert(
        "layers.0.self_attn.q_proj".to_string(),
        json!({ "bits": 4, "group_size": 128, "mode": "affine" }),
    );
    let (bits, _, _) = top_level_quant_metadata(&ov).unwrap();
    assert_eq!(bits, 4, "a 2/4 tie must break toward the wider width");
}

#[test]
fn top_level_metadata_rejects_empty_overrides() {
    let err = top_level_quant_metadata(&HashMap::new())
        .expect_err("no quantized modules → no honest top-level block");
    assert!(err.to_string().contains("no quantized modules"));
}

#[test]
fn top_level_metadata_rejects_mixed_group_size() {
    let mut ov = HashMap::new();
    ov.insert(
        "layers.0.self_attn.q_proj".to_string(),
        json!({ "bits": 4, "group_size": 128, "mode": "affine" }),
    );
    ov.insert(
        "embed_tokens_per_layer".to_string(),
        json!({ "bits": 4, "group_size": 64, "mode": "affine" }),
    );
    let err = top_level_quant_metadata(&ov)
        .expect_err("mixed group sizes have no honest top-level value");
    assert!(err.to_string().contains("mix group sizes"));
}

#[test]
fn top_level_metadata_rejects_mixed_mode() {
    let mut ov = HashMap::new();
    ov.insert(
        "layers.0.self_attn.q_proj".to_string(),
        json!({ "bits": 4, "group_size": 128, "mode": "affine" }),
    );
    ov.insert(
        "lm_head".to_string(),
        json!({ "bits": 8, "group_size": 128, "mode": "mxfp8" }),
    );
    let err =
        top_level_quant_metadata(&ov).expect_err("mixed modes have no honest top-level value");
    assert!(err.to_string().contains("mix modes"));
}

#[test]
fn override_coverage_rejects_scales_without_override() {
    // A `.scales`-bearing output tensor with no per-layer override would
    // make external loaders fall back to the top-level default — the
    // guard must fail the conversion instead.
    let mut weights = HashMap::new();
    weights.insert(
        "language_model.model.layers.0.self_attn.q_proj.scales".to_string(),
        f32_array(&[0.5], &[1, 1]),
    );
    let err = verify_override_coverage(&weights, &HashMap::new())
        .expect_err("a .scales tensor without an override must fail the import");
    assert!(
        err.to_string()
            .contains("language_model.model.layers.0.self_attn.q_proj.scales"),
        "error must name the uncovered tensor: {err}"
    );
}

#[test]
fn override_coverage_accepts_matching_override_and_dense_weights() {
    let mut weights = HashMap::new();
    weights.insert(
        "language_model.model.layers.0.self_attn.q_proj.scales".to_string(),
        f32_array(&[0.5], &[1, 1]),
    );
    // Dense (I8-dequant style) weights without `.scales` need no override.
    weights.insert(
        "language_model.model.layers.0.per_layer_input_gate.weight".to_string(),
        f32_array(&[1.0], &[1, 1]),
    );
    // Overrides are keyed by the pre-namespace (stripped) module prefix.
    let mut overrides = HashMap::new();
    overrides.insert(
        "layers.0.self_attn.q_proj".to_string(),
        json!({ "bits": 4, "group_size": 128, "mode": "affine" }),
    );
    verify_override_coverage(&weights, &overrides)
        .expect("covered .scales + dense weights must pass");
}

#[test]
fn top_level_metadata_from_real_import() {
    // End-to-end over an actual import: a 4-bit q_proj + a 2-bit
    // down_proj derive (bits=4 via tie-break, 128, affine).
    let (out_f, in_f) = (4usize, 128usize);
    let mut raw = HashMap::new();
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
        packed_u8_array(&make_q(out_f, in_f, 4), out_f, in_f, 4),
    );
    raw.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight_scale".to_string(),
        f32_array(&per_row_scales(out_f, 0.001), &[out_f as i64, 1]),
    );
    raw.insert(
        "model.language_model.layers.20.mlp.down_proj.weight".to_string(),
        packed_u8_array(&make_q(out_f, in_f, 2), out_f, in_f, 2),
    );
    raw.insert(
        "model.language_model.layers.20.mlp.down_proj.weight_scale".to_string(),
        f32_array(&per_row_scales(out_f, 0.01), &[out_f as i64, 1]),
    );
    let (_out, ov) = import_gemma_prequantized(raw, &json!({}), DType::BFloat16).unwrap();
    let (bits, group_size, mode) = top_level_quant_metadata(&ov).unwrap();
    assert_eq!(bits, 4);
    assert_eq!(group_size, 128);
    assert_eq!(mode, "affine");
}
