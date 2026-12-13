//! CUDA MXFP8 dense kernel parity, pure-Rust encoder bit-exactness, fused
//! MXFP8 `lm_head` greedy argmax, and `SafeMxfp8` 2-shard safetensors loader
//! tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use mlx_core::accelerator::cuda_ops_available;
use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::hy4::{self, LmHeadWeightMode};
use mlx_core::kernels::linear::{self, Mxfp8PrefillMode};
use mlx_core::models::quantized_linear::{
    MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE, QuantizedLinear,
};
use mlx_core::models::qwen4_exp::weights::Store;
use mlx_core::quant::mxfp8_weight::{encode_bf16_rows_mxfp8, quantize_mxfp8};
use rand::{RngExt, SeedableRng};
use serde_json::{Map, json};

use crate::support::TempDir;

fn make_bf16_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> (MxArray, Vec<u8>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut bits = Vec::with_capacity(rows * cols);
    let mut raw = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        let v: f32 = (rng.random::<f32>() * 2.0 - 1.0) * scale;
        let b = half::bf16::from_f32(v).to_bits();
        bits.push(b);
        raw.extend_from_slice(&b.to_le_bytes());
    }
    let arr = MxArray::from_bfloat16(&bits, &[rows as i64, cols as i64]).unwrap();
    (arr, raw)
}

fn dequant_mxfp8_bf16(w: &MxArray, scales: &MxArray) -> MxArray {
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            w.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            DType::BFloat16 as i32,
            c"mxfp8".as_ptr(),
        )
    };
    MxArray::from_handle(handle, "mxfp8_ref_dequant").unwrap()
}

fn reference_mxfp8_matmul_bf16(x: &MxArray, w: &MxArray, scales: &MxArray) -> Vec<f32> {
    let w_bf16 = dequant_mxfp8_bf16(w, scales);
    let out = x.matmul(&w_bf16.transpose(None).unwrap()).unwrap();
    out.astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn to_f32_vec(a: &MxArray) -> Vec<f32> {
    a.astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn max_abs_and_rel_l2(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite(), "non-finite output value {g}");
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
        }
        if w.abs() > max_ref {
            max_ref = w.abs();
        }
        diff_sq += (d as f64) * (d as f64);
        ref_sq += (w as f64) * (w as f64);
    }
    let rel_l2 = if ref_sq > 0.0 {
        (diff_sq / ref_sq).sqrt() as f32
    } else {
        diff_sq.sqrt() as f32
    };
    (max_abs, max_ref, rel_l2)
}

fn bf16_ulp(mag: f32) -> f32 {
    if mag == 0.0 {
        return 1e-6;
    }
    let exp = mag.abs().log2().floor();
    2.0f32.powf(exp - 7.0)
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = Map::new();
    let mut off = 0u64;
    for &(name, dtype, shape, data) in tensors {
        let end = off + data.len() as u64;
        header.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [off, end],
            }),
        );
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
    let pad = (8 - (hdr_bytes.len() % 8)) % 8;
    hdr_bytes.resize(hdr_bytes.len() + pad, b' ');
    let hdr_len = hdr_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + off as usize);
    out.extend_from_slice(&hdr_len.to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for &(_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    fs::write(path, out).unwrap();
}

fn u32s_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn argmax_rows(logits: &[f32], rows: usize, cols: usize) -> Vec<i32> {
    (0..rows)
        .map(|r| {
            let row = &logits[r * cols..(r + 1) * cols];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i as i32
        })
        .collect()
}

#[test]
fn mxfp8_encode_bf16_rows_bit_exact_vs_quantize_mxfp8() {
    // 1. Edge cases: zeros, -0.0, BF16 subnormals, exact powers of 2, large
    //    magnitudes, and blocks whose amax / 448 underflows to byte 0.
    let mut edge_bits: Vec<u16> = Vec::new();
    // Row 0: all +0.0 (32) + all -0.0 (32) + tiny subnormals (32) + exact powers of 2 (32)
    edge_bits.extend(std::iter::repeat_n(0x0000u16, 32));
    edge_bits.extend(std::iter::repeat_n(0x8000u16, 32));
    for i in 0..32u16 {
        // BF16 subnormals (exp = 0, mant = 1..=127) -> amax/448 underflows to byte 0
        let sign = if i % 2 == 0 { 0x0000 } else { 0x8000 };
        edge_bits.push(sign | ((i % 7) + 1));
    }
    for i in 0..32i32 {
        let sign = if i % 3 == 0 { -1.0f32 } else { 1.0f32 };
        let val = sign * 2.0f32.powi((i % 13) - 6);
        edge_bits.push(half::bf16::from_f32(val).to_bits());
    }
    // Row 1: exact 448.0, large magnitudes, mixed signs, tiny non-zero with large max
    for i in 0..32usize {
        let val = match i {
            0 => 448.0,
            1 => -448.0,
            2 => 224.0,
            3 => 1e-10,
            _ => ((i as f32) - 16.0) * 13.25,
        };
        edge_bits.push(half::bf16::from_f32(val).to_bits());
    }
    for i in 0..32usize {
        let val = if i == 0 {
            1e20f32
        } else if i == 1 {
            -1e20f32
        } else {
            (i as f32) * 1e18
        };
        edge_bits.push(half::bf16::from_f32(val).to_bits());
    }
    for i in 0..64usize {
        let val = ((i as f32) - 31.5) * 0.03125;
        edge_bits.push(half::bf16::from_f32(val).to_bits());
    }

    let edge_raw: Vec<u8> = edge_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let edge_arr = MxArray::from_bfloat16(&edge_bits, &[2, 128]).unwrap();
    let (ref_w, ref_s) = quantize_mxfp8(&edge_arr, "edge_cases").unwrap();
    let (got_w, got_s) = encode_bf16_rows_mxfp8(&edge_raw, 128).unwrap();
    assert_eq!(got_w, ref_w.to_uint32().unwrap().to_vec());
    assert_eq!(got_s, ref_s.to_uint8().unwrap().to_vec());

    // 2. Large random matrix (>= 64 KiB to exercise multi-threaded scope path).
    let (rand_arr, rand_raw) = make_bf16_matrix(256, 256, 0x5150_8001, 2.5);
    let (ref_w, ref_s) = quantize_mxfp8(&rand_arr, "rand_256x256").unwrap();
    let (got_w, got_s) = encode_bf16_rows_mxfp8(&rand_raw, 256).unwrap();
    assert_eq!(got_w, ref_w.to_uint32().unwrap().to_vec());
    assert_eq!(got_s, ref_s.to_uint8().unwrap().to_vec());
}

#[test]
fn mxfp8_few_cuda_parity() {
    if !cuda_ops_available() {
        return;
    }
    let shapes: &[(usize, usize)] = &[
        (64, 256),   // narrow N, short K (Path 2 for M<=4, Path 3 no split-K for M>=5)
        (512, 512),  // wide N, medium K (Path 1 for M<=4, Path 3 for M>=5)
        (512, 2048), // narrow-enough N<=1024 + K>=2048 (triggers split-K in Path 3!)
        (2048, 512), // wide N, K=512
        (2048, 2048),
    ];
    let ms: &[usize] = &[1, 2, 3, 4, 5, 8, 16, 24, 32];

    for &(n, k) in shapes {
        let (w_bf16, _) = make_bf16_matrix(n, k, (n as u64) * 10007 + (k as u64), 0.25);
        let (w_q, s_q) = quantize_mxfp8(&w_bf16, "mxfp8_few_w").unwrap();
        w_q.eval();
        s_q.eval();

        for &m in ms {
            let (x, _) = make_bf16_matrix(m, k, (m as u64) * 997 + (n as u64) + (k as u64), 0.5);
            let got_arr = linear::mxfp8_few(&x, &w_q, &s_q)
                .unwrap()
                .unwrap_or_else(|| panic!("mxfp8_few returned None for M={m}, N={n}, K={k}"));
            assert_eq!(got_arr.dtype().unwrap(), DType::BFloat16);
            assert_eq!(got_arr.shape().unwrap().as_ref(), &[m as i64, n as i64]);

            let got = to_f32_vec(&got_arr);
            let want = reference_mxfp8_matmul_bf16(&x, &w_q, &s_q);
            let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&got, &want);
            let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
            assert!(
                max_abs <= tol && rel_l2 < 1e-2,
                "mxfp8_few mismatch for M={m}, N={n}, K={k}: max_abs={max_abs} (tol={tol}), max_ref={max_ref}, rel_l2={rel_l2}"
            );
        }
    }
}

#[test]
fn mxfp8_prefill_cuda_parity() {
    if !cuda_ops_available() {
        return;
    }
    let shapes: &[(usize, usize)] = &[(512, 512), (2048, 512), (512, 2048), (2048, 2048)];
    let ms: &[usize] = &[64, 128, 256];

    for &(n, k) in shapes {
        let (w_bf16, _) = make_bf16_matrix(n, k, (n as u64) * 31337 + (k as u64), 0.25);
        let (w_q, s_q) = quantize_mxfp8(&w_bf16, "mxfp8_prefill_w").unwrap();
        w_q.eval();
        s_q.eval();
        let swizzled = hy4::nvfp4_swizzle_scales(&s_q)
            .unwrap()
            .expect("nvfp4_swizzle_scales must succeed on CUDA for 2D uint8 MXFP8 scales");
        swizzled.eval();

        for &m in ms {
            let (x, _) = make_bf16_matrix(m, k, (m as u64) * 613 + (n as u64) + (k as u64), 0.5);
            let want = reference_mxfp8_matmul_bf16(&x, &w_q, &s_q);

            // 1. Exact BF16-activation TC MMA path (`Bf16Tc`)
            let got_bf16 = linear::mxfp8_prefill(&x, &w_q, &s_q, None, Mxfp8PrefillMode::Bf16Tc)
                .unwrap()
                .unwrap_or_else(|| {
                    panic!("mxfp8_prefill(Bf16Tc) returned None for M={m}, N={n}, K={k}")
                });
            assert_eq!(got_bf16.dtype().unwrap(), DType::BFloat16);
            assert_eq!(got_bf16.shape().unwrap().as_ref(), &[m as i64, n as i64]);
            let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&to_f32_vec(&got_bf16), &want);
            let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
            assert!(
                max_abs <= tol && rel_l2 < 1e-2,
                "mxfp8_prefill(Bf16Tc) mismatch for M={m}, N={n}, K={k}: max_abs={max_abs} (tol={tol}), rel_l2={rel_l2}"
            );

            // 2. Blackwell MXFP8xMXFP8 CublasQQMM path (`CublasMxfp8`) — uncached & cached swizzled scales
            let got_uncached = linear::mxfp8_prefill(
                &x,
                &w_q,
                &s_q,
                None,
                Mxfp8PrefillMode::CublasMxfp8,
            )
            .unwrap()
            .unwrap_or_else(|| {
                panic!("mxfp8_prefill(CublasMxfp8, uncached) returned None for M={m}, N={n}, K={k}")
            });
            let got_cached = linear::mxfp8_prefill(
                &x,
                &w_q,
                &s_q,
                Some(&swizzled),
                Mxfp8PrefillMode::CublasMxfp8,
            )
            .unwrap()
            .unwrap_or_else(|| {
                panic!("mxfp8_prefill(CublasMxfp8, cached) returned None for M={m}, N={n}, K={k}")
            });
            assert_eq!(got_cached.dtype().unwrap(), DType::BFloat16);
            assert_eq!(got_cached.shape().unwrap().as_ref(), &[m as i64, n as i64]);

            // Cached swizzled scales MUST match uncached swizzled scales bit-for-bit.
            assert_eq!(
                got_cached.to_uint16_native().unwrap().to_vec(),
                got_uncached.to_uint16_native().unwrap().to_vec(),
                "mxfp8_prefill(CublasMxfp8) cached vs uncached swizzled scales diverged for M={m}, N={n}, K={k}"
            );

            let (max_abs_c, max_ref_c, rel_l2_c) =
                max_abs_and_rel_l2(&to_f32_vec(&got_cached), &want);
            // Activation E4M3 quantization has ~2.7% RMS per element.
            assert!(
                rel_l2_c < 0.045,
                "mxfp8_prefill(CublasMxfp8) rel_l2 too high for M={m}, N={n}, K={k}: rel_l2={rel_l2_c}, max_abs={max_abs_c}, max_ref={max_ref_c}"
            );
        }
    }
}

#[test]
fn mxfp8_hy4_lm_head_cuda_parity() {
    if !cuda_ops_available() {
        return;
    }
    let v = 1024usize;
    let k = 512usize;
    let (w_bf16, _) = make_bf16_matrix(v, k, 0xABCD_1234, 0.3);
    let (w_q, s_q) = quantize_mxfp8(&w_bf16, "mxfp8_lm_head_w").unwrap();
    w_q.eval();
    s_q.eval();

    for &m in &[1usize, 4, 8, 16] {
        let (x, _) = make_bf16_matrix(m, k, 0x7777_0000 + m as u64, 0.6);

        let ref_logits_bf16 = linear::mxfp8_few(&x, &w_q, &s_q)
            .unwrap()
            .expect("mxfp8_few must succeed");
        let ref_logits_f32 = to_f32_vec(&ref_logits_bf16);
        let ref_argmax = argmax_rows(&ref_logits_f32, m, v);

        // Fused logits (`out_mode = 0`)
        let fused_logits = hy4::lm_head_logits(&x, &w_q, Some(&s_q), LmHeadWeightMode::Mxfp8)
            .unwrap()
            .expect("hy4::lm_head_logits(Mxfp8) must succeed");
        assert_eq!(fused_logits.dtype().unwrap(), DType::Float32);
        assert_eq!(
            fused_logits.shape().unwrap().as_ref(),
            &[m as i64, v as i64]
        );
        let fused_f32 = fused_logits.to_float32().unwrap().to_vec();
        let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&fused_f32, &ref_logits_f32);
        let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
        assert!(
            max_abs <= tol && rel_l2 < 1e-2,
            "hy4::lm_head_logits(Mxfp8) mismatch for M={m}: max_abs={max_abs}, rel_l2={rel_l2}"
        );

        // Fused greedy argmax (`out_mode = 1` and BF16-rounded `out_mode = 2`)
        let (ids_f32, _) =
            hy4::lm_head_greedy_argmax(&x, &w_q, Some(&s_q), LmHeadWeightMode::Mxfp8)
                .unwrap()
                .expect("hy4::lm_head_greedy_argmax(Mxfp8) must succeed");
        let (ids_bf16, _) =
            hy4::lm_head_greedy_argmax_bf16(&x, &w_q, Some(&s_q), LmHeadWeightMode::Mxfp8)
                .unwrap()
                .expect("hy4::lm_head_greedy_argmax_bf16(Mxfp8) must succeed");

        assert_eq!(
            ids_bf16.to_int32().unwrap().to_vec(),
            ref_argmax,
            "lm_head_greedy_argmax_bf16(Mxfp8) disagreed with mxfp8_few + argmax at M={m}"
        );
        assert_eq!(
            ids_f32.to_int32().unwrap().to_vec(),
            argmax_rows(&fused_f32, m, v),
            "lm_head_greedy_argmax(Mxfp8) disagreed with lm_head_logits + argmax at M={m}"
        );
    }
}

#[test]
fn mxfp8_safe_loader_two_shard_and_dispatch() {
    let dir = TempDir::new("qwen4-mxfp8-safe-2shard");
    let k = 256usize;
    let n_q = 64usize;
    let n_k = 64usize;
    let n_lm = 128usize;

    let (q_bf16, q_raw) = make_bf16_matrix(n_q, k, 101, 0.35);
    let (k_bf16, k_raw) = make_bf16_matrix(n_k, k, 202, 0.35);
    let (lm_bf16, lm_raw) = make_bf16_matrix(n_lm, k, 303, 0.35);
    let (_, emb_raw) = make_bf16_matrix(16, k, 404, 0.25);

    let (q_words, q_scales) = encode_bf16_rows_mxfp8(&q_raw, k).unwrap();
    let (k_words, k_scales) = encode_bf16_rows_mxfp8(&k_raw, k).unwrap();
    let (lm_words, lm_scales) = encode_bf16_rows_mxfp8(&lm_raw, k).unwrap();

    let q_w_bytes = u32s_to_le_bytes(&q_words);
    let k_w_bytes = u32s_to_le_bytes(&k_words);
    let lm_w_bytes = u32s_to_le_bytes(&lm_words);

    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";

    // Place `k_proj.weight` in shard 1 and `k_proj.scales` in shard 2 to prove
    // cross-shard pairing works in `index_safe` + `attach_mxfp8_scales`.
    write_safetensors_file(
        &dir.join(shard1),
        &[
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "U32",
                &[n_q, k / 4],
                &q_w_bytes,
            ),
            (
                "model.language_model.layers.0.self_attn.q_proj.scales",
                "U8",
                &[n_q, k / 32],
                &q_scales,
            ),
            (
                "model.language_model.layers.0.self_attn.k_proj.weight",
                "U32",
                &[n_k, k / 4],
                &k_w_bytes,
            ),
            (
                "model.language_model.embed_tokens.weight",
                "BF16",
                &[16, k],
                &emb_raw,
            ),
        ],
    );
    write_safetensors_file(
        &dir.join(shard2),
        &[
            (
                "model.language_model.layers.0.self_attn.k_proj.scales",
                "U8",
                &[n_k, k / 32],
                &k_scales,
            ),
            ("lm_head.weight", "U32", &[n_lm, k / 4], &lm_w_bytes),
            ("lm_head.scales", "U8", &[n_lm, k / 32], &lm_scales),
        ],
    );

    let mut weight_map: BTreeMap<&str, &str> = BTreeMap::new();
    weight_map.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight",
        shard1,
    );
    weight_map.insert(
        "model.language_model.layers.0.self_attn.q_proj.scales",
        shard1,
    );
    weight_map.insert(
        "model.language_model.layers.0.self_attn.k_proj.weight",
        shard1,
    );
    weight_map.insert("model.language_model.embed_tokens.weight", shard1);
    weight_map.insert(
        "model.language_model.layers.0.self_attn.k_proj.scales",
        shard2,
    );
    weight_map.insert("lm_head.weight", shard2);
    weight_map.insert("lm_head.scales", shard2);
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let mut store = Store::open_fixture(dir.path(), None).unwrap();
    assert!(store.embedding_is_bf16());
    // `.scales` must NOT leak into `store.tensors`.
    assert!(
        !store
            .tensors
            .contains_key("layers.0.self_attn.q_proj.scales")
    );
    assert!(
        !store
            .tensors
            .contains_key("layers.0.self_attn.k_proj.scales")
    );
    assert!(!store.tensors.contains_key("lm_head.scales"));

    // Verify logical shapes, `row_bytes`, and `runtime_bytes`.
    for (name, expected_n) in [
        ("layers.0.self_attn.q_proj.weight", n_q),
        ("layers.0.self_attn.k_proj.weight", n_k),
        ("lm_head.weight", n_lm),
    ] {
        let d = store.descriptor(name).unwrap();
        assert_eq!(d.shape, vec![expected_n, k], "{name}");
        assert_eq!(d.row_bytes().unwrap(), k as u64, "{name}");
        assert_eq!(
            d.runtime_bytes().unwrap(),
            (expected_n * k + expected_n * (k / 32)) as u64,
            "{name}"
        );
    }

    // Unbanked `lookup_rows` on `SafeMxfp8` (both same-shard `lm_head.weight`
    // and cross-shard `k_proj.weight`, exercising unsorted + duplicate IDs and
    // second-call LRU hits as used by Clef-2 `JointHead`).
    for (name, ref_w, ref_s, ids) in [
        (
            "lm_head.weight",
            &lm_words,
            &lm_scales,
            &[7usize, 0, 127, 7, 42][..],
        ),
        (
            "layers.0.self_attn.k_proj.weight",
            &k_words,
            &k_scales,
            &[3usize, 63, 0, 3][..],
        ),
    ] {
        let rows_cold = store.lookup_rows(name, ids).unwrap();
        let rows_warm = store.lookup_rows(name, ids).unwrap();
        assert_eq!(rows_cold.dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            rows_cold.shape().unwrap().as_ref(),
            &[ids.len() as i64, k as i64]
        );
        assert_eq!(
            rows_cold.to_uint16_native().unwrap().to_vec(),
            rows_warm.to_uint16_native().unwrap().to_vec(),
            "{name}: warm SafeMxfp8 lookup_rows cache hit must match cold read bit-for-bit"
        );
        let full_w =
            MxArray::from_uint32(ref_w, &[(ref_w.len() / (k / 4)) as i64, (k / 4) as i64]).unwrap();
        let full_s =
            MxArray::from_uint8(ref_s, &[(ref_s.len() / (k / 32)) as i64, (k / 32) as i64])
                .unwrap();
        let full_dense = dequant_mxfp8_bf16(&full_w, &full_s);
        let idx = MxArray::from_int32(
            &ids.iter().map(|&i| i as i32).collect::<Vec<_>>(),
            &[ids.len() as i64],
        )
        .unwrap();
        let want = full_dense.take(&idx, 0).unwrap();
        assert_eq!(
            rows_cold.to_uint16_native().unwrap().to_vec(),
            want.to_uint16_native().unwrap().to_vec(),
            "{name}: SafeMxfp8 lookup_rows must match full MXFP8 dequantization bit-for-bit"
        );
    }

    // Prepare resident banks and verify `Weight::bytes() == runtime_bytes()`.
    store.prepare_fixture_hot().unwrap();
    for name in [
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "lm_head.weight",
    ] {
        let d_bytes = store.descriptor(name).unwrap().runtime_bytes().unwrap();
        let bank = store.resident_bank(name).unwrap();
        assert_eq!(bank.mode, MXFP8_MODE);
        assert_eq!(bank.bits, MXFP8_BITS);
        assert_eq!(bank.group, MXFP8_GROUP_SIZE);
        assert!(bank.biases.is_none());
        assert_eq!(bank.bytes().unwrap(), d_bytes, "{name}");
    }

    // Build reference quantized arrays for parity comparison.
    let (q_ref_w, q_ref_s) = quantize_mxfp8(&q_bf16, "q_ref").unwrap();
    let (k_ref_w, k_ref_s) = quantize_mxfp8(&k_bf16, "k_ref").unwrap();
    let (lm_ref_w, lm_ref_s) = quantize_mxfp8(&lm_bf16, "lm_ref").unwrap();

    // 1. `Weight::linear` and `QuantizedLinear::forward` across M = 1, 4, 16, 64.
    let q_bank = store
        .resident_bank("layers.0.self_attn.q_proj.weight")
        .unwrap();
    let ql = QuantizedLinear::new(
        q_ref_w.clone(),
        q_ref_s.clone(),
        None,
        None,
        MXFP8_GROUP_SIZE,
        MXFP8_BITS,
        MXFP8_MODE.to_string(),
    );
    for &m in &[1usize, 4, 16, 64] {
        let (x, _) = make_bf16_matrix(m, k, 900 + m as u64, 0.5);
        let want = reference_mxfp8_matmul_bf16(&x, &q_ref_w, &q_ref_s);

        let y_bank = to_f32_vec(&q_bank.linear(&x).unwrap());
        let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&y_bank, &want);
        let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
        assert!(
            max_abs <= tol && rel_l2 < 1e-2,
            "Weight::linear mismatch at M={m}: max_abs={max_abs}, rel_l2={rel_l2}"
        );

        let y_ql = to_f32_vec(&ql.forward(&x).unwrap());
        let (max_abs_ql, _, rel_l2_ql) = max_abs_and_rel_l2(&y_ql, &want);
        assert!(
            max_abs_ql <= tol && rel_l2_ql < 1e-2,
            "QuantizedLinear::forward mismatch at M={m}: max_abs={max_abs_ql}, rel_l2={rel_l2_ql}"
        );
    }

    // 2. `Store::linear_pair` (`q_proj` + `k_proj`) at M = 4 and M = 40.
    for &m in &[4usize, 40] {
        let (x, _) = make_bf16_matrix(m, k, 1200 + m as u64, 0.5);
        let (yq, yk) = store
            .linear_pair(
                &x,
                "layers.0.self_attn.q_proj.weight",
                "layers.0.self_attn.k_proj.weight",
            )
            .unwrap();
        let want_q = reference_mxfp8_matmul_bf16(&x, &q_ref_w, &q_ref_s);
        let want_k = reference_mxfp8_matmul_bf16(&x, &k_ref_w, &k_ref_s);
        let (_, _, rel_q) = max_abs_and_rel_l2(&to_f32_vec(&yq), &want_q);
        let (_, _, rel_k) = max_abs_and_rel_l2(&to_f32_vec(&yk), &want_k);
        assert!(
            rel_q < 0.045 && rel_k < 0.045,
            "Store::linear_pair mismatch at M={m}: rel_q={rel_q}, rel_k={rel_k}"
        );
    }

    // 3. `Store::linear_rows` (`[1, 4, K]`) and `Store::linear_vector_window` (`[1, 40, K]`).
    let (x4, _) = make_bf16_matrix(4, k, 1501, 0.5);
    let x4_3d = x4.reshape(&[1, 4, k as i64]).unwrap();
    let y4 = store.linear_rows("lm_head.weight", &x4_3d).unwrap();
    let want_lm4 = reference_mxfp8_matmul_bf16(&x4, &lm_ref_w, &lm_ref_s);
    let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&to_f32_vec(&y4), &want_lm4);
    let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
    assert!(
        max_abs <= tol && rel_l2 < 1e-2,
        "Store::linear_rows mismatch: max_abs={max_abs}, rel_l2={rel_l2}"
    );

    let (x40, _) = make_bf16_matrix(40, k, 1502, 0.5);
    let x40_3d = x40.reshape(&[1, 40, k as i64]).unwrap();
    let y40 = store
        .linear_vector_window("lm_head.weight", &x40_3d)
        .unwrap();
    let want_lm40 = reference_mxfp8_matmul_bf16(&x40, &lm_ref_w, &lm_ref_s);
    let (max_abs40, max_ref40, rel_l2_40) = max_abs_and_rel_l2(&to_f32_vec(&y40), &want_lm40);
    let tol40 = (4.0 * bf16_ulp(max_ref40)).max(0.05);
    assert!(
        max_abs40 <= tol40 && rel_l2_40 < 1e-2,
        "Store::linear_vector_window mismatch: max_abs={max_abs40}, rel_l2={rel_l2_40}"
    );
}

#[test]
fn mxfp8_safe_loader_rejects_orphan_and_missing_scales() {
    // 1. Orphan `.scales` with no matching `U32` weight.
    let dir_orphan = TempDir::new("qwen4-mxfp8-orphan-scales");
    let (_, emb_raw) = make_bf16_matrix(4, 32, 1, 0.25);
    let orphan_scales = vec![127u8; 8 * 2];
    write_safetensors_file(
        &dir_orphan.join("model.safetensors"),
        &[
            ("embed_tokens.weight", "BF16", &[4, 32], &emb_raw),
            (
                "layers.0.self_attn.q_proj.scales",
                "U8",
                &[8, 2],
                &orphan_scales,
            ),
        ],
    );
    let err = Store::open_descriptors(dir_orphan.path())
        .err()
        .expect("orphan MXFP8 .scales must be rejected");
    assert!(
        err.reason.contains("Orphan MXFP8 scales"),
        "unexpected error: {}",
        err.reason
    );

    // 2. Missing `.scales` for a `U32` `.weight`.
    let dir_missing = TempDir::new("qwen4-mxfp8-missing-scales");
    let dummy_w = vec![0u8; 8 * 64]; // U32 [8, 16] -> logical [8, 64]
    write_safetensors_file(
        &dir_missing.join("model.safetensors"),
        &[(
            "layers.0.self_attn.q_proj.weight",
            "U32",
            &[8, 16],
            &dummy_w,
        )],
    );
    let err = Store::open_descriptors(dir_missing.path())
        .err()
        .expect("U32 weight without MXFP8 .scales must be rejected");
    assert!(
        err.reason.contains("Missing MXFP8 companion .scales"),
        "unexpected error: {}",
        err.reason
    );

    // 3. Mismatched `.scales` shape.
    let dir_shape = TempDir::new("qwen4-mxfp8-bad-scales-shape");
    let bad_scales = vec![127u8; 8 * 4]; // expected [8, 2], provided [8, 4]
    write_safetensors_file(
        &dir_shape.join("model.safetensors"),
        &[
            (
                "layers.0.self_attn.q_proj.weight",
                "U32",
                &[8, 16],
                &dummy_w,
            ),
            (
                "layers.0.self_attn.q_proj.scales",
                "U8",
                &[8, 4],
                &bad_scales,
            ),
        ],
    );
    let err = Store::open_descriptors(dir_shape.path())
        .err()
        .expect("mismatched MXFP8 .scales shape must be rejected");
    assert!(
        err.reason.contains("MXFP8 scales shape"),
        "unexpected error: {}",
        err.reason
    );
}

#[test]
fn mxfp8_linear_triple_cuda_parity() {
    if !cuda_ops_available() {
        return;
    }
    let dir = TempDir::new("qwen4-mxfp8-linear-triple");
    let k = 256usize;
    let n_q = 256usize;
    let n_k = 128usize;
    let n_v = 128usize; // n_q + n_k + n_v = 512 = 4 * 128

    let (q_bf16, q_raw) = make_bf16_matrix(n_q, k, 7101, 0.35);
    let (k_bf16, k_raw) = make_bf16_matrix(n_k, k, 7202, 0.35);
    let (v_bf16, v_raw) = make_bf16_matrix(n_v, k, 7303, 0.35);

    let (q_words, q_scales) = encode_bf16_rows_mxfp8(&q_raw, k).unwrap();
    let (k_words, k_scales) = encode_bf16_rows_mxfp8(&k_raw, k).unwrap();
    let (v_words, v_scales) = encode_bf16_rows_mxfp8(&v_raw, k).unwrap();

    let q_w_bytes = u32s_to_le_bytes(&q_words);
    let k_w_bytes = u32s_to_le_bytes(&k_words);
    let v_w_bytes = u32s_to_le_bytes(&v_words);

    let q_name = "layers.0.self_attn.q_proj.weight";
    let k_name = "layers.0.self_attn.k_proj.weight";
    let v_name = "layers.0.self_attn.v_proj.weight";

    write_safetensors_file(
        &dir.join("model.safetensors"),
        &[
            (q_name, "U32", &[n_q, k / 4], &q_w_bytes),
            (
                "layers.0.self_attn.q_proj.scales",
                "U8",
                &[n_q, k / 32],
                &q_scales,
            ),
            (k_name, "U32", &[n_k, k / 4], &k_w_bytes),
            (
                "layers.0.self_attn.k_proj.scales",
                "U8",
                &[n_k, k / 32],
                &k_scales,
            ),
            (v_name, "U32", &[n_v, k / 4], &v_w_bytes),
            (
                "layers.0.self_attn.v_proj.scales",
                "U8",
                &[n_v, k / 32],
                &v_scales,
            ),
        ],
    );

    let mut store = Store::open_fixture(dir.path(), None).unwrap();
    store.prepare_fixture_hot().unwrap();

    let (q_ref_w, q_ref_s) = quantize_mxfp8(&q_bf16, "q_triple_ref").unwrap();
    let (k_ref_w, k_ref_s) = quantize_mxfp8(&k_bf16, "k_triple_ref").unwrap();
    let (v_ref_w, v_ref_s) = quantize_mxfp8(&v_bf16, "v_triple_ref").unwrap();

    // Test decode (M=1), small batch (M=4), and prefill (M=64) through `linear_triple_cuda`.
    for &m in &[1usize, 4, 64] {
        let (x, _) = make_bf16_matrix(m, k, 8000 + m as u64, 0.5);
        let x3d = x.reshape(&[1, m as i64, k as i64]).unwrap();
        let (yq, yk, yv) = store
            .linear_triple_cuda(&x3d, q_name, k_name, v_name)
            .unwrap()
            .expect("linear_triple_cuda must fuse compatible MXFP8 Q+K+V banks");

        assert_eq!(yq.shape().unwrap().as_ref(), &[1, m as i64, n_q as i64]);
        assert_eq!(yk.shape().unwrap().as_ref(), &[1, m as i64, n_k as i64]);
        assert_eq!(yv.shape().unwrap().as_ref(), &[1, m as i64, n_v as i64]);

        for (tag, got_arr, rw, rs) in [
            ("q", &yq, &q_ref_w, &q_ref_s),
            ("k", &yk, &k_ref_w, &k_ref_s),
            ("v", &yv, &v_ref_w, &v_ref_s),
        ] {
            let want = reference_mxfp8_matmul_bf16(&x, rw, rs);
            let got = to_f32_vec(got_arr);
            let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&got, &want);
            let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
            assert!(
                max_abs <= tol && rel_l2 < 1e-2,
                "linear_triple_cuda {tag} mismatch at M={m}: max_abs={max_abs}, rel_l2={rel_l2}"
            );
        }
    }

    // Verify individual `store.linear(...)` still works via the zero-copy `slice_rows` views.
    let (x_solo, _) = make_bf16_matrix(4, k, 9999, 0.5);
    for (tag, name, rw, rs) in [
        ("q", q_name, &q_ref_w, &q_ref_s),
        ("k", k_name, &k_ref_w, &k_ref_s),
        ("v", v_name, &v_ref_w, &v_ref_s),
    ] {
        let want = reference_mxfp8_matmul_bf16(&x_solo, rw, rs);
        let got = to_f32_vec(&store.linear(name, &x_solo).unwrap());
        let (max_abs, max_ref, rel_l2) = max_abs_and_rel_l2(&got, &want);
        let tol = (4.0 * bf16_ulp(max_ref)).max(0.05);
        assert!(
            max_abs <= tol && rel_l2 < 1e-2,
            "sliced resident bank {tag} mismatch: max_abs={max_abs}, rel_l2={rel_l2}"
        );
    }
}
