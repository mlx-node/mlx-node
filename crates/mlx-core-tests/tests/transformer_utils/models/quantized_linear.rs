use std::collections::HashMap;
use std::ffi::CString;

use mlx_core::array::MxArray;
use mlx_core::models::int8_gemm;
use mlx_core::models::quantized_linear::test_hooks::{
    cuda_kquant_multi_ql, q_gate_block_permutation,
    try_build_kquant_quantized_linear_tiled_with_host_policy,
};
use mlx_core::models::quantized_linear::*;
use mlx_core::nn::{Activations, Linear};
use mlx_sys as sys;
use napi::bindgen_prelude::*;

mod release_sources_tests {
    use super::*;
    use mlx_core::array::memory::{FreeReleasedSources, TEST_CLEAR_CACHE_CALLS};

    fn release_one(params: &mut HashMap<String, MxArray>, prefix: &str) -> u32 {
        for suffix in ["weight", "scales", "biases"] {
            params.insert(
                format!("{prefix}.{suffix}"),
                MxArray::from_float32(&[1.0], &[1]).unwrap(),
            );
        }
        let before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        release_tiled_kquant_sources(params, &mut vec![prefix.to_string()]);
        assert!(params.is_empty(), "{prefix}: sources not released");
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get) - before
    }

    #[test]
    fn released_sources_leave_the_cache_only_under_the_guard() {
        let mut params = HashMap::new();
        assert_eq!(
            release_one(&mut params, "dir"),
            0,
            "lazy-map release cleared the cache"
        );
        {
            let _free = FreeReleasedSources::enable(true);
            assert_eq!(
                release_one(&mut params, "preload"),
                1,
                "preload release kept the cache"
            );
            let before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
            release_tiled_kquant_sources(&mut params, &mut Vec::new());
            assert_eq!(TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get), before);
            {
                let _off = FreeReleasedSources::enable(false);
                assert_eq!(release_one(&mut params, "nested-off"), 0);
            }
            assert_eq!(
                release_one(&mut params, "restored"),
                1,
                "inner guard did not restore"
            );
        }
        assert_eq!(
            release_one(&mut params, "after"),
            0,
            "guard leaked past its scope"
        );
    }
}

mod plain_fp8_weight_tests {
    use super::*;
    use mlx_core::array::DType;

    fn params(prefix: &str) -> HashMap<String, MxArray> {
        let source = MxArray::from_float32(
            &[
                0.0, 0.5, -1.0, 2.0, -0.25, 1.5, 0.75, -2.5, 1.0, -0.5, 0.25, 3.0,
            ],
            &[3, 4],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (weight, scales) =
            mlx_core::quant::fp8_weight::quantize_per_output_channel(&source, prefix).unwrap();
        HashMap::from([
            (format!("{prefix}.weight"), weight),
            (format!("{prefix}.scales"), scales),
        ])
    }

    #[test]
    fn plain_fp8_builder_reconstructs_bf16_and_forward_is_a16_matmul() {
        let p = params("proj");
        let ql = try_build_fp8_e4m3_quantized_linear(&p, "proj")
            .unwrap()
            .unwrap();
        assert_eq!(ql.mode(), FP8_E4M3_MODE);
        assert_eq!(ql.get_weight().dtype().unwrap(), DType::Uint8);
        assert_eq!(
            ql.get_weight().as_raw_ptr(),
            p.get("proj.weight").unwrap().as_raw_ptr(),
            "get_weight must keep exposing the raw Uint8 checkpoint array"
        );
        assert_eq!(ql.get_scales().shape().unwrap().to_vec(), vec![3, 1]);
        assert!(
            ql.has_pretransposed_fp8_weight(),
            "valid plain-FP8 linears must cache the [K,N] graph at load"
        );
        assert_eq!(
            ql.reconstructed_fp8_weight().unwrap().nbytes(),
            3 * 4 * std::mem::size_of::<u16>(),
            "loader-visible residency must expose the retained BF16 reconstruction"
        );
        assert_eq!(
            ql.reconstructed_fp8_weight_bytes(),
            3 * 4 * std::mem::size_of::<u16>() as u64,
            "the resident-byte delta must count the reconstructed BF16 weight"
        );

        let x = MxArray::from_float32(&[1.0, -0.5, 0.25, 2.0], &[1, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got = ql.forward(&x).unwrap();
        let dequant = mlx_core::quant::fp8_weight::validate_and_dequantize(
            p.get("proj.weight").unwrap(),
            p.get("proj.scales").unwrap(),
            2,
            "proj",
        )
        .unwrap();
        let want = x
            .matmul(&dequant.transpose(Some(&[1, 0])).unwrap())
            .unwrap();
        got.eval();
        want.eval();
        assert_eq!(
            got.to_uint16_native().unwrap(),
            want.to_uint16_native().unwrap()
        );
    }

    #[test]
    fn plain_fp8_builder_fails_loud_on_incomplete_or_malformed_storage() {
        let mut missing_scales = params("proj");
        missing_scales.remove("proj.scales");
        assert!(try_build_fp8_e4m3_quantized_linear(&missing_scales, "proj").is_err());

        let mut wrong_weight_dtype = params("proj");
        let bad = wrong_weight_dtype["proj.weight"]
            .from_fp8(DType::BFloat16)
            .unwrap();
        wrong_weight_dtype.insert("proj.weight".into(), bad);
        assert!(try_build_fp8_e4m3_quantized_linear(&wrong_weight_dtype, "proj").is_err());

        let mut wrong_scale_shape = params("proj");
        wrong_scale_shape.insert(
            "proj.scales".into(),
            MxArray::from_float32(&[1.0, 1.0, 1.0], &[3]).unwrap(),
        );
        assert!(try_build_fp8_e4m3_quantized_linear(&wrong_scale_shape, "proj").is_err());
    }

    #[test]
    fn plain_fp8_direct_constructor_defers_malformed_source() {
        let ql = QuantizedLinear::new_fp8_e4m3(
            MxArray::from_uint8(&[0], &[1]).unwrap(),
            MxArray::from_float32(&[1.0], &[1]).unwrap(),
            MxArray::from_float32(&[1.0], &[1]).unwrap(),
            None,
        );
        assert!(
            !ql.has_pretransposed_fp8_weight(),
            "an invalid direct-constructor source must remain on the deferred-error fallback"
        );
    }
}

mod cuda_prefill_tests {
    use super::*;

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        a.eval();
        b.eval();
        let av = a.to_float32().unwrap();
        let bv = b.to_float32().unwrap();
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn iq4xs_verify_matches_naive_and_decode_releases_dense_weight() {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let packed = (0..64)
            .map(|i| 0x0123_4567u32.wrapping_mul(i + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[2, 32]).unwrap();
        let scales = MxArray::from_int8(&[1i8; 16], &[2, 8]).unwrap();
        let bias_values = vec![half::f16::from_f32(0.01).to_bits(); 2];
        let biases = MxArray::from_float16(&bias_values, &[2, 1]).unwrap();
        let linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "iq4xs".to_string(),
        );
        let x = MxArray::random_normal(
            &[1, 8, 256],
            0.0,
            0.1,
            Some(mlx_core::array::DType::BFloat16),
        )
        .unwrap();
        let mode = CString::new("iq4xs").unwrap();
        let reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                )
            },
            "iq4xs verify reference",
        )
        .unwrap();
        let got = linear.forward(&x).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let diff = max_abs_diff(&got, &reference);
        assert!(diff < 0.05, "dense IQ4_XS verify: max abs diff {diff}");

        let decode = linear.forward(&x.slice_axis(1, 0, 1).unwrap()).unwrap();
        decode.eval();
        assert!(!linear.cuda_dense_prefill_resident());
    }

    #[test]
    fn q4k_few_matches_naive_at_multiple_units_and_blocks() {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let (n, k) = (32i64, 2048i64);
        let packed = (0..n * k / 8)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[n, k / 8]).unwrap();
        let scale_values = (0..n * k / 16)
            .map(|i| (i % 63 + 1) as u8)
            .collect::<Vec<_>>();
        let scales = MxArray::from_uint8(&scale_values, &[n, k / 16]).unwrap();
        let bias_values = (0..n * k / 128)
            .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
            .collect::<Vec<_>>();
        let biases = MxArray::from_float16(&bias_values, &[n, k / 128]).unwrap();
        let linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        for rows in [2i64, 8] {
            let x = MxArray::random_normal(
                &[1, rows, k],
                0.0,
                0.5,
                Some(mlx_core::array::DType::BFloat16),
            )
            .unwrap();
            let got = linear.forward(&x).unwrap();
            assert!(!linear.cuda_dense_prefill_resident());
            let reference = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        weight.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        biases.as_raw_ptr(),
                        true,
                        32,
                        4,
                        c"q4k".as_ptr(),
                    )
                },
                "q4k few reference",
            )
            .unwrap();
            got.eval();
            reference.eval();
            let actual = got.to_float32().unwrap();
            let expected = reference.to_float32().unwrap();
            let mut error = 0.0f64;
            let mut norm = 0.0f64;
            let mut max = 0.0f32;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                error += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
                max = max.max((a - e).abs());
            }
            let nmse = error / norm.max(f64::MIN_POSITIVE);
            assert!(
                nmse < 5e-4,
                "Q4_K few-row M={rows}: NMSE={nmse}, max abs diff={max}"
            );
        }
    }

    #[test]
    fn kquant_few_other_modes_match_naive() {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let (n, k) = (64i64, 2048i64);
        for (mode, bits, scale_cols, bias_cols, signed_scales) in [
            ("q4k", 4, k / 16, k / 128, false),
            ("q5k", 5, k / 16, k / 128, false),
            ("q6k", 6, k / 16, k / 256, true),
            ("iq4xs", 4, k / 32, k / 256, true),
            ("iq4nl", 4, k / 32, k / 32, true),
            ("q3k", 3, k / 16, k / 256, true),
        ] {
            let weight_cols = k * bits / 32;
            let group_size = if matches!(mode, "q3k" | "q6k") {
                16
            } else {
                32
            };
            let packed = (0..n * weight_cols)
                .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, weight_cols]).unwrap();
            let scales = if signed_scales {
                let values = (0..n * scale_cols)
                    .map(|i| (i % 31) as i8 - 15)
                    .collect::<Vec<_>>();
                MxArray::from_int8(&values, &[n, scale_cols]).unwrap()
            } else {
                let values = (0..n * scale_cols)
                    .map(|i| (i % 63 + 1) as u8)
                    .collect::<Vec<_>>();
                MxArray::from_uint8(&values, &[n, scale_cols]).unwrap()
            };
            let bias_values = (0..n * bias_cols)
                .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
                .collect::<Vec<_>>();
            let biases = MxArray::from_float16(&bias_values, &[n, bias_cols]).unwrap();
            let linear = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                group_size,
                bits as i32,
                mode.to_string(),
            );
            let mut tiled_linear = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                group_size,
                bits as i32,
                mode.to_string(),
            );
            assert!(tiled_linear.tile_kquant_layout().unwrap());
            for rows in [8i64] {
                let x = MxArray::random_normal(
                    &[1, rows, k],
                    0.0,
                    0.5,
                    Some(mlx_core::array::DType::BFloat16),
                )
                .unwrap();
                let mode_c = CString::new(mode).unwrap();
                let reference = MxArray::from_handle(
                    unsafe {
                        sys::mlx_quantized_matmul(
                            x.as_raw_ptr(),
                            weight.as_raw_ptr(),
                            scales.as_raw_ptr(),
                            biases.as_raw_ptr(),
                            true,
                            group_size,
                            bits as i32,
                            mode_c.as_ptr(),
                        )
                    },
                    "kquant few reference",
                )
                .unwrap();
                reference.eval();
                let expected = reference.to_float32().unwrap();
                for (layout, candidate) in [("row-major", &linear), ("tiled64", &tiled_linear)] {
                    let got = candidate.forward(&x).unwrap();
                    assert!(!candidate.cuda_dense_prefill_resident());
                    got.eval();
                    let actual = got.to_float32().unwrap();
                    let mut error = 0.0f64;
                    let mut norm = 0.0f64;
                    let mut max = 0.0f32;
                    for (&a, &e) in actual.iter().zip(expected.iter()) {
                        error += f64::from(a - e).powi(2);
                        norm += f64::from(e).powi(2);
                        max = max.max((a - e).abs());
                    }
                    let nmse = error / norm.max(f64::MIN_POSITIVE);
                    assert!(
                        nmse < 5e-4,
                        "{mode} {layout} rows={rows}: NMSE={nmse}, max abs diff={max}"
                    );
                }
            }
        }
    }

    #[test]
    fn q6k_quantized_linear_with_bias_matches_nobias_plus_bias() {
        use mlx_core::array::DType;

        // K = 512 satisfies both kquant_matmul_few (K >= 256, K % 256 == 0)
        // and kquant_matmul_prefill (K >= 512).
        let (n, k) = (64i64, 512i64);
        let bits = 6i64;
        let group_size = 16i32;
        let weight_cols = k * bits / 32;
        let scale_cols = k / 16;
        let bias_cols = k / 256;

        let packed = (0..n * weight_cols)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[n, weight_cols]).unwrap();

        let scale_vals = (0..n * scale_cols)
            .map(|i| (i % 31) as i8 - 15)
            .collect::<Vec<_>>();
        let scales = MxArray::from_int8(&scale_vals, &[n, scale_cols]).unwrap();

        let qbias_vals = (0..n * bias_cols)
            .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.002 }).to_bits())
            .collect::<Vec<_>>();
        let biases = MxArray::from_float16(&qbias_vals, &[n, bias_cols]).unwrap();

        // Linear biases in Unsloth Q6_K GGUF files are F32 while activations are BF16.
        let linear_bias_vals = (0..n)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect::<Vec<_>>();
        let bias_f32 = MxArray::from_float32(&linear_bias_vals, &[n]).unwrap();
        let bias_bf16 = bias_f32.astype(DType::BFloat16).unwrap();

        let mut linear_no_bias = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            group_size,
            bits as i32,
            "q6k".to_string(),
        );
        let mut linear_f32_bias = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            Some(bias_f32.clone()),
            group_size,
            bits as i32,
            "q6k".to_string(),
        );
        let mut linear_bf16_bias = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            Some(bias_bf16.clone()),
            group_size,
            bits as i32,
            "q6k".to_string(),
        );
        assert!(linear_no_bias.tile_kquant_layout().unwrap());
        assert!(linear_f32_bias.tile_kquant_layout().unwrap());
        assert!(linear_bf16_bias.tile_kquant_layout().unwrap());

        let is_cuda = mlx_core::accelerator::cuda_ops_available();

        // rows=4 exercises kquant_matmul_few (1..=16); rows=32 exercises kquant_matmul_prefill (>= 17).
        for rows in [4i64, 32] {
            let x_bits: Vec<u16> = (0..(rows * k) as usize)
                .map(|i| {
                    let v = ((((i as u32)
                        .wrapping_mul(1664525)
                        .wrapping_add(1013904223 ^ rows as u32))
                        >> 16) as f32
                        / 32768.0
                        - 1.0)
                        * 0.5;
                    half::bf16::from_f32(v).to_bits()
                })
                .collect();
            let x = MxArray::from_bfloat16(&x_bits, &[1, rows, k]).unwrap();

            let base = linear_no_bias.forward(&x).unwrap();
            let got_f32 = linear_f32_bias.forward(&x).unwrap();
            let got_bf16 = linear_bf16_bias.forward(&x).unwrap();
            MxArray::eval_arrays(&[&base, &got_f32, &got_bf16]).unwrap();

            if is_cuda {
                assert_eq!(
                    got_f32.dtype().unwrap(),
                    DType::BFloat16,
                    "rows={rows}: Q6_K CUDA fast path must cast F32-bias output back to BF16"
                );
                assert_eq!(got_bf16.dtype().unwrap(), DType::BFloat16);
                assert!(
                    !linear_f32_bias.cuda_dense_prefill_resident(),
                    "rows={rows}: Q6_K with F32 bias must use packed kquant kernel, not dense prefill"
                );
                assert!(
                    !linear_bf16_bias.cuda_dense_prefill_resident(),
                    "rows={rows}: Q6_K with BF16 bias must use packed kquant kernel, not dense prefill"
                );
            }

            let expected_f32 = base
                .add(&bias_f32)
                .unwrap()
                .astype(got_f32.dtype().unwrap())
                .unwrap();
            let expected_bf16 = base.add(&bias_bf16).unwrap();
            MxArray::eval_arrays(&[&expected_f32, &expected_bf16]).unwrap();

            let actual_f32 = got_f32.to_float32().unwrap();
            let ref_f32 = expected_f32.to_float32().unwrap();
            assert_eq!(actual_f32.len(), ref_f32.len());
            for (idx, (&a, &e)) in actual_f32.iter().zip(ref_f32.iter()).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-5,
                    "rows={rows} f32-bias idx={idx}: got {a}, expected {e}"
                );
            }

            let actual_bf16 = got_bf16.to_float32().unwrap();
            let ref_bf16 = expected_bf16.to_float32().unwrap();
            assert_eq!(actual_bf16.len(), ref_bf16.len());
            for (idx, (&a, &e)) in actual_bf16.iter().zip(ref_bf16.iter()).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-5,
                    "rows={rows} bf16-bias idx={idx}: got {a}, expected {e}"
                );
            }
        }
    }

    #[test]
    fn affine_q8_few_matches_naive() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        for (n, k) in [(48i64, 5120i64), (1024, 5120)] {
            let packed = (0..n * (k / 4))
                .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, k / 4]).unwrap();
            let scale_vals = (0..n * (k / 32))
                .map(|i| ((i % 19) as f32 - 9.0) * 0.002 + 0.005)
                .collect::<Vec<_>>();
            let bias_vals = (0..n * (k / 32))
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect::<Vec<_>>();
            let scales = MxArray::from_float32(&scale_vals, &[n, k / 32]).unwrap();
            let biases = MxArray::from_float32(&bias_vals, &[n, k / 32]).unwrap();
            let linear = QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(biases.clone()),
                None,
                32,
                8,
                "affine".to_string(),
            );
            for rows in [2i64, 8, 32] {
                let x = MxArray::random_normal(
                    &[1, rows, k],
                    0.0,
                    0.25,
                    Some(mlx_core::array::DType::BFloat16),
                )
                .unwrap();
                let got = linear.forward(&x).unwrap();
                let x_f32 = x.astype(mlx_core::array::DType::Float32).unwrap();
                let reference = MxArray::from_handle(
                    unsafe {
                        sys::mlx_quantized_matmul(
                            x_f32.as_raw_ptr(),
                            weight.as_raw_ptr(),
                            scales.as_raw_ptr(),
                            biases.as_raw_ptr(),
                            true,
                            32,
                            8,
                            c"affine".as_ptr(),
                        )
                    },
                    "affine q8 reference",
                )
                .unwrap()
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut error = 0.0f64;
                let mut norm = 0.0f64;
                let mut max = 0.0f32;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    error += f64::from(a - e).powi(2);
                    norm += f64::from(e).powi(2);
                    max = max.max((a - e).abs());
                }
                let nmse = error / norm.max(f64::MIN_POSITIVE);
                assert!(
                    nmse < 1e-4,
                    "affine Q8_0 N={n} K={k} M={rows}: NMSE={nmse}, max abs diff {max}"
                );
            }
            assert!(linear.cuda_dense_prefill_resident());
            linear.clear_cuda_dense_prefill();
            assert!(!linear.cuda_dense_prefill_resident());
        }
    }

    #[test]
    fn affine_q8_f16_direct_prefill_matches_dequant_matmul() {
        use mlx_core::array::DType;

        let next_f32 = |state: &mut u64| -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            u * 2.0 - 1.0
        };

        let mut rng = 0x51A8_F160_0001u64;
        let run_case = |n: i64, k: i64, row_counts: &[i64], general_bias: bool, rng: &mut u64| {
            let packed = (0..n * (k / 4))
                .map(|_| {
                    *rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (*rng >> 32) as u32
                })
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, k / 4]).unwrap();
            let scale_vals = (0..n * (k / 32))
                .map(|_| 0.004 + next_f32(rng).abs() * 0.016)
                .collect::<Vec<_>>();
            let scales = MxArray::from_float32(&scale_vals, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let sym_biases = scales.mul_scalar(-128.0).unwrap();
            let biases = if general_bias {
                let offsets = (0..n * (k / 32))
                    .map(|_| next_f32(rng) * 0.02)
                    .collect::<Vec<_>>();
                let off_arr = MxArray::from_float32(&offsets, &[n, k / 32])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap();
                sym_biases.add(&off_arr).unwrap()
            } else {
                sym_biases
            };
            assert_eq!(scales.dtype().unwrap(), DType::Float16);
            assert_eq!(biases.dtype().unwrap(), DType::Float16);

            let linear = QuantizedLinear::new(
                weight,
                scales,
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            )
            .with_q8_symmetric_128(!general_bias);
            assert_eq!(linear.is_q8_symmetric_128(), !general_bias);
            let ref_w_t = linear
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();

            for &rows in row_counts {
                let x_vals = (0..(rows * k) as usize)
                    .map(|_| next_f32(rng) * 0.5)
                    .collect::<Vec<_>>();
                let x = MxArray::from_float32(&x_vals, &[1, rows, k])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = linear.forward(&x).unwrap();
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got.shape().unwrap().as_ref(), [1, rows, n]);
                let reference = x.astype(DType::Float32).unwrap().matmul(&ref_w_t).unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    let d = f64::from(a - e);
                    err_sq += d * d;
                    ref_sq += f64::from(e) * f64::from(e);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                let limit = if rows >= 128 { 1.2e-2 } else { 3.5e-3 };
                assert!(
                    nrmse <= limit,
                    "affine Q8_0 F16 N={n} K={k} M={rows} general_bias={general_bias}: nrmse={nrmse:.3e} > {limit:.1e}"
                );
            }
            linear
        };

        // Even N: exercises decode (1, 8), exact BF16 MMA prefill (32, gs_shift=-2),
        // and INT8 TC prefill (256, gs_shift=-1) with zero dense BF16 cache retained.
        // `general_bias = false` runs with `with_q8_symmetric_128(true)`.
        let sym_linear = run_case(96, 512, &[1, 8, 32, 256], false, &mut rng);
        let gen_linear = run_case(96, 512, &[1, 8, 32, 256], true, &mut rng);
        if mlx_core::accelerator::cuda_ops_available() {
            for (general_bias, linear) in [(false, &sym_linear), (true, &gen_linear)] {
                assert!(
                    !linear.cuda_dense_prefill_resident(),
                    "direct Q8_0 F16 prefill must retain zero dense BF16 weight cache (general_bias={general_bias})"
                );
            }
        }

        // `q8_symmetric_128` propagation across `concat_rows`, `slice_rows`,
        // `finalize_packed_q_gate_block`, and non-Q8_0 rejection.
        let sym_pair = sym_linear
            .concat_rows(&sym_linear)
            .unwrap()
            .expect("symmetric Q8_0 pair must merge");
        assert!(sym_pair.is_q8_symmetric_128());
        let mixed_pair = sym_linear
            .concat_rows(&gen_linear)
            .unwrap()
            .expect("symmetric + general Q8_0 pair must merge");
        assert!(!mixed_pair.is_q8_symmetric_128());
        let mixed_rev = gen_linear
            .concat_rows(&sym_linear)
            .unwrap()
            .expect("general + symmetric Q8_0 pair must merge");
        assert!(!mixed_rev.is_q8_symmetric_128());

        // Forward parity of merged symmetric and mixed pairs at M=32 and M=256.
        for (label, merged) in [("sym+sym", &sym_pair), ("sym+gen", &mixed_pair)] {
            let ref_w_t = merged
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();
            for rows in [32i64, 256] {
                let x_vals = (0..(rows * 512) as usize)
                    .map(|_| next_f32(&mut rng) * 0.5)
                    .collect::<Vec<_>>();
                let x = MxArray::from_float32(&x_vals, &[1, rows, 512])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = merged.forward(&x).unwrap();
                let reference = x.astype(DType::Float32).unwrap().matmul(&ref_w_t).unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    let d = f64::from(a - e);
                    err_sq += d * d;
                    ref_sq += f64::from(e) * f64::from(e);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                let limit = if rows >= 128 { 1.2e-2 } else { 3.5e-3 };
                assert!(
                    nrmse <= limit,
                    "{label} M={rows}: nrmse={nrmse:.3e} > {limit:.1e}"
                );
            }
        }

        assert!(sym_linear.slice_rows(0, 48).unwrap().is_q8_symmetric_128());
        assert!(!gen_linear.slice_rows(0, 48).unwrap().is_q8_symmetric_128());
        assert!(sym_pair.slice_rows(0, 96).unwrap().is_q8_symmetric_128());
        assert!(!mixed_pair.slice_rows(0, 96).unwrap().is_q8_symmetric_128());

        // `finalize_packed_q_gate_block` mutates in place and preserves `q8_symmetric_128`.
        let mut q_gate = sym_linear.slice_rows(0, 64).unwrap();
        assert!(q_gate.finalize_packed_q_gate_block(2, 16).unwrap());
        assert!(q_gate.is_q8_symmetric_128());

        // Non-Q8_0 (bits != 8 or group_size != 32 or mode != "affine") stays false.
        let dummy_w = MxArray::zeros(&[32, 32], Some(DType::Uint32)).unwrap();
        let dummy_s = MxArray::ones(&[32, 2], Some(DType::Float16)).unwrap();
        let dummy_b = MxArray::zeros(&[32, 2], Some(DType::Float16)).unwrap();
        let non_q8_gs = QuantizedLinear::new(
            dummy_w.clone(),
            dummy_s.clone(),
            Some(dummy_b.clone()),
            None,
            64,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_q8_symmetric_128(true);
        assert!(!non_q8_gs.is_q8_symmetric_128());
        let non_q8_bits = QuantizedLinear::new(
            dummy_w.clone(),
            dummy_s.clone(),
            Some(dummy_b),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_q8_symmetric_128(true);
        assert!(!non_q8_bits.is_q8_symmetric_128());
        let non_affine =
            QuantizedLinear::new(dummy_w, dummy_s, None, None, 32, 8, MXFP8_MODE.to_string())
                .with_q8_symmetric_128(true);
        assert!(!non_affine.is_q8_symmetric_128());

        // Odd N: `q8_prefill_cuda` declines cleanly and falls through to the
        // F16-sidecar `dequant_q8_bf16_cuda` + cuBLAS fallback.
        let odd_linear = run_case(33, 256, &[1, 8, 32], true, &mut rng);
        odd_linear.clear_cuda_dense_prefill();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_sym_q8_bf16_prefill_routes_in_proj_ba_and_preserves_invariants() {
        use mlx_core::array::DType;
        use std::sync::atomic::Ordering;

        if !unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() } {
            eprintln!(
                "SKIP metal_sym_q8_bf16_prefill_routes_in_proj_ba_and_preserves_invariants: no NAX Metal"
            );
            return;
        }

        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let next_f32 = |state: &mut u64| -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            u * 2.0 - 1.0
        };
        let make_q8 = |n: i64, k: i64, sym128: bool, rng: &mut u64| -> QuantizedLinear {
            let packed = (0..n * (k / 4))
                .map(|_| {
                    *rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (*rng >> 32) as u32
                })
                .collect::<Vec<_>>();
            let weight = MxArray::from_uint32(&packed, &[n, k / 4]).unwrap();
            let scale_vals = (0..n * (k / 32))
                .map(|_| 0.004 + next_f32(rng).abs() * 0.016)
                .collect::<Vec<_>>();
            let scales = MxArray::from_float32(&scale_vals, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let biases = if sym128 {
                scales.mul_scalar(-128.0).unwrap()
            } else {
                let off = (0..n * (k / 32))
                    .map(|_| next_f32(rng) * 0.02)
                    .collect::<Vec<_>>();
                scales
                    .mul_scalar(-128.0)
                    .unwrap()
                    .add(
                        &MxArray::from_float32(&off, &[n, k / 32])
                            .unwrap()
                            .astype(DType::Float16)
                            .unwrap(),
                    )
                    .unwrap()
            };
            let mut ql = QuantizedLinear::new(
                weight,
                scales,
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            )
            .with_q8_symmetric_128(sym128);
            ql.promote_affine_sidecars_to_f32(DType::BFloat16).unwrap();
            ql
        };

        // Representative `in_proj_ba` (narrow N, up to M=2048) and `attn_k/v` shapes.
        for (label, n, k, row_counts) in [
            ("in_proj_ba", 96i64, 1024i64, &[1i64, 8, 9, 96, 2048][..]),
            ("attn_kv", 256i64, 1024i64, &[8i64, 64, 256][..]),
        ] {
            let ql = make_q8(n, k, true, &mut rng);
            assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float32);
            assert_eq!(ql.get_biases().unwrap().dtype().unwrap(), DType::Float32);
            assert!(ql.is_q8_symmetric_128());
            assert!(ql.has_q8_scales_f16());

            let ref_w_t = ql
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();

            for &m in row_counts {
                let x = MxArray::random_normal(&[1, m, k], 0.0, 0.25, Some(DType::Float32))
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let got = ql.forward(&x).unwrap();
                let after = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got.shape().unwrap().as_ref(), [1, m, n]);
                if (9..=2048).contains(&m) {
                    assert!(
                        after > before,
                        "{label} M={m} must route through Metal BF16-I/O symmetric Q8_0 prefill"
                    );
                } else {
                    assert_eq!(
                        after, before,
                        "{label} M={m} must keep decode/verify route untouched"
                    );
                }

                // Compare against exact FP32 dequant + matmul on the first 64 rows (or all rows).
                let check_m = m.min(64);
                let x_chk = x.slice_axis(1, 0, check_m).unwrap();
                let got_chk = got.slice_axis(1, 0, check_m).unwrap();
                let want = x_chk
                    .astype(DType::Float32)
                    .unwrap()
                    .matmul(&ref_w_t)
                    .unwrap();
                got_chk.eval();
                want.eval();
                let a = got_chk
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let e = want.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&av, &ev) in a.iter().zip(e.iter()) {
                    let d = f64::from(av - ev);
                    err_sq += d * d;
                    ref_sq += f64::from(ev) * f64::from(ev);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                assert!(nrmse <= 3.5e-3, "{label} M={m}: nrmse={nrmse:.3e} > 3.5e-3");
            }
        }

        // Invariants:
        // 1. General (non-symmetric) Q8_0 never retains `q8_scales_f16` or takes the fast path.
        let general = make_q8(96, 256, false, &mut rng);
        assert!(!general.is_q8_symmetric_128());
        assert!(!general.has_q8_scales_f16());
        let x32 = MxArray::random_normal(&[1, 32, 256], 0.0, 0.25, Some(DType::BFloat16)).unwrap();
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let _ = general.forward(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "general affine Q8_0 must not take symmetric Q8_0 fast path"
        );

        // 2. `outer_scale`, additive `bias`, and `forward_keep_f32` must NOT bypass their paths.
        let sym = make_q8(96, 256, true, &mut rng);
        assert!(sym.has_q8_scales_f16());

        let with_outer = make_q8(96, 256, true, &mut rng)
            .with_outer_scale(MxArray::from_float32(&[2.0], &[1]).unwrap());
        assert!(!with_outer.has_q8_scales_f16());
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let y_outer = with_outer.forward(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "outer_scale projection must not bypass outer_scale via Q8_0 fast path"
        );
        assert_eq!(y_outer.dtype().unwrap(), DType::BFloat16);

        let mut with_bias = make_q8(96, 256, true, &mut rng);
        with_bias.set_bias(Some(MxArray::ones(&[96], Some(DType::Float32)).unwrap()));
        assert!(!with_bias.has_q8_scales_f16());
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let _ = with_bias.forward(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "additive bias projection must not bypass bias via Q8_0 fast path"
        );

        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let y_f32 = sym.forward_keep_f32(&x32).unwrap();
        assert_eq!(
            METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed),
            before,
            "forward_keep_f32 must not round to BF16 via Q8_0 fast path"
        );
        assert_eq!(y_f32.dtype().unwrap(), DType::Float32);

        // 3. `concat_rows`, `slice_rows`, `finalize_packed_q_gate_block`, and `set_scales`
        //    propagate / invalidate `q8_scales_f16` consistently.
        let sym2 = make_q8(96, 256, true, &mut rng);
        let merged = sym.concat_rows(&sym2).unwrap().expect("sym + sym merges");
        assert!(merged.is_q8_symmetric_128() && merged.has_q8_scales_f16());
        let sliced = merged.slice_rows(0, 96).unwrap();
        assert!(sliced.is_q8_symmetric_128() && sliced.has_q8_scales_f16());
        let mixed = sym
            .concat_rows(&general)
            .unwrap()
            .expect("sym + gen merges");
        assert!(!mixed.is_q8_symmetric_128() && !mixed.has_q8_scales_f16());

        let mut qg = make_q8(64, 256, true, &mut rng);
        assert!(qg.finalize_packed_q_gate_block(2, 16).unwrap());
        assert!(qg.is_q8_symmetric_128() && qg.has_q8_scales_f16());
        let qg_ref = qg
            .dequantize_current_weight()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .transpose(Some(&[1, 0]))
            .unwrap();
        let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
        let y_qg = qg.forward(&x32).unwrap();
        assert!(METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed) > before);
        let want_qg = x32.astype(DType::Float32).unwrap().matmul(&qg_ref).unwrap();
        y_qg.eval();
        want_qg.eval();
        let a = y_qg.astype(DType::Float32).unwrap().to_float32().unwrap();
        let e = want_qg.to_float32().unwrap();
        let max_diff = a
            .iter()
            .zip(e.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "QGateBlock q8_scales_f16 permutation mismatch: {max_diff}"
        );

        let mut cleared = make_q8(96, 256, true, &mut rng);
        cleared.set_scales(cleared.get_scales().clone());
        assert!(!cleared.is_q8_symmetric_128() && !cleared.has_q8_scales_f16());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_compacted_symmetric_q8_small_m_nax_parity() {
        use mlx_core::array::DType;
        use std::sync::atomic::Ordering;

        if !unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() } {
            return;
        }

        let mut rng: u64 = 0x51a8_0008_beef_cafe;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (*s >> 32) as u32
        };

        let make_compacted_q8 = |n: i64, k: i64, s: &mut u64| -> QuantizedLinear {
            let n_u32 = (n * (k / 4)) as usize;
            let n_grp = (n * (k / 32)) as usize;
            let w_data: Vec<u32> = (0..n_u32).map(|_| next_u32(s)).collect();
            let s_data: Vec<f32> = (0..n_grp)
                .map(|_| 0.005 + ((next_u32(s) & 0xFF) as f32) * (0.04 / 255.0))
                .collect();
            let weight = MxArray::from_uint32(&w_data, &[n, k / 4]).unwrap();
            let scales = MxArray::from_float32(&s_data, &[n, k / 32])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let biases = scales
                .mul_scalar(-128.0)
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let mut ql = QuantizedLinear::new(
                weight,
                scales,
                Some(biases),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            assert!(ql.try_compact_symmetric_q8_f16().unwrap());
            assert!(ql.is_symmetric_q8());
            assert!(ql.get_biases().is_none());
            ql
        };

        // Cover both `inkling2_q8_sym_matmul_nax_m8_bf16` (N <= 3072) and
        // `inkling2_q8_sym_matmul_nax_m8_n32_bf16` (N > 3072) alongside `nax_bf16`.
        for (label, n, k) in [("m8_n16", 1024i64, 1024i64), ("m8_n32", 4096i64, 1024i64)] {
            let ql = make_compacted_q8(n, k, &mut rng);
            let ref_w_t = ql
                .dequantize_current_weight()
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .transpose(Some(&[1, 0]))
                .unwrap();
            let x_full = MxArray::random_normal(&[1, 16, k], 0.0, 0.25, Some(DType::Float32))
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            x_full.eval();

            let mut out_by_m: std::collections::HashMap<i64, Vec<u16>> =
                std::collections::HashMap::new();
            for m in [1i64, 2, 7, 8, 16] {
                let x = x_full.slice_axis(1, 0, m).unwrap();
                x.eval();
                let before = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                let got = ql.forward(&x).unwrap();
                let after = METAL_SYM_Q8_PREFILL_CALLS.load(Ordering::Relaxed);
                assert!(
                    after > before,
                    "{label} M={m}: compacted symmetric Q8_0 must hit Metal NAX BF16-I/O kernel"
                );
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(got.shape().unwrap().as_ref(), [1, m, n]);

                let want = x.astype(DType::Float32).unwrap().matmul(&ref_w_t).unwrap();
                got.eval();
                want.eval();
                let a = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                let e = want.to_float32().unwrap();
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for (&av, &ev) in a.iter().zip(e.iter()) {
                    assert!(av.is_finite(), "{label} M={m}: non-finite output");
                    let d = f64::from(av - ev);
                    err_sq += d * d;
                    ref_sq += f64::from(ev) * f64::from(ev);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                assert!(nrmse <= 3.5e-3, "{label} M={m}: nrmse={nrmse:.3e} > 3.5e-3");
                out_by_m.insert(m, got.to_uint16_native().unwrap());
            }

            // `m8_bf16`, `m8_n32_bf16`, and `nax_bf16` share identical BK=32 KS=4
            // reduction order -> 0-ULP bit-exact parity across M = 1, 2, 7, 8, 16.
            let m16 = &out_by_m[&16];
            for m in [1i64, 2, 7, 8] {
                let elems = (m * n) as usize;
                assert_eq!(
                    out_by_m[&m].as_slice(),
                    &m16[..elems],
                    "{label} M={m} must be bit-identical to prefix of M=16 NAX kernel"
                );
            }
        }
    }

    #[test]
    fn bf16_gemm_few_matches_matmul() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        for (n, k) in [(1024i64, 1024i64), (1027, 2048)] {
            let w =
                MxArray::random_normal(&[n, k], 0.0, 0.05, Some(mlx_core::array::DType::BFloat16))
                    .unwrap();
            let wt = w.transpose(Some(&[1, 0])).unwrap();
            for rows in [1i64, 3, 6, 8] {
                let x = MxArray::random_normal(
                    &[1, rows, k],
                    0.0,
                    0.25,
                    Some(mlx_core::array::DType::BFloat16),
                )
                .unwrap();
                let got = MxArray::from_handle(
                    unsafe { sys::mlx_bf16_gemm_few_cuda(x.as_raw_ptr(), w.as_raw_ptr()) },
                    "bf16_gemm_few",
                )
                .unwrap();
                let reference = x.matmul(&wt).unwrap();
                got.eval();
                reference.eval();
                let actual = got.to_float32().unwrap();
                let expected = reference.to_float32().unwrap();
                let mut error = 0.0f64;
                let mut norm = 0.0f64;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    error += f64::from(a - e).powi(2);
                    norm += f64::from(e).powi(2);
                }
                let nmse = error / norm.max(f64::MIN_POSITIVE);
                assert!(
                    nmse < 1e-5,
                    "bf16_gemm_few N={n} K={k} M={rows}: NMSE={nmse}"
                );
            }
        }
    }

    #[test]
    fn sdpa_tc_few_cuda_matches_causal() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        let scale = 1.0f32 / 256.0f32.sqrt();
        for (q_len, k_len, cap) in [(8i64, 6219i64, 6400i64), (4, 16, 256), (2, 100, 100)] {
            let q = MxArray::random_normal(
                &[1, 24, q_len, 256],
                0.0,
                0.2,
                Some(mlx_core::array::DType::BFloat16),
            )
            .unwrap();
            let k_buf = MxArray::random_normal(
                &[1, 4, cap, 256],
                0.0,
                0.2,
                Some(mlx_core::array::DType::BFloat16),
            )
            .unwrap();
            let v_buf = MxArray::random_normal(
                &[1, 4, cap, 256],
                0.0,
                0.2,
                Some(mlx_core::array::DType::BFloat16),
            )
            .unwrap();
            // Exercise sliced (non-row-contiguous) KV cache view when cap > k_len.
            let k = k_buf.slice_axis(2, 0, k_len).unwrap();
            let v = v_buf.slice_axis(2, 0, k_len).unwrap();
            let got = MxArray::from_handle(
                unsafe {
                    sys::mlx_sdpa_tc_few_cuda(q.as_raw_ptr(), k.as_raw_ptr(), v.as_raw_ptr(), scale)
                },
                "sdpa_tc_few_cuda",
            )
            .unwrap();
            let reference = mlx_core::array::attention::scaled_dot_product_attention_causal(
                &q,
                &k,
                &v,
                f64::from(scale),
            )
            .unwrap();
            got.eval();
            reference.eval();
            let actual = got.to_float32().unwrap();
            let expected = reference.to_float32().unwrap();
            let mut error = 0.0f64;
            let mut norm = 0.0f64;
            let mut max = 0.0f32;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                error += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
                max = max.max((a - e).abs());
            }
            let nmse = error / norm.max(f64::MIN_POSITIVE);
            assert!(
                nmse < 1e-4 && max < 0.02,
                "sdpa_tc_few Q={q_len} K={k_len}: NMSE={nmse} max={max}"
            );
        }
    }

    #[test]
    fn gdn_replay_cuda_matches_fused_step() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        let dtype = mlx_core::array::DType::BFloat16;
        let f32_dt = mlx_core::array::DType::Float32;
        for (hk, tiled) in [(48i64, 0i32), (16, 1)] {
            let q = MxArray::random_normal(&[1, 8, hk, 128], 0.0, 0.2, Some(dtype)).unwrap();
            let k = MxArray::random_normal(&[1, 8, hk, 128], 0.0, 0.2, Some(dtype)).unwrap();
            let v = MxArray::random_normal(&[1, 8, 48, 128], 0.0, 0.2, Some(dtype)).unwrap();
            let g = MxArray::full(&[1, 8, 48], Either::A(0.9), Some(f32_dt)).unwrap();
            let beta = MxArray::full(&[1, 8, 48], Either::A(0.3), Some(dtype)).unwrap();
            let state = MxArray::random_normal(&[1, 48, 128, 128], 0.0, 0.1, Some(f32_dt)).unwrap();
            let z = MxArray::random_normal(&[1, 5, 48 * 128], 0.0, 0.2, Some(dtype)).unwrap();
            let w = MxArray::ones(&[128], Some(dtype)).unwrap();
            let mut replay_state = std::ptr::null_mut();
            let ok = unsafe {
                sys::mlx_gdn_replay_cuda(
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    g.as_raw_ptr(),
                    beta.as_raw_ptr(),
                    state.as_raw_ptr(),
                    5,
                    tiled,
                    &mut replay_state,
                )
            };
            assert!(ok && !replay_state.is_null());
            let got = MxArray::from_handle(replay_state, "gdn_replay_cuda").unwrap();
            let mut step_out = std::ptr::null_mut();
            let mut step_state = std::ptr::null_mut();
            let ok2 = unsafe {
                sys::mlx_gdn_fused_step_cuda(
                    q.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    k.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    v.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    g.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    beta.slice_axis(1, 0, 5).unwrap().as_raw_ptr(),
                    state.as_raw_ptr(),
                    z.as_raw_ptr(),
                    w.as_raw_ptr(),
                    1e-6,
                    tiled,
                    std::ptr::null_mut(),
                    &mut step_out,
                    &mut step_state,
                )
            };
            assert!(ok2 && !step_state.is_null());
            let _out = MxArray::from_handle(step_out, "gdn_step_out").unwrap();
            let expected = MxArray::from_handle(step_state, "gdn_step_state").unwrap();
            got.eval();
            expected.eval();
            assert_eq!(
                got.to_float32().unwrap().as_ref(),
                expected.to_float32().unwrap().as_ref(),
                "gdn_replay_cuda must be bit-identical to gdn_fused_step_cuda (hk={hk}, tiled={tiled})"
            );
        }
    }

    #[test]
    fn gdn_prepare_cuda_matches_conv_prep() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        let bf16 = mlx_core::array::DType::BFloat16;
        let f32_dt = mlx_core::array::DType::Float32;
        let t = 8i64;
        let qkv = MxArray::random_normal(&[1, t, 10240], 0.0, 0.3, Some(bf16)).unwrap();
        let a = MxArray::random_normal(&[1, t, 48], 0.0, 0.5, Some(bf16)).unwrap();
        let b = MxArray::random_normal(&[1, t, 48], 0.0, 0.5, Some(bf16)).unwrap();
        let conv = MxArray::random_normal(&[10240, 4], 0.0, 0.2, Some(f32_dt)).unwrap();
        let history = MxArray::random_normal(&[3, 10240], 0.0, 0.3, Some(bf16)).unwrap();
        let scale = MxArray::full(&[48], Either::A(-0.5), Some(f32_dt)).unwrap();
        let dt = MxArray::full(&[48], Either::A(0.1), Some(f32_dt)).unwrap();
        let mut outs = [std::ptr::null_mut(); 6];
        let ok = unsafe {
            sys::mlx_gdn_prepare_cuda(
                qkv.as_raw_ptr(),
                a.as_raw_ptr(),
                b.as_raw_ptr(),
                conv.as_raw_ptr(),
                history.as_raw_ptr(),
                scale.as_raw_ptr(),
                dt.as_raw_ptr(),
                true,
                true,
                outs.as_mut_ptr(),
            )
        };
        assert!(ok);
        let pq = MxArray::from_handle(outs[0], "q").unwrap();
        let pk = MxArray::from_handle(outs[1], "k").unwrap();
        let pv = MxArray::from_handle(outs[2], "v").unwrap();
        let pdecay = MxArray::from_handle(outs[3], "decay").unwrap();
        let pbeta = MxArray::from_handle(outs[4], "beta").unwrap();
        let phist = MxArray::from_handle(outs[5], "hist").unwrap();
        MxArray::eval_arrays(&[&pq, &pk, &pv, &pdecay, &pbeta, &phist]).unwrap();

        // Reference via standard ops:
        let win = MxArray::concatenate(&history.reshape(&[1, 3, 10240]).unwrap(), &qkv, 1).unwrap();
        let ref_hist = win
            .slice_axis(1, t, t + 3)
            .unwrap()
            .squeeze(Some(&[0]))
            .unwrap();
        ref_hist.eval();
        assert_eq!(
            phist.to_uint16_native().unwrap(),
            ref_hist.to_uint16_native().unwrap(),
            "next_history must be bit-identical"
        );
        // Reference gates:
        let ax = a.astype(f32_dt).unwrap().add(&dt).unwrap();
        let sp = ax
            .maximum(&MxArray::scalar_float(0.0).unwrap())
            .unwrap()
            .add(
                &ax.abs()
                    .unwrap()
                    .negative()
                    .unwrap()
                    .exp()
                    .unwrap()
                    .add_scalar(1.0)
                    .unwrap()
                    .log()
                    .unwrap(),
            )
            .unwrap();
        let ref_decay = sp.mul(&scale).unwrap().exp().unwrap();
        let ref_beta = Activations::sigmoid(&b.astype(f32_dt).unwrap())
            .unwrap()
            .astype(bf16)
            .unwrap();
        MxArray::eval_arrays(&[&ref_decay, &ref_beta]).unwrap();
        let max_d = pdecay
            .to_float32()
            .unwrap()
            .iter()
            .zip(ref_decay.to_float32().unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let max_b = pbeta
            .to_float32()
            .unwrap()
            .iter()
            .zip(ref_beta.to_float32().unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-5, "decay mismatch: {max_d}");
        assert!(max_b < 1e-2, "beta mismatch: {max_b}");

        // Reference 4-tap depthwise conv + SiLU + norm_qk:
        let win_f32 = win.astype(f32_dt).unwrap();
        let mut conv_acc = MxArray::zeros(&[1, t, 10240], Some(f32_dt)).unwrap();
        for tap in 0..4i64 {
            let x_tap = win_f32.slice_axis(1, tap, tap + t).unwrap();
            let w_tap = conv
                .slice_axis(1, tap, tap + 1)
                .unwrap()
                .reshape(&[1, 1, 10240])
                .unwrap();
            conv_acc = conv_acc.add(&x_tap.mul(&w_tap).unwrap()).unwrap();
        }
        let conv_out = conv_acc.astype(bf16).unwrap();
        let silu = conv_out
            .mul(&Activations::sigmoid(&conv_out).unwrap())
            .unwrap();
        let parts = silu.split_sections(&[2048, 4096], 2).unwrap();
        let ref_v = parts[2].reshape(&[1, t, 48, 128]).unwrap();
        let k_raw = parts[1].reshape(&[1, t, 16, 128]).unwrap();
        let q_raw = parts[0].reshape(&[1, t, 16, 128]).unwrap();
        let w_k = MxArray::full(&[128], Either::A(128.0f64.powf(-0.5)), Some(bf16)).unwrap();
        let w_q = MxArray::full(&[128], Either::A(128.0f64.powf(-1.0)), Some(bf16)).unwrap();
        let ref_k = MxArray::from_handle(
            unsafe { sys::mlx_fast_rms_norm(k_raw.as_raw_ptr(), w_k.as_raw_ptr(), 1e-6) },
            "rms_k",
        )
        .unwrap();
        let ref_q = MxArray::from_handle(
            unsafe { sys::mlx_fast_rms_norm(q_raw.as_raw_ptr(), w_q.as_raw_ptr(), 1e-6) },
            "rms_q",
        )
        .unwrap();
        MxArray::eval_arrays(&[&ref_q, &ref_k, &ref_v]).unwrap();
        for (name, got_a, ref_a) in [("q", &pq, &ref_q), ("k", &pk, &ref_k), ("v", &pv, &ref_v)] {
            let a_v = got_a.to_float32().unwrap();
            let e_v = ref_a.to_float32().unwrap();
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&x, &y) in a_v.iter().zip(e_v.iter()) {
                err += f64::from(x - y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 1e-4, "gdn_prepare_cuda {name} NMSE={nmse}");
        }
    }

    #[test]
    fn kv_store_rows_cuda_in_place_matches_slice_update() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        let bf16 = mlx_core::array::DType::BFloat16;
        let k_buf = MxArray::zeros(&[1, 4, 128, 256], Some(bf16)).unwrap();
        let v_buf = MxArray::zeros(&[1, 4, 128, 256], Some(bf16)).unwrap();
        let k_ref = k_buf.deep_copy().unwrap();
        let v_ref = v_buf.deep_copy().unwrap();
        let k_new = MxArray::random_normal(&[1, 4, 8, 256], 0.0, 0.3, Some(bf16)).unwrap();
        let v_new = MxArray::random_normal(&[1, 4, 8, 256], 0.0, 0.3, Some(bf16)).unwrap();
        MxArray::eval_arrays(&[&k_buf, &v_buf, &k_ref, &v_ref, &k_new, &v_new]).unwrap();

        let dst = [k_buf.as_raw_ptr(), v_buf.as_raw_ptr()];
        let src = [k_new.as_raw_ptr(), v_new.as_raw_ptr()];
        let offsets = [37i32, 37i32];
        let mut out = [std::ptr::null_mut(); 2];
        let ok = unsafe {
            sys::mlx_kv_store_rows(
                2,
                dst.as_ptr(),
                src.as_ptr(),
                offsets.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        assert!(ok && !out[0].is_null() && !out[1].is_null());
        let k_got = MxArray::from_handle(out[0], "k_got").unwrap();
        let v_got = MxArray::from_handle(out[1], "v_got").unwrap();
        unsafe {
            assert!(sys::mlx_array_slice_assign_axis_inplace(
                k_ref.as_raw_ptr(),
                k_new.as_raw_ptr(),
                2,
                37,
                45,
            ));
            assert!(sys::mlx_array_slice_assign_axis_inplace(
                v_ref.as_raw_ptr(),
                v_new.as_raw_ptr(),
                2,
                37,
                45,
            ));
        }
        MxArray::eval_arrays(&[&k_got, &v_got, &k_ref, &v_ref]).unwrap();
        assert_eq!(
            k_got.to_uint16_native().unwrap(),
            k_ref.to_uint16_native().unwrap()
        );
        assert_eq!(
            v_got.to_uint16_native().unwrap(),
            v_ref.to_uint16_native().unwrap()
        );
        assert!(unsafe { sys::mlx_array_aliases(k_got.as_raw_ptr(), k_buf.as_raw_ptr()) });
        assert!(unsafe { sys::mlx_array_aliases(v_got.as_raw_ptr(), v_buf.as_raw_ptr()) });
    }

    #[test]
    fn sdpa_tc_few_d128_masked_cuda_matches_sdpa() {
        if !mlx_core::accelerator::cuda_ops_available() {
            return;
        }
        let bf16 = mlx_core::array::DType::BFloat16;
        let scale = 1.0f32 / 128.0f32.sqrt();
        let q = MxArray::random_normal(&[1, 32, 8, 128], 0.0, 0.2, Some(bf16)).unwrap();
        let k = MxArray::random_normal(&[1, 8, 2056, 128], 0.0, 0.2, Some(bf16)).unwrap();
        let v = MxArray::random_normal(&[1, 8, 2056, 128], 0.0, 0.2, Some(bf16)).unwrap();
        // Unmasked non-causal
        let got_unmasked = MxArray::from_handle(
            unsafe {
                sys::mlx_sdpa_tc_few_masked_cuda(
                    q.as_raw_ptr(),
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    std::ptr::null_mut(),
                    scale,
                    false,
                )
            },
            "sdpa_d128_unmasked",
        )
        .unwrap();
        let ref_unmasked = mlx_core::array::attention::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            f64::from(scale),
            None,
        )
        .unwrap();
        MxArray::eval_arrays(&[&got_unmasked, &ref_unmasked]).unwrap();
        // Masked ring window [1, 1, 8, 2056] bool
        let mut vis = vec![0u8; 8 * 2056];
        for r in 0..8 {
            for c in 0..2056 {
                vis[r * 2056 + c] = u8::from(c >= r && c < 2048 + r);
            }
        }
        let mask = MxArray::from_uint8(&vis, &[1, 1, 8, 2056])
            .unwrap()
            .not_equal(&MxArray::from_uint8(&[0], &[1]).unwrap())
            .unwrap();
        let got_masked = MxArray::from_handle(
            unsafe {
                sys::mlx_sdpa_tc_few_masked_cuda(
                    q.as_raw_ptr(),
                    k.as_raw_ptr(),
                    v.as_raw_ptr(),
                    mask.as_raw_ptr(),
                    scale,
                    false,
                )
            },
            "sdpa_d128_masked",
        )
        .unwrap();
        let ref_masked = mlx_core::array::attention::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            f64::from(scale),
            Some(&mask),
        )
        .unwrap();
        MxArray::eval_arrays(&[&got_masked, &ref_masked]).unwrap();
        for (label, got, expected) in [
            ("unmasked", &got_unmasked, &ref_unmasked),
            ("masked", &got_masked, &ref_masked),
        ] {
            let a = got.to_float32().unwrap();
            let e = expected.to_float32().unwrap();
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&x, &y) in a.iter().zip(e.iter()) {
                err += f64::from(x - y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 1e-4, "sdpa_d128 {label}: NMSE={nmse}");
        }
    }

    #[test]
    fn q4k_verify_matches_naive_and_decode_releases_dense_weight() {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let packed = (0..64)
            .map(|i| 0x0123_4567u32.wrapping_mul(i + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[2, 32]).unwrap();
        let scales = MxArray::from_uint8(&[1u8; 32], &[2, 16]).unwrap();
        let bias_values = vec![half::f16::from_f32(0.01).to_bits(); 4];
        let biases = MxArray::from_float16(&bias_values, &[2, 2]).unwrap();
        let linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        let x = MxArray::random_normal(
            &[1, 8, 256],
            0.0,
            0.1,
            Some(mlx_core::array::DType::BFloat16),
        )
        .unwrap();
        let mode = CString::new("q4k").unwrap();
        let reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    true,
                    32,
                    4,
                    mode.as_ptr(),
                )
            },
            "q4k verify reference",
        )
        .unwrap();
        let got = linear.forward(&x).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let diff = max_abs_diff(&got, &reference);
        assert!(diff < 0.05, "dense Q4_K verify: max abs diff {diff}");

        let decode = linear.forward(&x.slice_axis(1, 0, 1).unwrap()).unwrap();
        decode.eval();
        assert!(!linear.cuda_dense_prefill_resident());
    }

    #[test]
    fn q5k_large_prefill_matches_naive_and_decode_releases_dense_weight() {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return;
        }
        let packed = (0..80)
            .map(|i| 0x0123_4567u32.wrapping_mul(i + 1) ^ 0x5a5a_5a5a)
            .collect::<Vec<_>>();
        let weight = MxArray::from_uint32(&packed, &[2, 40]).unwrap();
        let scales = MxArray::from_uint8(&[1u8; 32], &[2, 16]).unwrap();
        let bias_values = vec![half::f16::from_f32(0.01).to_bits(); 4];
        let biases = MxArray::from_float16(&bias_values, &[2, 2]).unwrap();
        let mut linear = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            5,
            "q5k".to_string(),
        );
        linear.finalize_packed_q_gate_block(1, 1).unwrap();
        let x = MxArray::random_normal(
            &[1, 16, 256],
            0.0,
            0.1,
            Some(mlx_core::array::DType::BFloat16),
        )
        .unwrap();
        let mode = CString::new("q5k").unwrap();
        let reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    true,
                    32,
                    5,
                    mode.as_ptr(),
                )
            },
            "q5k naive reference",
        )
        .unwrap();
        let got = linear.forward(&x).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let diff = max_abs_diff(&got, &reference);
        assert!(
            diff < 0.05,
            "dense prefill vs naive Q5_K: max abs diff {diff}"
        );

        let verify_input = x.slice_axis(1, 0, 8).unwrap();
        let verify_reference = MxArray::from_handle(
            unsafe {
                sys::mlx_quantized_matmul(
                    verify_input.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    true,
                    32,
                    5,
                    mode.as_ptr(),
                )
            },
            "q5k verify reference",
        )
        .unwrap();
        let verify = linear.forward(&verify_input).unwrap();
        assert!(linear.cuda_dense_prefill_resident());
        let verify_diff = max_abs_diff(&verify, &verify_reference);
        assert!(
            verify_diff < 0.05,
            "dense 8-row verify vs naive Q5_K: max abs diff {verify_diff}"
        );

        let decode = linear.forward(&x.slice_axis(1, 0, 1).unwrap()).unwrap();
        decode.eval();
        assert!(!linear.cuda_dense_prefill_resident());
    }
}

mod affine_dtype_tests {
    use super::*;
    use mlx_core::array::DType;

    #[test]
    fn affine_q4_forward_restores_bfloat16_after_additive_bias() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 32]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 4], &[1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits()], &[1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits()], &[1, 1]).unwrap();
        let additive_bias = MxArray::from_float32(&[0.00390625], &[1]).unwrap();

        let raw_handle = unsafe {
            sys::mlx_quantized_matmul(
                input.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                true,
                32,
                4,
                c"affine".as_ptr(),
            )
        };
        let raw = MxArray::from_handle(raw_handle, "test_raw_affine_qmm").unwrap();
        assert_eq!(raw.dtype().unwrap(), DType::Float32);
        let expected = raw
            .add(&additive_bias)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let linear = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            Some(additive_bias),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let actual = linear.forward(&input).unwrap();
        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
        actual.eval();
        expected.eval();
        assert_eq!(
            actual.to_uint16_native().unwrap(),
            expected.to_uint16_native().unwrap(),
            "the additive bias must be applied before the projection-boundary cast"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mixed_affine_qmv_matches_promoted_qmm_with_unrounded_sidecars() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        // FP16 scales deliberately include values BF16 cannot represent.
        // Performance measurements use the recorded agent session, separately.
        for k in [32, 256, 512, 1024, 2048] {
            let n = 24;
            let x: Vec<u16> = (0..k)
                .map(|i| half::bf16::from_f32(((i * 17 % 101) as f32 - 50.0) / 32.0).to_bits())
                .collect();
            let x = MxArray::from_bfloat16(&x, &[1, 1, k]).unwrap();
            let w: Vec<u32> = (0..n * k / 8)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
                .collect();
            let w = MxArray::from_uint32(&w, &[n, k / 8]).unwrap();
            let scales: Vec<u16> = (0..n * k / 32)
                .map(|i| half::f16::from_f32(((i * 7 % 23) as f32 - 11.0) * 0.001003).to_bits())
                .collect();
            let scales = MxArray::from_float16(&scales, &[n, k / 32]).unwrap();
            let biases = scales.mul_scalar(-8.0).unwrap();
            for dtype in [DType::Float16, DType::Float32] {
                let s = scales.astype(dtype).unwrap();
                let b = biases.astype(dtype).unwrap();
                let raw = unsafe {
                    sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        w.as_raw_ptr(),
                        s.as_raw_ptr(),
                        b.as_raw_ptr(),
                        true,
                        32,
                        4,
                        c"affine".as_ptr(),
                    )
                };
                let expected = MxArray::from_handle(raw, "qmm reference")
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let expected_vals = expected.to_float32().unwrap();

                let linear = QuantizedLinear::new(
                    w.clone(),
                    s.clone(),
                    Some(b.clone()),
                    None,
                    32,
                    4,
                    DEFAULT_QUANT_MODE.to_string(),
                );
                let forward_got = linear.forward(&x).unwrap();
                assert_eq!(forward_got.dtype().unwrap(), DType::BFloat16);
                assert_eq!(
                    forward_got.to_float32().unwrap().as_ref(),
                    expected_vals.as_ref()
                );

                for symmetric in [false, true] {
                    let handle = unsafe {
                        sys::mlx_affine_qmv_bf16(
                            x.as_raw_ptr(),
                            w.as_raw_ptr(),
                            s.as_raw_ptr(),
                            if symmetric {
                                std::ptr::null_mut()
                            } else {
                                b.as_raw_ptr()
                            },
                        )
                    };
                    let got = MxArray::from_handle(handle, "mixed qmv test").unwrap();
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    assert_eq!(got.shape().unwrap().to_vec(), vec![1, 1, n]);
                    let got_vals = got.to_float32().unwrap();
                    for (index, (&a, &b)) in got_vals.iter().zip(expected_vals.iter()).enumerate() {
                        assert_eq!(a, b, "K={k} dtype={dtype:?} row={index}");
                    }
                }
            }
        }
    }

    #[test]
    fn affine_q4_forward_preserves_bfloat16_activation_dtype() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 32]).unwrap();
        let weight = MxArray::from_uint32(&[0x8888_8888; 4], &[1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.25).to_bits()], &[1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-2.0).to_bits()], &[1, 1]).unwrap();
        let linear = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );

        let output = linear.forward(&input).unwrap();
        assert_eq!(output.dtype().unwrap(), DType::BFloat16);
    }
}

mod q_gate_block_tests {
    use super::*;

    #[test]
    fn q_gate_block_permutation_is_bijective_for_multiple_heads() {
        let permutation = q_gate_block_permutation(3, 2, 12).unwrap();
        assert_eq!(permutation, vec![0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]);
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..12).collect::<Vec<_>>());

        assert!(q_gate_block_permutation(0, 2, 0).is_err());
        assert!(q_gate_block_permutation(3, 0, 0).is_err());
        assert!(q_gate_block_permutation(3, 2, 11).is_err());
    }

    #[test]
    fn affine_q_gate_block_replaces_every_row_coupled_operand() {
        let h = 3;
        let d = 2;
        let rows = 12i64;
        let permutation = q_gate_block_permutation(h, d, rows).unwrap();
        let weight_values = (0..rows)
            .flat_map(|row| [row as u32 * 10, row as u32 * 10 + 1])
            .collect::<Vec<_>>();
        let scales_values = (0..rows).map(|row| row as f32 + 0.25).collect::<Vec<_>>();
        let quant_bias_values = (0..rows).map(|row| row as f32 + 100.0).collect::<Vec<_>>();
        let bias_values = (0..rows).map(|row| row as f32 + 200.0).collect::<Vec<_>>();

        let weight = MxArray::from_uint32(&weight_values, &[rows, 2]).unwrap();
        let scales = MxArray::from_float32(&scales_values, &[rows, 1]).unwrap();
        let quant_biases = MxArray::from_float32(&quant_bias_values, &[rows, 1]).unwrap();
        let bias = MxArray::from_float32(&bias_values, &[rows]).unwrap();
        let original_ptrs = [
            weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            quant_biases.as_raw_ptr(),
            bias.as_raw_ptr(),
        ];
        let mut linear = QuantizedLinear::new(
            weight,
            scales,
            Some(quant_biases),
            Some(bias),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );

        assert!(linear.finalize_packed_q_gate_block(h, d).unwrap());
        assert!(linear.has_q_gate_block_layout());
        assert_ne!(linear.get_weight().as_raw_ptr(), original_ptrs[0]);
        assert_ne!(linear.get_scales().as_raw_ptr(), original_ptrs[1]);
        assert_ne!(linear.get_biases().unwrap().as_raw_ptr(), original_ptrs[2]);
        assert_ne!(linear.get_bias().unwrap().as_raw_ptr(), original_ptrs[3]);

        let expected_weight = permutation
            .iter()
            .flat_map(|&row| [row as u32 * 10, row as u32 * 10 + 1])
            .collect::<Vec<_>>();
        let expected_scales = permutation
            .iter()
            .map(|&row| row as f32 + 0.25)
            .collect::<Vec<_>>();
        let expected_quant_biases = permutation
            .iter()
            .map(|&row| row as f32 + 100.0)
            .collect::<Vec<_>>();
        let expected_bias = permutation
            .iter()
            .map(|&row| row as f32 + 200.0)
            .collect::<Vec<_>>();
        assert_eq!(
            linear.get_weight().to_uint32().unwrap().to_vec(),
            expected_weight
        );
        assert_eq!(
            linear.get_scales().to_float32().unwrap().to_vec(),
            expected_scales
        );
        assert_eq!(
            linear.get_biases().unwrap().to_float32().unwrap().to_vec(),
            expected_quant_biases
        );
        assert_eq!(
            linear.get_bias().unwrap().to_float32().unwrap().to_vec(),
            expected_bias
        );

        assert!(
            linear.finalize_packed_q_gate_block(h, d).unwrap(),
            "the finalized layout must be idempotent"
        );
    }

    #[test]
    fn q4k_q_gate_block_reorders_different_companion_widths_without_dequantizing() {
        let h = 3;
        let d = 2;
        let rows = 12i64;
        let permutation = q_gate_block_permutation(h, d, rows).unwrap();
        let weight_values = (0..rows)
            .flat_map(|row| [row as u32 * 100, row as u32 * 100 + 1])
            .collect::<Vec<_>>();
        let scales_values = (0..rows)
            .flat_map(|row| {
                [
                    row as u8 * 4,
                    row as u8 * 4 + 1,
                    row as u8 * 4 + 2,
                    row as u8 * 4 + 3,
                ]
            })
            .collect::<Vec<_>>();
        let quant_bias_values = (0..rows)
            .flat_map(|row| [0x3000u16 + row as u16, 0x3400u16 + row as u16])
            .collect::<Vec<_>>();

        let mut linear = QuantizedLinear::new(
            MxArray::from_uint32(&weight_values, &[rows, 2]).unwrap(),
            MxArray::from_uint8(&scales_values, &[rows, 4]).unwrap(),
            Some(MxArray::from_float16(&quant_bias_values, &[rows, 2]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        );

        assert!(linear.finalize_packed_q_gate_block(h, d).unwrap());
        assert!(linear.has_q_gate_block_layout());
        assert_eq!(
            linear.get_weight().dtype().unwrap(),
            mlx_core::array::DType::Uint32
        );
        assert_eq!(
            linear.get_scales().dtype().unwrap(),
            mlx_core::array::DType::Uint8
        );
        assert_eq!(
            linear.get_biases().unwrap().dtype().unwrap(),
            mlx_core::array::DType::Float16
        );

        let expected_weight = permutation
            .iter()
            .flat_map(|&row| [row as u32 * 100, row as u32 * 100 + 1])
            .collect::<Vec<_>>();
        let expected_scales = permutation
            .iter()
            .flat_map(|&row| {
                [
                    row as u8 * 4,
                    row as u8 * 4 + 1,
                    row as u8 * 4 + 2,
                    row as u8 * 4 + 3,
                ]
            })
            .collect::<Vec<_>>();
        let expected_biases = permutation
            .iter()
            .flat_map(|&row| [0x3000u16 + row as u16, 0x3400u16 + row as u16])
            .collect::<Vec<_>>();
        assert_eq!(
            linear.get_weight().to_uint32().unwrap().to_vec(),
            expected_weight
        );
        assert_eq!(
            linear.get_scales().to_uint8().unwrap().to_vec(),
            expected_scales
        );
        assert_eq!(
            linear
                .get_biases()
                .unwrap()
                .to_uint16_native()
                .unwrap()
                .to_vec(),
            expected_biases
        );
    }

    #[test]
    fn q_gate_block_is_noop_for_non_affine_or_incompatible_operands() {
        let weight = MxArray::from_uint32(&[0; 24], &[12, 2]).unwrap();
        let scales = MxArray::from_float32(&[1.0; 12], &[12, 1]).unwrap();
        let biases = MxArray::from_float32(&[0.0; 12], &[12, 1]).unwrap();

        let mut non_affine = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            MXFP4_MODE.to_string(),
        );
        let original = non_affine.get_weight().as_raw_ptr();
        assert!(!non_affine.finalize_packed_q_gate_block(3, 2).unwrap());
        assert!(!non_affine.has_q_gate_block_layout());
        assert_eq!(non_affine.get_weight().as_raw_ptr(), original);

        let mut incompatible = QuantizedLinear::new(
            weight,
            MxArray::from_float32(&[1.0; 11], &[11, 1]).unwrap(),
            Some(biases),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let original = incompatible.get_weight().as_raw_ptr();
        assert!(!incompatible.finalize_packed_q_gate_block(3, 2).unwrap());
        assert!(!incompatible.has_q_gate_block_layout());
        assert_eq!(incompatible.get_weight().as_raw_ptr(), original);
    }
}

mod sym8_tests {
    use super::*;
    use mlx_core::array::DType;
    use std::sync::atomic::Ordering;

    fn gpu_gen() -> i32 {
        unsafe { sys::mlx_gpu_architecture_gen() }
    }

    /// Deterministic pseudo-random integer in `[lo, hi]` (LCG — failures
    /// reproduce exactly). Mirrors the helper in `int8_gemm::tests`.
    fn next_int(state: &mut u64, lo: i32, hi: i32) -> i32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let span = (hi - lo + 1) as u64;
        lo + ((*state >> 33) % span) as i32
    }

    /// Fabricate a synthetic sym8 checkpoint layer: int8 `[N,K]` weight with
    /// integer values in [-127,127] plus positive f32 `[N]` scales, inserted
    /// under `{prefix}.weight` / `{prefix}.scales`.
    fn synth_sym8_params(prefix: &str, n: i64, k: i64, seed: u64) -> HashMap<String, MxArray> {
        let mut state = seed;
        let q: Vec<f32> = (0..n * k)
            .map(|_| next_int(&mut state, -127, 127) as f32)
            .collect();
        let w_i8 = MxArray::from_float32(&q, &[n, k])
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
        let scales: Vec<f32> = (0..n)
            .map(|_| 0.001 + (next_int(&mut state, 1, 1000) as f32) * 1e-5)
            .collect();
        let s_w = MxArray::from_float32(&scales, &[n]).unwrap();
        let mut params = HashMap::new();
        params.insert(format!("{prefix}.weight"), w_i8);
        params.insert(format!("{prefix}.scales"), s_w);
        params
    }

    /// Random bf16 activations `[shape]` in roughly [-2, 2].
    fn synth_x_bf16(shape: &[i64], seed: u64) -> MxArray {
        let mut state = seed;
        let len: i64 = shape.iter().product();
        let v: Vec<f32> = (0..len)
            .map(|_| next_int(&mut state, -2000, 2000) as f32 / 1000.0)
            .collect();
        MxArray::from_float32(&v, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    /// bf16 outputs compared bit-for-bit via the native u16 payload
    /// (no f32 round-trip — see project memory).
    fn assert_bf16_bit_identical(a: &MxArray, b: &MxArray, ctx: &str) {
        a.eval();
        b.eval();
        let av = a.to_uint16_native().unwrap();
        let bv = b.to_uint16_native().unwrap();
        assert_eq!(av.len(), bv.len(), "{ctx}: length mismatch");
        let bad = av.iter().zip(bv.iter()).filter(|(x, y)| x != y).count();
        assert_eq!(bad, 0, "{ctx}: {bad}/{} bf16 words differ", av.len());
    }

    /// GATE (a): M=1 routes the QMV kernel, M=512 routes the GEMM kernel, and
    /// each output is bit-for-bit identical to calling the matching
    /// `int8_gemm` reference op directly with the layer's own operands.
    #[test]
    fn sym8_forward_routes_qmv_at_m1_gemm_at_m512_bit_exact() {
        if gpu_gen() < 17 {
            eprintln!(
                "[sym8] SKIP: gpu gen {} < 17 (int8 kernels need M5+)",
                gpu_gen()
            );
            return;
        }
        let (n, k) = (48i64, 64i64); // K % 16 == 0
        let params = synth_sym8_params("test_layer", n, k, 0x5197_0001);
        let ql = try_build_sym8_quantized_linear(&params, "test_layer")
            .expect("builder must succeed on a well-formed sym8 layer")
            .expect("scales present => Some");
        assert_eq!(ql.mode(), SYM8_MODE);
        let (w_nk, s_w) = ql.sym8_operands().expect("sym8 operands present");
        assert_eq!(
            w_nk.as_raw_ptr(),
            params.get("test_layer.weight").unwrap().as_raw_ptr(),
            "builder must retain the checkpoint-native [N,K] allocation",
        );

        // --- M=1 → QMV ---
        let x1 = synth_x_bf16(&[1, k], 0xaaaa_0001);
        let qmv_before = SYM8_QMV_CALLS.load(Ordering::Relaxed);
        let gemm_before = SYM8_GEMM_CALLS.load(Ordering::Relaxed);
        let y1 = ql.forward(&x1).unwrap();
        assert_eq!(
            SYM8_QMV_CALLS.load(Ordering::Relaxed),
            qmv_before + 1,
            "M=1 must route the QMV kernel"
        );
        assert_eq!(
            SYM8_GEMM_CALLS.load(Ordering::Relaxed),
            gemm_before,
            "M=1 must NOT route the GEMM kernel"
        );
        let y1_ref = int8_gemm::int8_w8a16_qmv_nk(&x1, w_nk, s_w).unwrap();
        assert_bf16_bit_identical(&y1, &y1_ref, "M=1 qmv parity");

        // --- M=2 still QMV (decode-dispatch upper bound) ---
        let x2 = synth_x_bf16(&[2, k], 0xaaaa_0002);
        let qmv_before = SYM8_QMV_CALLS.load(Ordering::Relaxed);
        ql.forward(&x2).unwrap().eval();
        assert_eq!(SYM8_QMV_CALLS.load(Ordering::Relaxed), qmv_before + 1);

        // --- M=3 first GEMM M ---
        let x3 = synth_x_bf16(&[3, k], 0xaaaa_0003);
        let gemm_before = SYM8_GEMM_CALLS.load(Ordering::Relaxed);
        ql.forward(&x3).unwrap().eval();
        assert_eq!(SYM8_GEMM_CALLS.load(Ordering::Relaxed), gemm_before + 1);

        // --- M=512 (prefill, 3-D input [B, S, K]) → GEMM ---
        let x512 = synth_x_bf16(&[4, 128, k], 0xaaaa_0512);
        let qmv_before = SYM8_QMV_CALLS.load(Ordering::Relaxed);
        let gemm_before = SYM8_GEMM_CALLS.load(Ordering::Relaxed);
        let y512 = ql.forward(&x512).unwrap();
        assert_eq!(
            SYM8_GEMM_CALLS.load(Ordering::Relaxed),
            gemm_before + 1,
            "M=512 must route the GEMM kernel"
        );
        assert_eq!(
            SYM8_QMV_CALLS.load(Ordering::Relaxed),
            qmv_before,
            "M=512 must NOT route the QMV kernel"
        );
        assert_eq!(y512.shape().unwrap().to_vec(), vec![4, 128, n]);
        let x512_2d = x512.reshape(&[512, k]).unwrap();
        let y512_ref = int8_gemm::int8_w8a8_matmul_nk(&x512_2d, w_nk, s_w)
            .unwrap()
            .reshape(&[4, 128, n])
            .unwrap();
        assert_bf16_bit_identical(&y512, &y512_ref, "M=512 gemm parity");
    }

    /// Additive linear bias is applied after the int8 kernel.
    #[test]
    fn sym8_forward_applies_linear_bias() {
        if gpu_gen() < 17 {
            eprintln!("[sym8] SKIP: gpu gen {} < 17", gpu_gen());
            return;
        }
        let (n, k) = (32i64, 64i64);
        let params = synth_sym8_params("biased", n, k, 0x5197_0002);
        let weight = params.get("biased.weight").unwrap().clone();
        let scales = params.get("biased.scales").unwrap().clone();
        let bias = synth_x_bf16(&[n], 0xbbbb_0001);
        let ql = QuantizedLinear::new_sym8(weight.clone(), scales.clone(), Some(bias.clone()));
        let x = synth_x_bf16(&[1, k], 0xbbbb_0002);
        let y = ql.forward(&x).unwrap();
        let y_ref = int8_gemm::int8_w8a16_qmv_nk(&x, &weight, &scales)
            .unwrap()
            .add(&bias)
            .unwrap();
        assert_bf16_bit_identical(&y, &y_ref, "bias add parity");
    }

    /// Load-time fail-loud contract: every malformed sym8 layer is an `Err`
    /// (never a silent `None` fallback), while a genuinely-absent sidecar is
    /// `Ok(None)`.
    #[test]
    fn sym8_builder_fail_loud_contract() {
        if gpu_gen() < 17 && !mlx_core::accelerator::cuda_sym8_available() {
            eprintln!(
                "[sym8] SKIP: gpu gen {} < 17 and CUDA SM >= 8.0 unavailable (builder gen-gate untestable)",
                gpu_gen()
            );
            return;
        }
        let (n, k) = (16i64, 32i64);

        // Missing .scales → Ok(None) (bf16-fallback layer in a sym8 checkpoint).
        let mut p = synth_sym8_params("l", n, k, 1);
        p.remove("l.scales");
        assert!(matches!(try_build_sym8_quantized_linear(&p, "l"), Ok(None)));

        // .scales present but .weight missing → Err.
        let mut p = synth_sym8_params("l", n, k, 2);
        p.remove("l.weight");
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Unexpected .biases sidecar → Err.
        let mut p = synth_sym8_params("l", n, k, 3);
        let zeros = vec![0.0f32; n as usize];
        p.insert(
            "l.biases".into(),
            MxArray::from_float32(&zeros, &[n]).unwrap(),
        );
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Non-int8 weight dtype → Err.
        let mut p = synth_sym8_params("l", n, k, 4);
        let w_f = p.get("l.weight").unwrap().astype(DType::Float32).unwrap();
        p.insert("l.weight".into(), w_f);
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // K % 16 != 0 → Err.
        let p = synth_sym8_params("l", n, 24, 5);
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Non-f32 scales dtype → Err.
        let mut p = synth_sym8_params("l", n, k, 6);
        let s_b = p.get("l.scales").unwrap().astype(DType::BFloat16).unwrap();
        p.insert("l.scales".into(), s_b);
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());

        // Scales length != N → Err.
        let mut p = synth_sym8_params("l", n, k, 7);
        let short_scales = vec![0.001f32; (n - 1) as usize];
        p.insert(
            "l.scales".into(),
            MxArray::from_float32(&short_scales, &[n - 1]).unwrap(),
        );
        assert!(try_build_sym8_quantized_linear(&p, "l").is_err());
    }
}

mod fp8_activation_tests {
    use super::*;
    use mlx_core::array::DType;
    use mlx_core::quant::fp8_activation::fp8_fake_quant;

    /// Deterministic LCG float in `[-2, 2]` (failures reproduce exactly).
    fn next_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*state >> 40) & 0xFFFF) as f32 / 65535.0; // [0, 1]
        u * 4.0 - 2.0
    }

    /// MXFP8-quantize a 2D bf16 weight, returning `(packed_weight, uint8 scales)`
    /// (mxfp8 has no biases) — mirrors the embedding-test helper.
    fn quantize_mxfp8(weight: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp8 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
        )
    }

    /// A fresh mxfp8 `QuantizedLinear` over shared (cloned) packed operands, so
    /// the same weights back every instance in one test (`with_input_amax`
    /// consumes `self`, so each variant needs its own struct).
    fn make_mxfp8_linear(w_q: &MxArray, scales: &MxArray) -> QuantizedLinear {
        QuantizedLinear::new(
            w_q.clone(),
            scales.clone(),
            None,
            None,
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            MXFP8_MODE.to_string(),
        )
    }

    /// MXFP4-quantize a 2D bf16 weight, returning `(packed_weight, uint8 E2M1
    /// scales)` (mxfp4 has no biases) — mirrors [`quantize_mxfp8`] with the
    /// mxfp4 mode / group_size / bits. Used to build a NON-mxfp8 projection for
    /// the negative gate test.
    fn quantize_mxfp4(weight: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                MXFP4_GROUP_SIZE,
                MXFP4_BITS,
                c"mxfp4".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp4 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
        )
    }

    /// A fresh mxfp4 `QuantizedLinear` over shared (cloned) packed operands
    /// (`with_input_amax` consumes `self`, so each variant needs its own
    /// struct).
    fn make_mxfp4_linear(w_q: &MxArray, scales: &MxArray) -> QuantizedLinear {
        QuantizedLinear::new(
            w_q.clone(),
            scales.clone(),
            None,
            None,
            MXFP4_GROUP_SIZE,
            MXFP4_BITS,
            MXFP4_MODE.to_string(),
        )
    }

    /// Assert two bf16 outputs are byte-for-byte identical via their native u16
    /// payload (no f32 round-trip — see project memory: an f32 cast can hide a
    /// 1-ULP bf16 divergence).
    fn assert_bf16_bit_identical(a: &MxArray, b: &MxArray, ctx: &str) {
        a.eval();
        b.eval();
        let av = a.to_uint16_native().unwrap();
        let bv = b.to_uint16_native().unwrap();
        assert_eq!(av.len(), bv.len(), "{ctx}: length mismatch");
        let bad = av.iter().zip(bv.iter()).filter(|(x, y)| x != y).count();
        assert_eq!(bad, 0, "{ctx}: {bad}/{} bf16 words differ", av.len());
    }

    fn to_f32(a: &MxArray) -> Vec<f32> {
        a.astype(DType::Float32)
            .expect("astype f32")
            .to_float32()
            .expect("to_float32")
            .to_vec()
    }

    /// Max absolute elementwise difference between two same-shape arrays.
    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        let av = to_f32(a);
        let bv = to_f32(b);
        assert_eq!(av.len(), bv.len(), "shape mismatch in max_abs_diff");
        av.iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The mxfp8 forward fake-quantizes its activation input to per-tensor E4M3
    /// when `input_amax` is set: the output matches a "fake-quant x then the
    /// same matmul" reference, and differs from the `input_amax == None`
    /// (bf16-activation) baseline. Proves Task 4's forward routing.
    #[test]
    fn forward_applies_fp8_fake_quant_when_amax_present() {
        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let mut state = 0x0F80_1234u64;

        // Random bf16 weight [N, K], mxfp8-quantized.
        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp8(&w_bf16);

        // Random bf16 activations [M, K] spanning [-2, 2] so amax=2.0 pushes
        // magnitudes to the top of the E4M3 grid (meaningful quant error).
        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Baseline: input_amax = None (bf16 activations, current behaviour).
        let base = make_mxfp8_linear(&w_q, &scales).forward(&x).unwrap();

        // amax path: forward should fake-quant x internally.
        let got = make_mxfp8_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();

        // Reference: fake-quant x explicitly, then the plain (None) matmul.
        let xq = fp8_fake_quant(&x, 2.0).unwrap();
        let want = make_mxfp8_linear(&w_q, &scales).forward(&xq).unwrap();

        let d_got_want = max_abs_diff(&got, &want);
        assert!(
            d_got_want <= 1e-3,
            "amax forward must equal fake-quant-then-matmul reference; max|Δ|={d_got_want}"
        );

        let d_got_base = max_abs_diff(&got, &base);
        assert!(
            d_got_base > 1e-3,
            "amax path must change the output vs the None baseline; max|Δ|={d_got_base}"
        );
    }

    /// Invariant guard: a projection outside the static-FP8 weight shapes that
    /// erroneously carries a positive `input_amax` must NOT fake-quant — its
    /// forward is byte-identical to `input_amax == None`.
    ///
    /// RED without the `&& admits_static_fp8_activation()` guard.
    #[test]
    fn forward_ignores_input_amax_on_non_mxfp8() {
        let (n, k) = (32i64, 64i64); // k % MXFP4_GROUP_SIZE == 0
        let mut state = 0x4F40_9AB1u64;

        // Random bf16 weight [N, K], mxfp4-quantized (a NON-mxfp8 projection —
        // stands in for the mxfp4 FFN / affine / lm_head paths).
        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp4(&w_bf16);

        // Random bf16 activations [M, K] spanning [-2, 2] so an amax=2.0
        // fake-quant WOULD visibly perturb them if it were (wrongly) applied.
        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Baseline: input_amax = None (bf16 activations).
        let base = make_mxfp4_linear(&w_q, &scales).forward(&x).unwrap();

        // Erroneous amax on a non-mxfp8 mode: the mode guard must ignore it, so
        // forward stays byte-identical to the None baseline.
        let got = make_mxfp4_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();

        assert_bf16_bit_identical(
            &got,
            &base,
            "non-mxfp8 projection with erroneous input_amax must NOT fake-quant",
        );
    }

    /// The calibration tap records the raw `max|x|` for an mxfp8 projection when
    /// the CURRENT thread is armed, bucketed by `amax_key`. A NON-mxfp8
    /// projection records nothing (mode gate), and a disarmed thread records
    /// nothing (arm gate). Proves Task 5's forward tap.
    #[test]
    fn forward_tap_records_max_abs_for_mxfp8() {
        use mlx_core::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        // Serialize against every other test that records into the shared
        // running-max map (this file's tap tests + the calibration module tests).
        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let mut state = 0x7A9_0055u64;

        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp8(&w_bf16);

        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        // Expected max|x| computed from the bf16-rounded values (read back via
        // to_f32), independent of the tap's abs->max->item path.
        let expected = to_f32(&x).iter().map(|v| v.abs()).fold(0.0f32, f32::max);

        // --- mxfp8 + armed thread => records max|x| under amax_key ---
        let key = "layers.0.self_attn.q_proj";
        let lin = make_mxfp8_linear(&w_q, &scales).with_amax_key(Some(key.to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = lin.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        let got = recorded
            .get(key)
            .copied()
            .expect("mxfp8 tap must record under its amax_key");
        assert!(
            (got - expected).abs() <= 1e-4,
            "tapped max|x| {got} vs expected {expected}"
        );
        assert_eq!(recorded.len(), 1, "only the tapped key; got {recorded:?}");

        // --- NON-mxfp8 (mxfp4) armed => records nothing (mode gate) ---
        // --- mxfp8 but thread disarmed => records nothing (arm gate) ---
        let _ = ActivationAmaxCollector::take();
        let (w_q4, scales4) = quantize_mxfp4(&w_bf16);
        let lin4 = make_mxfp4_linear(&w_q4, &scales4)
            .with_amax_key(Some("layers.0.mlp.gate_proj".to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = lin4.forward(&x).unwrap(); // mxfp4 while armed -> skip (mode gate)
        ActivationAmaxCollector::disarm_current_thread();
        let lin8 = make_mxfp8_linear(&w_q, &scales)
            .with_amax_key(Some("layers.0.self_attn.v_proj".to_string()));
        let _ = lin8.forward(&x).unwrap(); // mxfp8 while disarmed -> skip (arm gate)
        let empty = ActivationAmaxCollector::take();
        assert!(
            empty.is_empty(),
            "non-mxfp8 (mode gate) and disarmed-thread (arm gate) must record nothing; got {empty:?}"
        );

        ActivationAmaxCollector::disarm_current_thread();
    }

    /// Affine-quantize a 2D bf16 weight at 8 bits / group 32, returning
    /// `(packed_weight, scales, biases)`.
    fn quantize_affine_8_32(weight: &MxArray) -> (MxArray, MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                32,
                8,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine 8/32 failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
            MxArray::from_handle(out_b, "b").expect("b"),
        )
    }

    /// A fresh affine 8/32 `QuantizedLinear` per call, since the `with_*`
    /// builders consume `self`.
    fn make_affine_8_32_linear(
        w_q: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
    ) -> QuantizedLinear {
        QuantizedLinear::new(
            w_q.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        )
    }

    /// The calibration tap must stay NARROWER than the fake-quant gate: an
    /// affine 8/32 projection CONSUMES an amax (it fake-quants) but must never
    /// PRODUCE one through the tap, or `mlx calibrate` would start rewriting
    /// config.json for unsloth-recipe qwen3_5 checkpoints.
    ///
    /// MUTATION CAUGHT: the tap using `admits_static_fp8_activation()` instead
    /// of `self.mode == MXFP8_MODE`.
    #[test]
    fn forward_tap_ignores_affine_8_32_site() {
        use mlx_core::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % 32 == 0
        let mut state = 0xA1FF_1E32u64;

        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales, biases) = quantize_affine_8_32(&w_bf16);

        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // An `is_activation_fp8_site` key, as the qwen3_5 loader threads onto
        // an attn projection whatever its quant mode.
        let lin = make_affine_8_32_linear(&w_q, &scales, &biases)
            .with_amax_key(Some("layers.0.self_attn.q_proj".to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = lin.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        assert!(
            recorded.is_empty(),
            "an affine 8/32 site must not be tapped; got {recorded:?}"
        );

        // Anti-vacuity: this fixture DOES satisfy the wider fake-quant gate, so
        // the empty map above is the tap's mxfp8 test doing the work.
        let base = make_affine_8_32_linear(&w_q, &scales, &biases)
            .forward(&x)
            .unwrap();
        let quantized = make_affine_8_32_linear(&w_q, &scales, &biases)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();
        let d = max_abs_diff(&quantized, &base);
        assert!(
            d > 1e-3,
            "affine 8/32 must still CONSUME input_amax (fake-quant); max|Δ|={d}"
        );

        ActivationAmaxCollector::disarm_current_thread();
    }

    /// Task 3 (fake-quant suppression while calibrating). An mxfp8 projection
    /// WITH `input_amax = Some(2.0)`:
    ///   * armed => forward SUPPRESSES the fake-quant, so its output is
    ///     bit-identical to the RAW (`input_amax = None`) baseline AND it
    ///     records `max|x|` under its `amax_key` (raw-bf16 measurement);
    ///   * NOT armed => forward fake-quants (differs from the raw baseline).
    ///
    /// This proves a re-calibration on an already-calibrated model measures raw
    /// bf16 (modelopt parity), and that the calibrated fake-quant is unchanged
    /// for normal inference.
    #[test]
    fn forward_suppresses_fake_quant_while_calibrating() {
        use mlx_core::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let mut state = 0x5011_C0DEu64;

        let wv: Vec<f32> = (0..n * k).map(|_| next_f32(&mut state)).collect();
        let w_bf16 = MxArray::from_float32(&wv, &[n, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (w_q, scales) = quantize_mxfp8(&w_bf16);

        let m = 4i64;
        let xv: Vec<f32> = (0..m * k).map(|_| next_f32(&mut state)).collect();
        let x = MxArray::from_float32(&xv, &[m, k])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let expected = to_f32(&x).iter().map(|v| v.abs()).fold(0.0f32, f32::max);

        // Raw baseline: input_amax = None (no fake-quant).
        let base = make_mxfp8_linear(&w_q, &scales).forward(&x).unwrap();

        // input_amax = Some(2.0) but the thread is ARMED -> fake-quant is
        // suppressed, so the output must equal the raw baseline, and the raw
        // max|x| is recorded under amax_key.
        let key = "layers.0.self_attn.o_proj";
        let lin = make_mxfp8_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .with_amax_key(Some(key.to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let got_armed = lin.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();

        assert_bf16_bit_identical(
            &got_armed,
            &base,
            "armed forward must suppress fake-quant -> raw bf16 baseline",
        );
        let rec = recorded
            .get(key)
            .copied()
            .expect("armed mxfp8 forward must record raw max|x|");
        assert!(
            (rec - expected).abs() <= 1e-4,
            "recorded raw max|x| {rec} vs expected {expected}"
        );

        // Same input_amax = Some(2.0) but NOT armed -> forward fake-quants, so
        // it must diverge from the raw baseline (proves the suppression above is
        // the arm flag, not a broken amax path).
        let got_unarmed = make_mxfp8_linear(&w_q, &scales)
            .with_input_amax(Some(2.0))
            .forward(&x)
            .unwrap();
        let d = max_abs_diff(&got_unarmed, &base);
        assert!(
            d > 1e-3,
            "unarmed forward with input_amax must fake-quant (differ from baseline); max|Δ|={d}"
        );

        ActivationAmaxCollector::disarm_current_thread();
    }
}

mod kquant_builder_tests {
    use super::*;
    use mlx_core::array::DType;

    /// A minimal well-typed K-quant group under `{prefix}.*`: uint32 packed
    /// `.weight`, int8 (Q6_K) / uint8 (Q4_K/Q5_K) `.scales`, float16 `.biases`.
    fn kquant_params(prefix: &str, mode: PerLayerMode) -> HashMap<String, MxArray> {
        let scales = match mode {
            PerLayerMode::Q6K => MxArray::from_float32(&[1.0, -1.0, 2.0, -2.0], &[2, 2])
                .unwrap()
                .astype(DType::Int8)
                .unwrap(),
            _ => MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
                .unwrap()
                .astype(DType::Uint8)
                .unwrap(),
        };
        let biases = MxArray::from_float16(
            &[
                half::f16::from_f32(0.5).to_bits(),
                half::f16::from_f32(0.25).to_bits(),
            ],
            &[2, 1],
        )
        .unwrap();
        let weight = MxArray::from_uint32(&[0u32; 2 * 4], &[2, 4]).unwrap();
        HashMap::from([
            (format!("{prefix}.weight"), weight),
            (format!("{prefix}.scales"), scales),
            (format!("{prefix}.biases"), biases),
        ])
    }

    /// The builder installs the mode's fixed (mode string, bits, group_size)
    /// onto the QuantizedLinear — the FFI reads these to drive the two-level
    /// K-quant decode.
    #[test]
    fn kquant_builder_installs_mode_bits_group() {
        for (mode, want_mode, want_bits, want_gs) in [
            (PerLayerMode::Q6K, "q6k", 6, 16),
            (PerLayerMode::Q4K, "q4k", 4, 32),
            (PerLayerMode::Q5K, "q5k", 5, 32),
        ] {
            let p = kquant_params("proj", mode);
            let ql =
                try_build_kquant_quantized_linear(&p, "proj", mode, KQuantLayout::RowMajor, "test")
                    .expect("well-formed K-quant group builds")
                    .expect("scales present => Some");
            assert_eq!(ql.mode(), want_mode);
            assert_eq!(ql.bits(), want_bits);
            assert_eq!(ql.group_size(), want_gs);
            assert!(
                ql.get_biases().is_some(),
                "K-quant carries mandatory .biases"
            );
        }
    }

    /// Fail-loud contract: absent `.scales` => Ok(None) (a bf16 fallback tensor);
    /// a missing `.weight` or the mandatory `.biases` => Err.
    #[test]
    fn kquant_builder_fail_loud_contract() {
        let mut p = kquant_params("l", PerLayerMode::Q6K);
        p.remove("l.scales");
        assert!(matches!(
            try_build_kquant_quantized_linear(
                &p,
                "l",
                PerLayerMode::Q6K,
                KQuantLayout::RowMajor,
                "test"
            ),
            Ok(None)
        ));

        let mut p = kquant_params("l", PerLayerMode::Q4K);
        p.remove("l.weight");
        assert!(
            try_build_kquant_quantized_linear(
                &p,
                "l",
                PerLayerMode::Q4K,
                KQuantLayout::RowMajor,
                "test"
            )
            .is_err()
        );

        let mut p = kquant_params("l", PerLayerMode::Q4K);
        p.remove("l.biases");
        assert!(
            try_build_kquant_quantized_linear(
                &p,
                "l",
                PerLayerMode::Q4K,
                KQuantLayout::RowMajor,
                "test"
            )
            .is_err()
        );
    }
}

/// `tile_kquant_layout`: the Tiled64 repack keeps `forward` value-identical
/// (bit-identical where the row-major route is the same kernel), tags the
/// mode, refuses ineligible shapes, and keeps the whole-tile row operations
/// (`concat_rows`, `slice_rows`, the q/gate block reorder) correct.
mod kquant_tiled_tests {
    use super::*;
    use mlx_core::array::DType;
    use mlx_core::models::quant_dispatch::{KQUANT_TILED_SUFFIX, kquant_untile_rows};

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    /// A random q4k `[n, k]` projection (uint8 (sc, m) scales, f16 (d, dmin)).
    fn q4k(n: i64, k: i64, seed: u32) -> QuantizedLinear {
        let mut st = seed;
        let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|_| (lcg(&mut st) % 48 + 1) as u8)
            .collect();
        let half_scales = [0x2800u16, 0x2c00, 0x3000, 0x3200];
        let biases: Vec<u16> = (0..n * k / 128)
            .map(|_| half_scales[(lcg(&mut st) as usize) % half_scales.len()])
            .collect();
        QuantizedLinear::new(
            MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
            MxArray::from_uint8(&scales, &[n, k / 16]).unwrap(),
            Some(MxArray::from_float16(&biases, &[n, k / 128]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        )
    }

    fn x(m: i64, k: i64, seed: u32) -> MxArray {
        let mut st = seed;
        let bits: Vec<u16> = (0..m * k)
            .map(|_| {
                let v = ((lcg(&mut st) >> 16) as i32 - 32_768) as f32 / 32_768.0;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        MxArray::from_bfloat16(&bits, &[1, m, k]).unwrap()
    }

    fn bits_of(a: &MxArray) -> Vec<u32> {
        a.eval();
        a.astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    fn close(a: &MxArray, b: &MxArray, rel: f32, what: &str) {
        let (a, b) = (bits_of(a), bits_of(b));
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        let peak = b.iter().fold(0f32, |m, &v| m.max(f32::from_bits(v).abs()));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(&p, &q)| (f32::from_bits(p) - f32::from_bits(q)).abs())
            .fold(0f32, f32::max);
        assert!(worst / peak <= rel, "{what}: off by {worst} of peak {peak}");
    }

    fn gpu() -> bool {
        // SAFETY: nullary predicates that catch internally.
        unsafe { mlx_sys::mlx_metal_is_available() || mlx_sys::mlx_cuda_is_available() }
    }

    #[test]
    #[ignore = "isolated environment test for Rust/C++ register-output default agreement"]
    fn prepared_sg8_default_and_optout_predicate() {
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("MLX_KQUANT_REGISTER_OUTPUT", v),
                        None => std::env::remove_var("MLX_KQUANT_REGISTER_OUTPUT"),
                    }
                }
            }
        }
        let _restore = Restore(std::env::var_os("MLX_KQUANT_REGISTER_OUTPUT"));
        // Only the host eligibility predicate is examined here; projection
        // bytes are never evaluated, so no GPU tiling is required.
        let mut exact = q4k(2048, 4096, 0x51a8);
        exact.set_mode_for_test("q4k@t64".to_string());
        let mut wrong_k = q4k(2048, 2048, 0x51a9);
        wrong_k.set_mode_for_test("q4k@t64".to_string());
        let mut wrong_n = q4k(1024, 4096, 0x51aa);
        wrong_n.set_mode_for_test("q4k@t64".to_string());
        for value in [None, Some("1"), Some("0"), Some("invalid")] {
            unsafe {
                match value {
                    Some(v) => std::env::set_var("MLX_KQUANT_REGISTER_OUTPUT", v),
                    None => std::env::remove_var("MLX_KQUANT_REGISTER_OUTPUT"),
                }
            }
            assert_eq!(
                exact.supports_prepared_sg8(),
                value.is_none_or(|v| v == "1")
            );
            assert!(!wrong_k.supports_prepared_sg8());
            assert!(!wrong_n.supports_prepared_sg8());
        }
    }

    /// Metal GPU architecture generation (see `sym8_tests::gpu_gen`).
    fn gpu_gen() -> i32 {
        unsafe { sys::mlx_gpu_architecture_gen() }
    }

    /// Whether the row-major and Tiled64 forwards were verified to dispatch
    /// bit-identical kernels at this M. The pairing is gen-dependent below
    /// the GEMM limit — row-major picks `qmv_wide` only on gen-15+ (qmv
    /// below) and `qmv_sg8` / `qmm_m8_nax` on gen-17+, while the tiled side
    /// always runs `qmv_t64` / `qmv_wide_t64` / its own M = 8 NAX tier — so
    /// gen-17+ (the generation class these asserts were calibrated on) takes
    /// the exact arm; M = 1 and M = 8 differ there too. The CPU reference
    /// is bit-identical on every device.
    fn same_kernel_for_m(m: i64) -> bool {
        if !gpu() {
            return true;
        }
        if unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() } {
            return gpu_gen() >= 17 && m == 64;
        }
        gpu_gen() >= 17 && matches!(m, 3 | 16 | 64)
    }

    /// Tiling and un-tiling round-trip every K-quant mode's three arrays
    /// bit for bit. `.scales` moves in `super_ratio * scale_bytes_per_group`
    /// units and `.biases` in `bias_entries_per_super_block` units; the two
    /// differ for most modes, so a shared unit silently misplaces every
    /// super-block's `d` (or fails on widths the wrong unit does not divide).
    #[test]
    fn tile_and_untile_round_trip_every_kquant_mode() {
        use mlx_core::models::quant_dispatch::test_hooks::mode_to_str;
        use mlx_core::models::quant_dispatch::{KQUANT_MODES, KQuantLayout, kquant_mode_params};
        let (n, k) = (128i64, 512i64);
        for mode in KQUANT_MODES {
            let kq = kquant_mode_params(mode).unwrap();
            let mut st = 0x5eed_0000u32 ^ (mode as u32);
            let weight_cols = k * i64::from(kq.bits) / 32;
            let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
            let bias_cols = k / 256 * i64::from(kq.bias_entries_per_super_block);
            let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
            let scales: Vec<u8> = (0..n * scale_cols).map(|_| lcg(&mut st) as u8).collect();
            let biases: Vec<u16> = (0..n * bias_cols)
                .map(|_| 0x2800 + (lcg(&mut st) % 0x0c00) as u16)
                .collect();
            let row_major = QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
                Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                None,
                kq.group_size,
                kq.bits,
                mode_to_str(mode).to_string(),
            );
            let mut tiled = QuantizedLinear::new(
                row_major.get_weight().clone(),
                row_major.get_scales().clone(),
                row_major.get_biases().cloned(),
                None,
                kq.group_size,
                kq.bits,
                mode_to_str(mode).to_string(),
            );
            assert!(tiled.tile_kquant_layout().unwrap(), "{mode:?} tiles");
            let params = HashMap::from([
                ("p.weight".to_string(), tiled.get_weight().clone()),
                ("p.scales".to_string(), tiled.get_scales().clone()),
                ("p.biases".to_string(), tiled.get_biases().unwrap().clone()),
            ]);
            let (w, s, b) = row_major_kquant_arrays(&params, "p", mode, KQuantLayout::Tiled64)
                .unwrap()
                .unwrap();
            assert_eq!(
                bits_of(&w),
                bits_of(row_major.get_weight()),
                "{mode:?} weight"
            );
            assert_eq!(
                bits_of(&s),
                bits_of(row_major.get_scales()),
                "{mode:?} scales"
            );
            assert_eq!(
                bits_of(b.as_ref().unwrap()),
                bits_of(row_major.get_biases().unwrap()),
                "{mode:?} biases"
            );
        }
    }

    /// `row_major_kquant_arrays` (the un-tile step the MTPLX draft-head
    /// dequantize takes) restores a Tiled64 group's bytes exactly, and is the
    /// identity on a row-major one; `try_build_kquant_quantized_linear_tiled`
    /// builds a `t64` group tiled without recording it for release.
    #[test]
    fn row_major_arrays_untile_a_t64_group_and_the_builder_honours_the_marker() {
        let (n, k) = (128i64, 512i64);
        let row_major = q4k(n, k, 5);
        let mut tiled = q4k(n, k, 5);
        assert!(tiled.tile_kquant_layout().unwrap());
        let as_params = |ql: &QuantizedLinear| -> HashMap<String, MxArray> {
            HashMap::from([
                ("p.weight".to_string(), ql.get_weight().clone()),
                ("p.scales".to_string(), ql.get_scales().clone()),
                ("p.biases".to_string(), ql.get_biases().unwrap().clone()),
            ])
        };
        let tiled_params = as_params(&tiled);
        let (w, s, b) =
            row_major_kquant_arrays(&tiled_params, "p", PerLayerMode::Q4K, KQuantLayout::Tiled64)
                .unwrap()
                .unwrap();
        assert_eq!(bits_of(&w), bits_of(row_major.get_weight()));
        assert_eq!(bits_of(&s), bits_of(row_major.get_scales()));
        assert_eq!(
            bits_of(b.as_ref().unwrap()),
            bits_of(row_major.get_biases().unwrap())
        );
        // Identity on a row-major group.
        let rm_params = as_params(&row_major);
        let (w, _, _) =
            row_major_kquant_arrays(&rm_params, "p", PerLayerMode::Q4K, KQuantLayout::RowMajor)
                .unwrap()
                .unwrap();
        assert_eq!(bits_of(&w), bits_of(row_major.get_weight()));
        // Absent weight → None.
        assert!(
            row_major_kquant_arrays(
                &HashMap::new(),
                "p",
                PerLayerMode::Q4K,
                KQuantLayout::Tiled64
            )
            .unwrap()
            .is_none()
        );

        // Builder under the marker: tiled mode without a permute, the arrays
        // are the map's own (materialized), and the prefix is recorded so the
        // loader releases the map entries like a load-time tile.
        let mut recorded = Vec::new();
        let built = try_build_kquant_quantized_linear_tiled(
            &tiled_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            "test",
            &mut recorded,
        )
        .unwrap()
        .unwrap();
        assert_eq!(recorded, vec!["p".to_string()]);
        assert_eq!(built.mode(), format!("q4k{KQUANT_TILED_SUFFIX}"));
        assert_eq!(bits_of(built.get_weight()), bits_of(tiled.get_weight()));
        // Same forward as the load-time-tiled projection, bit for bit.
        for m in [1i64, 8, 64] {
            let input = x(m, k, 77);
            assert_eq!(
                bits_of(&built.forward(&input).unwrap()),
                bits_of(&tiled.forward(&input).unwrap()),
                "M={m}"
            );
        }
        // The same bytes misdeclared row-major would decode garbage: on a
        // row-major build the mode is bare and the forward differs.
        let misdeclared = try_build_kquant_quantized_linear(
            &tiled_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
        )
        .unwrap()
        .unwrap();
        assert_eq!(misdeclared.mode(), "q4k");
        let input = x(8, k, 78);
        assert_ne!(
            bits_of(&misdeclared.forward(&input).unwrap()),
            bits_of(&tiled.forward(&input).unwrap())
        );
    }

    #[test]
    fn kquant_tiled_builder_honours_preserve_host_backed_policy() {
        let (n, k) = (128i64, 512i64);
        let row_major = q4k(n, k, 9);
        let expect_tiled =
            mlx_core::models::quant_dispatch::kquant_mode_tiled_enabled(PerLayerMode::Q4K);
        let host_params = HashMap::from([
            ("p.weight".to_string(), row_major.get_weight().clone()),
            ("p.scales".to_string(), row_major.get_scales().clone()),
            (
                "p.biases".to_string(),
                row_major.get_biases().unwrap().clone(),
            ),
        ]);

        // Default (`preserve_host_backed = false`): tiles row-major Q4K on Metal & CUDA
        // even when the source arrays start in settled CUDA host memory.
        let mut recorded_default = Vec::new();
        let built_default = try_build_kquant_quantized_linear_tiled_with_host_policy(
            &host_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut recorded_default,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(built_default.is_kquant_tiled(), expect_tiled);
        assert_eq!(recorded_default.len(), usize::from(expect_tiled));

        // `preserve_host_backed = true`: skips tiling on CUDA when the backing storage
        // is already settled on host, keeping it row-major and host-backed.
        let mut recorded_host = Vec::new();
        let built_host = try_build_kquant_quantized_linear_tiled_with_host_policy(
            &host_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut recorded_host,
            true,
        )
        .unwrap()
        .unwrap();
        let skip_for_cuda_host =
            mlx_core::accelerator::host_has_cuda() && row_major.has_settled_cuda_host_storage();
        if skip_for_cuda_host {
            assert!(!built_host.is_kquant_tiled());
            assert!(recorded_host.is_empty());
            assert!(built_host.has_settled_cuda_host_storage());
        } else {
            assert_eq!(built_host.is_kquant_tiled(), expect_tiled);
            assert_eq!(recorded_host.len(), usize::from(expect_tiled));
        }

        // `preserve_host_backed = true` on device-resident weights still tiles on CUDA.
        let mut dev_w = row_major.get_weight().clone();
        let mut dev_s = row_major.get_scales().clone();
        let mut dev_b = row_major.get_biases().unwrap().clone();
        dev_w.promote_cuda_device().unwrap();
        dev_s.promote_cuda_device().unwrap();
        dev_b.promote_cuda_device().unwrap();
        let dev_params = HashMap::from([
            ("p.weight".to_string(), dev_w),
            ("p.scales".to_string(), dev_s),
            ("p.biases".to_string(), dev_b),
        ]);
        let mut recorded_dev = Vec::new();
        let built_dev = try_build_kquant_quantized_linear_tiled_with_host_policy(
            &dev_params,
            "p",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut recorded_dev,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(built_dev.is_kquant_tiled(), expect_tiled);
        assert_eq!(recorded_dev.len(), usize::from(expect_tiled));
    }

    #[test]
    fn tile_tags_mode_and_keeps_forward_values() {
        let (n, k) = (256i64, 1024i64);
        let row_major = q4k(n, k, 11);
        let mut tiled = q4k(n, k, 11);
        assert!(tiled.tile_kquant_layout().unwrap());
        assert!(tiled.is_kquant_tiled());
        assert_eq!(tiled.mode(), format!("q4k{KQUANT_TILED_SUFFIX}"));
        assert!(tiled.tile_kquant_layout().unwrap(), "idempotent");
        assert_eq!(
            tiled.get_weight().shape().unwrap().to_vec(),
            row_major.get_weight().shape().unwrap().to_vec(),
            "the 2-D shape is kept"
        );
        // The bytes moved and untile restores them.
        assert_ne!(bits_of(tiled.get_weight()), bits_of(row_major.get_weight()));
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_weight(), 4).unwrap()),
            bits_of(row_major.get_weight())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_biases().unwrap(), 2).unwrap()),
            bits_of(row_major.get_biases().unwrap())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_scales(), 16).unwrap()),
            bits_of(row_major.get_scales())
        );
        for m in [1i64, 3, 8, 16, 64] {
            let a = x(m, k, 100 + m as u32);
            let ours = tiled.forward(&a).unwrap();
            let reference = row_major.forward(&a).unwrap();
            // The GPU M=3 (qmv_wide) and M>=16 (qmm) routes are the same
            // kernel in both layouts on gen-17+ where the pairing was
            // calibrated; M=1 and M=8 change kernels on the GPU, and the
            // CPU reference is always bit-identical.
            let same_kernel = same_kernel_for_m(m);
            if same_kernel {
                assert_eq!(
                    bits_of(&ours),
                    bits_of(&reference),
                    "M={m}: not bit-identical"
                );
            } else {
                close(&ours, &reference, 3e-2, &format!("M={m}"));
            }
        }
    }

    #[test]
    fn tile_refuses_ineligible_projections() {
        // N % 64 != 0.
        let mut ql = q4k(96, 512, 1);
        assert!(!ql.tile_kquant_layout().unwrap());
        assert_eq!(ql.mode(), "q4k");
        // (K % 256 != 0 exists only for IQ4_NL's 32-value blocks; the C++
        // validator case is in tests/kquant_tiled.rs.)
        // Not a K-quant mode.
        let mut affine = QuantizedLinear::new(
            MxArray::from_uint32(&[0u32; 128 * 64], &[128, 64]).unwrap(),
            MxArray::from_float16(&[0x3c00u16; 128 * 8], &[128, 8]).unwrap(),
            Some(MxArray::from_float16(&[0u16; 128 * 8], &[128, 8]).unwrap()),
            None,
            64,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(!affine.tile_kquant_layout().unwrap());
        assert_eq!(affine.mode(), DEFAULT_QUANT_MODE);
    }

    /// An MLX affine linear with the bf16 companions MLX's `quantize` emits
    /// tiles into the `a<bits>g<group>@t64` K-quant contract (the DFlash2
    /// draft's load path, any tileable shape), keeping its bytes and shapes
    /// and matching the row-major affine forward; the generic arm leaves a
    /// shape under the affine shape rule row-major, and one the kernels do
    /// not carry (group 128) or with f16 companions stays affine.
    #[test]
    fn affine_bf16_tiles_into_the_kquant_contract() {
        let (n, k) = (128i64, 512i64);
        let affine = |group: i32, seed: u32| {
            let mut st = seed;
            let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
            let groups = n * k / i64::from(group);
            let scales: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(0.005 + (lcg(&mut st) % 100) as f32 * 1e-4).to_bits())
                .collect();
            let biases: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(-((lcg(&mut st) % 100) as f32) * 1e-3).to_bits())
                .collect();
            QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
                MxArray::from_bfloat16(&scales, &[n, k / i64::from(group)]).unwrap(),
                Some(MxArray::from_bfloat16(&biases, &[n, k / i64::from(group)]).unwrap()),
                None,
                group,
                4,
                DEFAULT_QUANT_MODE.to_string(),
            )
        };
        let row_major = affine(64, 11);
        let mut tiled = affine(64, 11);
        assert!(
            !tiled.tile_kquant_layout().unwrap(),
            "[128, 512] is under the affine shape rule: the generic arm leaves it row-major"
        );
        assert_eq!(tiled.mode(), DEFAULT_QUANT_MODE);
        assert!(tiled.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(tiled.mode(), "a4g64@t64");
        assert!(tiled.is_kquant_tiled());
        assert_eq!(tiled.get_scales().dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            tiled.get_scales().shape().unwrap().to_vec(),
            row_major.get_scales().shape().unwrap().to_vec()
        );
        // The permutation is exact: untiling restores every array.
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_weight(), 4).unwrap()),
            bits_of(row_major.get_weight())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_scales(), 4).unwrap()),
            bits_of(row_major.get_scales())
        );
        assert_eq!(
            bits_of(&kquant_untile_rows(tiled.get_biases().unwrap(), 4).unwrap()),
            bits_of(row_major.get_biases().unwrap())
        );
        for m in [1i64, 3, 8, 64] {
            let a = x(m, k, 20 + m as u32);
            close(
                &tiled.forward(&a).unwrap(),
                &row_major.forward(&a).unwrap(),
                3e-2,
                &format!("a4g64@t64 vs affine M={m}"),
            );
        }
        let mut wide = affine(128, 12);
        assert!(!wide.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(wide.mode(), DEFAULT_QUANT_MODE);
    }

    #[test]
    fn tiled_row_operations_stay_whole_tile() {
        let k = 512i64;
        let (mut a, mut b) = (q4k(128, k, 3), q4k(192, k, 4));
        let (a_rm, b_rm) = (q4k(128, k, 3), q4k(192, k, 4));
        assert!(a.tile_kquant_layout().unwrap());
        // Mixed layouts never merge.
        assert!(
            a.concat_rows(&b).unwrap().is_none(),
            "tiled + row-major must not merge"
        );
        assert!(b.tile_kquant_layout().unwrap());
        let merged = a
            .concat_rows(&b)
            .unwrap()
            .expect("two tiled projections merge");
        assert!(merged.is_kquant_tiled());
        let merged_rm = a_rm.concat_rows(&b_rm).unwrap().unwrap();
        let xa = x(3, k, 5);
        // M=3 pairs qmv_wide with qmv_wide_t64 on gen-17+ where the
        // pairing was calibrated; older GPUs can run qmv against the tiled
        // wide kernel, which only agrees within tolerance.
        if same_kernel_for_m(3) {
            assert_eq!(
                bits_of(&merged.forward(&xa).unwrap()),
                bits_of(&merged_rm.forward(&xa).unwrap()),
                "merged tiled forward differs"
            );
        } else {
            close(
                &merged.forward(&xa).unwrap(),
                &merged_rm.forward(&xa).unwrap(),
                3e-2,
                "merged tiled forward",
            );
        }
        // 64-aligned slices are valid tiled views, unaligned ones are refused.
        let view = merged.slice_rows(128, 320).unwrap();
        assert!(view.is_kquant_tiled());
        // Same route pairing as the merged assert above.
        if same_kernel_for_m(3) {
            assert_eq!(
                bits_of(&view.forward(&xa).unwrap()),
                bits_of(&b_rm.forward(&xa).unwrap()),
                "tiled slice view differs from its source"
            );
        } else {
            close(
                &view.forward(&xa).unwrap(),
                &b_rm.forward(&xa).unwrap(),
                3e-2,
                "tiled slice view",
            );
        }
        assert!(merged.slice_rows(32, 128).is_err());
        assert!(merged.slice_rows(0, 100).is_err());
    }

    #[test]
    fn tiled_q_gate_block_permutes_whole_tiles() {
        // H=2 heads x D=64 -> 256 rows: the block reorder moves 64-row blocks.
        let (heads, dim, k) = (2, 64, 512i64);
        let n = i64::from(2 * heads * dim);
        let mut tiled = q4k(n, k, 7);
        let mut row_major = q4k(n, k, 7);
        assert!(tiled.tile_kquant_layout().unwrap());
        assert!(tiled.finalize_packed_q_gate_block(heads, dim).unwrap());
        assert!(row_major.finalize_packed_q_gate_block(heads, dim).unwrap());
        let xa = x(3, k, 8);
        // Same M=3 route pairing as `tiled_row_operations_stay_whole_tile`.
        if same_kernel_for_m(3) {
            assert_eq!(
                bits_of(&tiled.forward(&xa).unwrap()),
                bits_of(&row_major.forward(&xa).unwrap()),
                "q/gate block reorder on a tiled projection differs"
            );
        } else {
            close(
                &tiled.forward(&xa).unwrap(),
                &row_major.forward(&xa).unwrap(),
                3e-2,
                "q/gate block reorder on a tiled projection",
            );
        }
        // D % 64 != 0 cannot be expressed as a tile permutation: left native.
        let mut odd = q4k(i64::from(2 * 4 * 32), k, 9);
        assert!(odd.tile_kquant_layout().unwrap());
        assert!(!odd.finalize_packed_q_gate_block(4, 32).unwrap());
        assert!(!odd.has_q_gate_block_layout());
    }

    /// A gated-attention `q_proj` tiled into the affine contract (Qwen3.5's
    /// `[2 * H * 128, hidden]` at 4/64) merges its q/gate block like the
    /// row-major `affine` projection does, and computes the same block order.
    #[test]
    fn tiled_affine_q_gate_block_merges() {
        let (heads, dim, k) = (2, 128, 512i64);
        let n = i64::from(2 * heads * dim);
        let affine = |seed: u32| {
            let mut st = seed;
            let words: Vec<u32> = (0..n * k / 8).map(|_| lcg(&mut st)).collect();
            let groups = n * k / 64;
            let scales: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(0.005 + (lcg(&mut st) % 100) as f32 * 1e-4).to_bits())
                .collect();
            let biases: Vec<u16> = (0..groups)
                .map(|_| half::bf16::from_f32(-((lcg(&mut st) % 100) as f32) * 1e-3).to_bits())
                .collect();
            QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8]).unwrap(),
                MxArray::from_bfloat16(&scales, &[n, k / 64]).unwrap(),
                Some(MxArray::from_bfloat16(&biases, &[n, k / 64]).unwrap()),
                None,
                64,
                4,
                DEFAULT_QUANT_MODE.to_string(),
            )
        };
        let mut row_major = affine(13);
        let mut tiled = affine(13);
        assert!(tiled.tile_kquant_layout_any_shape().unwrap());
        assert_eq!(tiled.mode(), "a4g64@t64");
        assert!(row_major.finalize_packed_q_gate_block(heads, dim).unwrap());
        assert!(
            tiled.finalize_packed_q_gate_block(heads, dim).unwrap(),
            "the tiled affine contract is row-coupled too"
        );
        assert!(tiled.has_q_gate_block_layout() && tiled.is_kquant_tiled());
        for m in [1i64, 3, 8, 64] {
            let a = x(m, k, 30 + m as u32);
            close(
                &tiled.forward(&a).unwrap(),
                &row_major.forward(&a).unwrap(),
                3e-2,
                &format!("a4g64@t64 q/gate block vs affine M={m}"),
            );
        }
        // Odd head_dim: the block reorder is not a tile permutation.
        let mut odd = affine(14);
        assert!(odd.tile_kquant_layout_any_shape().unwrap());
        assert!(!odd.finalize_packed_q_gate_block(8, 32).unwrap());
    }

    /// The GDN `in_proj_ba` case: a 96-row projection cannot tile as is, but
    /// zero-padded to 128 rows it tiles, merges with a tiled 1024-row peer,
    /// and the merged forward reproduces the all-row-major merge on the real
    /// columns while the 32 padding columns are exactly zero — for the M = 1
    /// decode, M = 8 verify and a prefill M.
    #[test]
    fn padded_rows_tile_merge_and_stay_invisible() {
        let (n_qkvz, n_ba, k) = (1024i64, 96i64, 1024i64);
        let (qkvz_rm, ba_rm) = (q4k(n_qkvz, k, 21), q4k(n_ba, k, 22));
        let merged_rm = qkvz_rm.concat_rows(&ba_rm).unwrap().unwrap();

        let (mut qkvz, mut ba) = (q4k(n_qkvz, k, 21), q4k(n_ba, k, 22));
        assert!(qkvz.tile_kquant_layout().unwrap());
        assert!(
            !ba.tile_kquant_layout().unwrap(),
            "96 rows are not whole tiles"
        );
        assert!(ba.tile_kquant_layout_padded().unwrap());
        assert!(ba.is_kquant_tiled());
        assert!(ba.tile_kquant_layout_padded().unwrap(), "idempotent");
        let padded_n = 128i64;
        assert_eq!(ba.get_weight().shape().unwrap().to_vec(), [padded_n, k / 8]);
        assert_eq!(
            ba.get_scales().shape().unwrap().to_vec(),
            [padded_n, k / 16]
        );
        assert_eq!(
            ba.get_biases().unwrap().shape().unwrap().to_vec(),
            [padded_n, k / 128]
        );
        // The appended rows are zero bytes once untiled.
        let untiled = kquant_untile_rows(ba.get_weight(), 4).unwrap();
        let tail = bits_of(&untiled.slice_axis(0, n_ba, padded_n).unwrap());
        assert!(tail.iter().all(|&b| b == 0), "padding codes must be zero");
        assert_eq!(
            bits_of(&untiled.slice_axis(0, 0, n_ba).unwrap()),
            bits_of(ba_rm.get_weight()),
            "the real rows must be untouched"
        );

        let merged = qkvz
            .concat_rows(&ba)
            .unwrap()
            .expect("tiled qkvz + padded tiled ba merge");
        assert!(merged.is_kquant_tiled());
        assert_eq!(
            merged.get_weight().shape().unwrap()[0],
            n_qkvz + padded_n,
            "merged N is the padded width"
        );
        for m in [1i64, 8, 64] {
            let a = x(m, k, 200 + m as u32);
            let out = merged.forward(&a).unwrap();
            assert_eq!(
                out.shape().unwrap().to_vec(),
                [1, m, n_qkvz + padded_n],
                "M={m}: forward returns the padded width"
            );
            let real = out.slice_axis(2, 0, n_qkvz + n_ba).unwrap();
            let pad = out.slice_axis(2, n_qkvz + n_ba, n_qkvz + padded_n).unwrap();
            assert!(
                bits_of(&pad).iter().all(|&b| f32::from_bits(b) == 0.0),
                "M={m}: padding columns must decode to exactly zero"
            );
            let reference = merged_rm.forward(&a).unwrap();
            // Same rule as `tile_tags_mode_and_keeps_forward_values`: the
            // prefill route (and the CPU reference) is the same kernel in
            // both layouts; the GPU M=1 / M=8 routes change kernels.
            if same_kernel_for_m(m) {
                assert_eq!(
                    bits_of(&real),
                    bits_of(&reference),
                    "M={m}: padded+tiled merge differs from the row-major merge"
                );
            } else {
                close(&real, &reference, 3e-2, &format!("M={m}"));
            }
            // The standalone padded ba agrees with its row-major self on the
            // same terms, and its own padding is zero too.
            let ba_out = ba.forward(&a).unwrap();
            let ba_pad = ba_out.slice_axis(2, n_ba, padded_n).unwrap();
            assert!(
                bits_of(&ba_pad).iter().all(|&b| f32::from_bits(b) == 0.0),
                "M={m}: standalone padding columns must be zero"
            );
            let ba_real = ba_out.slice_axis(2, 0, n_ba).unwrap();
            let ba_ref = ba_rm.forward(&a).unwrap();
            if same_kernel_for_m(m) {
                assert_eq!(bits_of(&ba_real), bits_of(&ba_ref), "M={m}: padded ba");
            } else {
                close(&ba_real, &ba_ref, 3e-2, &format!("M={m}: padded ba"));
            }
        }
        // The padded ba is a whole-tile slice view of the merge.
        let view = merged.slice_rows(n_qkvz, n_qkvz + padded_n).unwrap();
        assert!(view.is_kquant_tiled());
        let a = x(3, k, 300);
        assert_eq!(
            bits_of(&view.forward(&a).unwrap()),
            bits_of(&ba.forward(&a).unwrap()),
            "slice view of the padded rows differs from the padded ba"
        );
    }

    /// Build a Q4_K projection whose 8 sub-blocks of every 256-element
    /// super-block carry identical `(sc, m)` pairs (matching Muse-Glimmer 1.5's
    /// 418/418 uniform Q4_K tensors).
    fn build_uniform_q4k(n: i64, k: i64, seed: u32) -> QuantizedLinear {
        let mut st = seed;
        let weight_cols = k / 8;
        let scale_cols = k / 16;
        let bias_cols = k / 128;
        let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
        let nsb = (k / 256) as usize;
        let mut scales = vec![0u8; (n * scale_cols) as usize];
        for row in 0..n as usize {
            for sb in 0..nsb {
                let sc = ((lcg(&mut st) % 62) + 1) as u8;
                let mn = ((lcg(&mut st) % 62) + 1) as u8;
                let base = row * scale_cols as usize + sb * 16;
                for sub in 0..8 {
                    scales[base + sub * 2] = sc;
                    scales[base + sub * 2 + 1] = mn;
                }
            }
        }
        let biases: Vec<u16> = (0..n * bias_cols)
            .map(|_| 0x2c00 + (lcg(&mut st) % 0x0800) as u16)
            .collect();
        QuantizedLinear::new(
            MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
            MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
            Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
            None,
            32,
            4,
            "q4k".to_string(),
        )
    }

    /// Uniform-subblock `q4ku` lossless compaction: detects 100%-uniform
    /// `q4k@t64` weights, drops `scales` to a 1-byte `[1]` sentinel, pre-bakes
    /// `[N, K/128]` Float32 `(d*sc, -dmin*m)` biases, preserves exact
    /// dequantize / take_dequantized_rows / concat_rows / slice_rows /
    /// forward (M=1,2,3,7,8,16,32,40 across BF16, F16, F32) / try_q4k_head_f32
    /// / forward_lanes bitwise invariance, and declines non-uniform `q4k@t64`.
    #[test]
    fn q4k_uniform_compaction_lifecycle_and_parity() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            if !unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() } {
                return Ok(());
            }

            let (n, k) = (256i64, 512i64);
            let rm_a = build_uniform_q4k(n, k, 0xC101);
            let rm_b = build_uniform_q4k(n, k, 0xC102);
            let ref_w_a = rm_a.dequantize_current_weight()?.astype(DType::Float32)?;
            let ref_w_a_t = ref_w_a.transpose(None)?;
            ref_w_a_t.eval();

            let mut ql_a = QuantizedLinear::new(
                rm_a.get_weight().clone(),
                rm_a.get_scales().clone(),
                rm_a.get_biases().cloned(),
                None,
                32,
                4,
                "q4k".to_string(),
            );
            assert!(ql_a.tile_kquant_layout()?);
            assert!(ql_a.is_q4k_uniform(), "uniform q4k@t64 must compact");
            assert_eq!(ql_a.get_scales().shape()?.as_ref(), &[1]);
            assert_eq!(ql_a.get_biases().unwrap().dtype()?, DType::Float32);
            assert_eq!(ql_a.get_biases().unwrap().shape()?.as_ref(), &[n, k / 128]);

            // Non-uniform Q4_K must NOT compact.
            let mut non_uniform = q4k(n, k, 0xC103);
            assert!(non_uniform.tile_kquant_layout()?);
            assert!(!non_uniform.is_q4k_uniform());

            // Dequantize & take_dequantized_rows parity.
            let got_w_a = ql_a.dequantize_current_weight()?.astype(DType::Float32)?;
            close(&got_w_a, &ref_w_a, 1e-2, "q4ku dequantize_current_weight");
            let row_ids = [0u32, 7, 63, 64, 129, 255];
            let got_rows = ql_a
                .take_dequantized_rows(&row_ids)?
                .astype(DType::Float32)?;
            let ref_rows = ref_w_a.take(&MxArray::from_uint32(&row_ids, &[6])?, 0)?;
            close(&got_rows, &ref_rows, 1e-2, "q4ku take_dequantized_rows");

            // Forward parity across M=1,2,3,7,8,16,32,40 (BF16) + F16 + F32 + F32 head.
            let x_all = x(40, k, 0xC104); // shape [1, 40, k]
            let ref_all = x_all.astype(DType::Float32)?.matmul(&ref_w_a_t)?;
            for m in [1i64, 2, 3, 7, 8, 16, 32, 40] {
                let xm = x_all.slice_axis(1, 0, m)?;
                let rm = ref_all.slice_axis(1, 0, m)?;
                let got = ql_a.forward(&xm)?.astype(DType::Float32)?;
                close(&got, &rm, 3e-2, &format!("q4ku bf16 M={m}"));
                if m <= 32 {
                    let f32_out = ql_a
                        .try_q4k_head_f32(&xm)?
                        .expect("q4ku try_q4k_head_f32 must succeed for M=1..=32");
                    assert_eq!(f32_out.dtype()?, DType::Float32);
                    close(&f32_out, &rm, 2e-2, &format!("q4ku f32_head M={m}"));
                }
            }
            for dt in [DType::Float32, DType::Float16] {
                let xm = x_all.slice_axis(1, 0, 5)?.astype(dt)?;
                let got = ql_a.forward(&xm)?;
                assert_eq!(got.dtype()?, dt);
                let rm = xm.astype(DType::Float32)?.matmul(&ref_w_a_t)?;
                close(
                    &got.astype(DType::Float32)?,
                    &rm,
                    2e-2,
                    &format!("q4ku {dt:?}"),
                );
            }

            // Lane-tier bitwise invariance across 1..=4 lanes.
            let x_lanes = x(32, k, 0xC105).reshape(&[4, 8, k])?;
            let mut single = Vec::new();
            for l in 0..4i64 {
                let out = ql_a.forward(&x_lanes.slice_axis(0, l, l + 1)?)?;
                single.push(bits_of(&out));
            }
            for lanes in 2..=4i64 {
                let got = bits_of(&ql_a.forward_lanes(&x_lanes.slice_axis(0, 0, lanes)?)?);
                let row = (8 * n) as usize;
                for l in 0..lanes as usize {
                    assert_eq!(
                        &got[l * row..(l + 1) * row],
                        single[l].as_slice(),
                        "q4ku forward_lanes lanes={lanes} lane={l} must be bit-identical"
                    );
                }
            }

            // concat_rows_deferred & slice_rows preserve q4k_uniform cleanly.
            let mut ql_b = QuantizedLinear::new(
                rm_b.get_weight().clone(),
                rm_b.get_scales().clone(),
                rm_b.get_biases().cloned(),
                None,
                32,
                4,
                "q4k".to_string(),
            );
            assert!(ql_b.tile_kquant_layout()?);
            assert!(ql_b.is_q4k_uniform());

            let mut pending = Vec::new();
            assert!(
                ql_a.concat_rows_deferred(&non_uniform, &mut pending)?
                    .is_none(),
                "mixed uniform + non-uniform merge must decline cleanly"
            );
            let merged = ql_a
                .concat_rows_deferred(&ql_b, &mut pending)?
                .expect("two uniform q4ku projections must merge");
            MxArray::eval_arrays(&pending.iter().collect::<Vec<_>>())?;
            assert!(merged.is_q4k_uniform());
            assert_eq!(merged.get_scales().shape()?.as_ref(), &[1]);
            assert_eq!(merged.get_weight().shape()?.as_ref(), &[2 * n, k / 8]);

            let sliced_a = merged.slice_rows(0, n)?;
            let sliced_b = merged.slice_rows(n, 2 * n)?;
            assert!(sliced_a.is_q4k_uniform() && sliced_b.is_q4k_uniform());
            let xm = x_all.slice_axis(1, 0, 8)?;
            assert_eq!(
                bits_of(&sliced_a.forward(&xm)?),
                bits_of(&ql_a.forward(&xm)?)
            );
            assert_eq!(
                bits_of(&sliced_b.forward(&xm)?),
                bits_of(&ql_b.forward(&xm)?)
            );
            Ok(())
        }
    }

    /// Fused `SwiGLU -> INT8` (`try_swiglu_i8out_int8_prefill`) matches
    /// separate `try_store_epilogue_int8_prefill(Swiglu)` + `PreparedInt8Prefill::try_new`
    /// BIT-FOR-BIT on `(xq, x_sa, x_ysum)` for both non-uniform `q4k@t64` and
    /// uniform `q4ku`, across odd/non-aligned M (`65, 96, 97, 128`) and both
    /// `N = 256` (tail cols in `x_ysum`) and `N = 512`, plus end-to-end
    /// `MLPVariant::forward_store_residual_with_int8` parity!
    #[test]
    fn q4k_int8_prefill_swiglu_i8out_matches_separate_bit_exact() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            if !unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() } {
                return Ok(());
            }

            let k = 512i64;
            for uniform in [false, true] {
                for n in [256i64, 512i64] {
                    let mut up = if uniform {
                        build_uniform_q4k(n, k, 0xD201 + n as u32)
                    } else {
                        q4k(n, k, 0xD201 + n as u32)
                    };
                    assert!(up.tile_kquant_layout()?);
                    assert_eq!(up.is_q4k_uniform(), uniform);

                    for m in [65i64, 96, 97, 128] {
                        let inp = x(m, k, 0xD300 + m as u32);
                        let gate = x(m, n, 0xD400 + m as u32);
                        let pre = PreparedInt8Prefill::try_new(&inp)?
                            .expect("PreparedInt8Prefill must succeed on Metal NAX");

                        let bf16_act = up
                            .try_store_epilogue_int8_prefill(&pre, &gate, StoreEpilogue::Swiglu)?
                            .expect("swiglu bf16 epilogue must succeed");
                        let expected = PreparedInt8Prefill::try_new(&bf16_act)?
                            .expect("separate quantize must succeed");
                        let fused = up
                            .try_swiglu_i8out_int8_prefill(&pre, &gate)?
                            .expect("fused swiglu_i8out must succeed");

                        assert_eq!(fused.orig_shape, expected.orig_shape);
                        assert_eq!(
                            fused.xq.to_int8()?,
                            expected.xq.to_int8()?,
                            "uniform={uniform} N={n} M={m}: xq mismatch"
                        );
                        assert_eq!(
                            bits_of(&fused.x_sa),
                            bits_of(&expected.x_sa),
                            "uniform={uniform} N={n} M={m}: x_sa mismatch"
                        );
                        assert_eq!(
                            bits_of(&fused.x_ysum),
                            bits_of(&expected.x_ysum),
                            "uniform={uniform} N={n} M={m}: x_ysum mismatch"
                        );
                    }
                }
            }

            // End-to-end MLPVariant::forward_store_residual_with_int8 parity (uniform q4ku).
            let (h, inter, m) = (512i64, 512i64, 97i64);
            let mut gate_proj = build_uniform_q4k(inter, h, 0xE101);
            let mut up_proj = build_uniform_q4k(inter, h, 0xE102);
            let mut down_proj = build_uniform_q4k(h, inter, 0xE103);
            assert!(gate_proj.tile_kquant_layout()?);
            assert!(up_proj.tile_kquant_layout()?);
            assert!(down_proj.tile_kquant_layout()?);
            let mlp = MLPVariant::Quantized {
                gate_proj,
                up_proj,
                down_proj,
                gate_up: None,
            };
            let inp = x(m, h, 0xE104);
            let res = x(m, h, 0xE105);
            let got = mlp.forward_store_residual_with_int8(&inp, &res, true)?;
            let expected = mlp.forward_store_residual(&inp, &res)?;
            close(
                &got.astype(DType::Float32)?,
                &expected.astype(DType::Float32)?,
                4e-2,
                "MLPVariant q4ku forward_store_residual_with_int8",
            );
            Ok(())
        }
    }

    /// Regression test (Codex finding #1): uniform `q4ku@t64` with
    /// `MLX_KQUANT_MATRIX_NAX=0` must fail closed on BOTH the lane-tier and
    /// standard tiled routes rather than falling through to legacy `qmm_m8_nax`
    /// with the 1-byte sentinel `scales` buffer.
    #[test]
    fn q4k_uniform_lane_tier_fails_closed_when_matrix_nax_disabled() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            if !unsafe { sys::mlx_metal_is_available() } {
                return Ok(());
            }
            if std::env::var_os("MLX_TEST_Q4KU_LANE_FALLBACK_CHILD").is_none() {
                let exe = std::env::current_exe().map_err(|e| {
                    Error::from_reason(format!("failed to locate test binary: {e}"))
                })?;
                let output = std::process::Command::new(exe)
                    .env("MLX_KQUANT_MATRIX_NAX", "0")
                    .env("MLX_TEST_Q4KU_LANE_FALLBACK_CHILD", "1")
                    .args([
                        "--exact",
                        "models::quantized_linear::kquant_tiled_tests::q4k_uniform_lane_tier_fails_closed_when_matrix_nax_disabled",
                        "--nocapture",
                    ])
                    .output()
                    .map_err(|e| Error::from_reason(format!("child spawn failed: {e}")))?;
                assert!(
                    output.status.success(),
                    "child test failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                return Ok(());
            }

            let (n, k) = (256i64, 512i64);
            let weight = MxArray::zeros(&[n, k / 8], Some(DType::Uint32))?;
            let scales = MxArray::from_uint8(&[0u8], &[1])?;
            let biases = MxArray::zeros(&[n, k / 128], Some(DType::Float32))?;

            // Lane-tier route (M = 16 = 2 * 8) must fail closed, never touching qmm_m8_nax.
            let x16 = MxArray::zeros(&[16, k], Some(DType::BFloat16))?;
            let lane_handle = unsafe {
                sys::mlx_quantized_matmul_lane_tier(
                    x16.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    32,
                    4,
                    c"q4k@t64".as_ptr(),
                )
            };
            if !lane_handle.is_null() {
                let out = MxArray::from_handle(lane_handle, "q4ku_lane_tier_disabled")?;
                let err = MxArray::eval_arrays(&[&out])
                    .expect_err("q4ku lane tier must fail closed when MLX_KQUANT_MATRIX_NAX=0");
                let msg = err.to_string();
                assert!(
                    msg.contains("lane tier") || msg.contains("Uniform q4k@t64"),
                    "unexpected lane-tier error message: {msg}"
                );
            }

            // Plain tiled route (M = 8) must also fail closed cleanly.
            let x8 = MxArray::zeros(&[8, k], Some(DType::BFloat16))?;
            let plain_handle = unsafe {
                sys::mlx_quantized_matmul(
                    x8.as_raw_ptr(),
                    weight.as_raw_ptr(),
                    scales.as_raw_ptr(),
                    biases.as_raw_ptr(),
                    true,
                    32,
                    4,
                    c"q4k@t64".as_ptr(),
                )
            };
            if !plain_handle.is_null() {
                let out = MxArray::from_handle(plain_handle, "q4ku_plain_disabled")?;
                let err = MxArray::eval_arrays(&[&out])
                    .expect_err("q4ku tiled route must fail closed when MLX_KQUANT_MATRIX_NAX=0");
                let msg = err.to_string();
                assert!(
                    msg.contains("Uniform q4k@t64"),
                    "unexpected tiled-route error message: {msg}"
                );
            }
            Ok(())
        }
    }

    /// Regression test: fused uniform `q4ku@t64` argmax declines invalid softcaps,
    /// out-of-range `M > 32`, and multi-split-K shapes, and for `M = 1..=32`
    /// (`col_argmax_p1` at `M = 1..=2`, matrix-tier at `M = 3..=32`) matches
    /// materialized softcapped FP32 logits bit-for-bit, including saturated ties
    /// (`cap = 20.0`, raw logits `200` vs `220` picking the lower token ID both
    /// intra-tile and cross-tile).
    #[test]
    fn q4k_uniform_fused_argmax_gates_m1_m2_and_matches_softcap_ties() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            if !unsafe { sys::mlx_kquant_q4k_matrix_nax_supported() } {
                return Ok(());
            }

            let (n, k) = (256i64, 512i64);
            let mut ql = build_uniform_q4k(n, k, 0xF201);
            assert!(ql.tile_kquant_layout()?);
            assert!(ql.is_q4k_uniform());

            let x_all = x(33, k, 0xF202).reshape(&[33, k])?;
            // M > 32 must return None cleanly.
            assert!(
                ql.try_q4k_head_argmax(&x_all, 0.0)?.is_none(),
                "M=33 cap=0.0 must decline fused argmax"
            );
            assert!(
                ql.try_q4k_head_argmax(&x_all, 20.0)?.is_none(),
                "M=33 cap=20.0 must decline fused argmax"
            );
            // Invalid softcap values must also return None cleanly.
            let x8 = x_all.slice_axis(0, 0, 8)?;
            for bad_cap in [-1.0f32, f32::NAN, f32::INFINITY] {
                assert!(
                    ql.try_q4k_head_argmax(&x8, bad_cap)?.is_none(),
                    "softcap={bad_cap} must decline fused argmax"
                );
            }

            // Small-N split-K shape (N = 64, K = 1024 -> q4k_matrix_splits > 1 on
            // FP32 logits): fused single-split argmax must decline cleanly so
            // K-reduction order matches the FP32 logits route.
            let mut ql_split = build_uniform_q4k(64, 1024, 0xF203);
            assert!(ql_split.tile_kquant_layout()?);
            assert!(ql_split.is_q4k_uniform());
            let x_split = x(16, 1024, 0xF204).reshape(&[16, 1024])?;
            for m in [1i64, 2, 3, 8, 16] {
                let xm = x_split.slice_axis(0, 0, m)?;
                assert!(
                    ql_split.try_q4k_head_f32(&xm)?.is_some(),
                    "N=64 K=1024 M={m} must still support try_q4k_head_f32"
                );
                assert!(
                    ql_split.try_q4k_head_argmax(&xm, 0.0)?.is_none(),
                    "N=64 K=1024 M={m} cap=0.0 must decline fused argmax when K splits > 1"
                );
                assert!(
                    ql_split.try_q4k_head_argmax(&xm, 20.0)?.is_none(),
                    "N=64 K=1024 M={m} cap=20.0 must decline fused argmax when K splits > 1"
                );
            }

            // M = 1..=32 parity against materialized F32 logits + inkling2_lm_head_softcap + argmax.
            for cap in [0.0f32, 20.0f32] {
                for m in [1i64, 2, 3, 7, 8, 16, 17, 24, 32] {
                    let xm = x_all.slice_axis(0, 0, m)?;
                    let got = ql
                        .try_q4k_head_argmax(&xm, cap)?
                        .expect("M=1..=32 uniform q4ku fused argmax must engage");
                    let f32_logits = ql
                        .try_q4k_head_f32(&xm)?
                        .expect("M=1..=32 uniform q4ku try_q4k_head_f32 must succeed");
                    let capped = mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap(
                        &f32_logits,
                        None,
                        n as usize,
                        cap,
                        false,
                    )?;
                    let expected = capped.argmax(-1, Some(false))?.astype(DType::Int32)?;
                    MxArray::eval_arrays(&[&got, &expected])?;
                    assert_eq!(
                        got.to_int32()?.as_ref(),
                        expected.to_int32()?.as_ref(),
                        "q4ku fused argmax mismatch at M={m}, cap={cap}"
                    );
                }
            }

            // Construct exact saturated-tie uniform Q4_K weights:
            // nibbles = 1 (0x1111_1111), d = 1/128 (exact in f16), dmin = 0, m = 0,
            // x = ones(M, 512) -> row dot product = 512 * (sc / 128) = 4 * sc.
            //   sc = 50 -> exact 200.0
            //   sc = 55 -> exact 220.0
            //   sc = 60 -> exact 240.0
            // With cap = 20.0, all three saturate to exact 20.0f so lowest index MUST win!
            let build_exact_rows = |row_scales: &[(usize, u8)]| -> Result<QuantizedLinear> {
                let words = vec![0x1111_1111u32; (n * (k / 8)) as usize];
                let scale_cols = (k / 16) as usize;
                let nsb = (k / 256) as usize;
                let mut scales = vec![0u8; n as usize * scale_cols];
                for &(row, sc) in row_scales {
                    for sb in 0..nsb {
                        let base = row * scale_cols + sb * 16;
                        for sub in 0..8 {
                            scales[base + sub * 2] = sc;
                            scales[base + sub * 2 + 1] = 0;
                        }
                    }
                }
                let d_bits = half::f16::from_f32(1.0 / 128.0).to_bits();
                let mut biases = vec![0u16; (n * (k / 128)) as usize];
                for row in 0..n as usize {
                    for sb in 0..nsb {
                        biases[row * (k / 128) as usize + sb * 2] = d_bits;
                        biases[row * (k / 128) as usize + sb * 2 + 1] = 0;
                    }
                }
                let mut proj = QuantizedLinear::new(
                    MxArray::from_uint32(&words, &[n, k / 8])?,
                    MxArray::from_uint8(&scales, &[n, k / 16])?,
                    Some(MxArray::from_float16(&biases, &[n, k / 128])?),
                    None,
                    32,
                    4,
                    "q4k".to_string(),
                );
                assert!(proj.tile_kquant_layout()?);
                assert!(proj.is_q4k_uniform());
                Ok(proj)
            };

            let x_ones_32 = MxArray::ones(&[32, k], Some(DType::BFloat16))?;
            // Case 1: intra-tile + cross-tile tie (col 17 = 200, col 29 = 220, col 149 = 240).
            // Case 2: cross-tile-only tie (col 17 = 200, col 149 = 220).
            for (label, rows, expected_raw, expected_capped) in [
                (
                    "intra+cross-tile",
                    &[(17usize, 50u8), (29, 55), (149, 60)][..],
                    149i32,
                    17i32,
                ),
                (
                    "cross-tile",
                    &[(17usize, 50u8), (149, 55)][..],
                    149i32,
                    17i32,
                ),
            ] {
                let tie_ql = build_exact_rows(rows)?;
                for m in [1i64, 2, 3, 16, 32] {
                    let xm = x_ones_32.slice_axis(0, 0, m)?;
                    let raw_ids = tie_ql
                        .try_q4k_head_argmax(&xm, 0.0)?
                        .expect("raw argmax must engage");
                    let cap_ids = tie_ql
                        .try_q4k_head_argmax(&xm, 20.0)?
                        .expect("softcap argmax must engage");
                    let f32_logits = tie_ql
                        .try_q4k_head_f32(&xm)?
                        .expect("f32 logits must succeed");
                    let capped_ref = mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap(
                        &f32_logits,
                        None,
                        n as usize,
                        20.0,
                        false,
                    )?
                    .argmax(-1, Some(false))?
                    .astype(DType::Int32)?;
                    MxArray::eval_arrays(&[&raw_ids, &cap_ids, &capped_ref])?;

                    assert_eq!(
                        raw_ids.to_int32()?.as_ref(),
                        vec![expected_raw; m as usize].as_slice(),
                        "{label} M={m} cap=0.0 must pick highest pre-cap logit"
                    );
                    assert_eq!(
                        cap_ids.to_int32()?.as_ref(),
                        vec![expected_capped; m as usize].as_slice(),
                        "{label} M={m} cap=20.0 must break saturated tie by lowest index"
                    );
                    assert_eq!(
                        cap_ids.to_int32()?.as_ref(),
                        capped_ref.to_int32()?.as_ref(),
                        "{label} M={m} cap=20.0 must match materialized softcap argmax"
                    );
                }
            }
            Ok(())
        }
    }

    /// Regression test (Codex Round 2 Finding #1): on CUDA, `Q4_K` and `Q4_KU`
    /// (`Tiled64`) zero-DRAM argmax (`try_q4k_head_argmax`) must agree 100%
    /// bit-exact with `argmax(softcap(forward_logits_keep_f32(&x)))` across
    /// BOTH sides of the 4-row dispatch boundary (`M = 1, 2, 4, 5, 8, 16, 32`),
    /// both `softcap = 0.0` and `softcap = 20.0`, deliberate BF16 ties (`1.0`
    /// at a lower token ID vs `1.001953125` at a higher token ID), and
    /// saturated softcap ties.
    #[test]
    fn cuda_q4k_and_q4ku_head_argmax_matches_f32_logits_parity() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        let (n, k) = (256i64, 512i64);
        let ms = [1i64, 2, 4, 5, 8, 16, 32];
        let caps = [0.0f32, 20.0f32];

        // Build both non-uniform Q4_K@t64 and uniform Q4_KU@t64 random weights.
        let build_non_uniform_q4k = |seed: u32| -> Result<QuantizedLinear> {
            let mut st = seed;
            let words: Vec<u32> = (0..(n * (k / 8)) as usize).map(|_| lcg(&mut st)).collect();
            let scales: Vec<u8> = (0..(n * (k / 16)) as usize)
                .map(|_| ((lcg(&mut st) % 62) + 1) as u8)
                .collect();
            let biases: Vec<u16> = (0..(n * (k / 128)) as usize)
                .map(|_| 0x2c00 + (lcg(&mut st) % 0x0800) as u16)
                .collect();
            let mut ql = QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8])?,
                MxArray::from_uint8(&scales, &[n, k / 16])?,
                Some(MxArray::from_float16(&biases, &[n, k / 128])?),
                None,
                32,
                4,
                "q4k".to_string(),
            );
            assert!(ql.tile_kquant_layout()?);
            assert!(!ql.is_q4k_uniform(), "expected non-uniform Q4_K@t64");
            Ok(ql)
        };

        let mut ql_uniform = build_uniform_q4k(n, k, 0xC401);
        assert!(ql_uniform.tile_kquant_layout()?);
        assert!(ql_uniform.is_q4k_uniform(), "expected uniform Q4_KU@t64");
        let ql_general = build_non_uniform_q4k(0xC402)?;

        let x_all = x(32, k, 0xC403).reshape(&[32, k])?;
        for (variant, ql) in [("q4k", ql_general), ("q4ku", ql_uniform)] {
            let w_ref_t = ql
                .dequantize_current_weight()?
                .astype(DType::Float32)?
                .transpose(Some(&[1, 0]))?;
            let head = LinearProj::Quantized(ql);

            for m in ms {
                let xm = x_all.slice_axis(0, 0, m)?;
                let f32_logits = head.forward_logits_keep_f32(&xm)?;
                assert_eq!(
                    f32_logits.dtype()?,
                    DType::Float32,
                    "CUDA {variant} M={m}: forward_logits_keep_f32 must stay Float32"
                );
                // Numerical sanity against dequantized FP32 matmul.
                let ref_logits = xm.astype(DType::Float32)?.matmul(&w_ref_t)?;
                MxArray::eval_arrays(&[&f32_logits, &ref_logits])?;
                let got_v = f32_logits.to_float32()?;
                let ref_v = ref_logits.to_float32()?;
                let (mut err_sq, mut ref_sq) = (0.0f64, 0.0f64);
                for (&g, &r) in got_v.iter().zip(ref_v.iter()) {
                    assert!(g.is_finite(), "CUDA {variant} M={m}: non-finite logit {g}");
                    err_sq += f64::from(g - r).powi(2);
                    ref_sq += f64::from(r).powi(2);
                }
                let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
                // `dequantize_current_weight()` returns BF16 (~2.2e-3 RMS quantization
                // noise), whereas `forward_logits_keep_f32` accumulates exact FP32.
                assert!(
                    nrmse < 5e-3,
                    "CUDA {variant} M={m}: FP32 logits NRMSE={nrmse:.3e} too large"
                );

                for cap in caps {
                    let got_ids = head
                        .try_q4k_head_argmax(&xm, cap)?
                        .expect("CUDA Q4_K/Q4_KU try_q4k_head_argmax must engage");
                    let capped = mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap(
                        &f32_logits,
                        None,
                        n as usize,
                        cap,
                        false,
                    )?;
                    let want_ids = capped.argmax(-1, Some(false))?.astype(DType::Int32)?;
                    let want_fused_ids =
                        mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap_argmax(
                            &f32_logits,
                            None,
                            n as usize,
                            cap,
                            false,
                        )?;
                    MxArray::eval_arrays(&[&got_ids, &want_ids, &want_fused_ids])?;
                    assert_eq!(
                        got_ids.to_int32()?.as_ref(),
                        want_ids.to_int32()?.as_ref(),
                        "CUDA {variant} random M={m} cap={cap}: argmax vs softcap(f32_logits).argmax mismatch"
                    );
                    assert_eq!(
                        got_ids.to_int32()?.as_ref(),
                        want_fused_ids.to_int32()?.as_ref(),
                        "CUDA {variant} random M={m} cap={cap}: argmax vs softcap_argmax(f32_logits) mismatch"
                    );
                }
            }
        }

        // Deliberate BF16 tie:
        //   - lower token ID `17` has exact FP32 logit `1.0` (= 512 / 512)
        //   - higher token ID `high_id` (`29` intra-tile or `149` cross-tile)
        //     has exact FP32 logit `1.001953125` (= 513 / 512)
        // Both round to `1.0` in BF16 (so a BF16-rounded logits path would
        // break the tie to `17`), whereas true FP32 logits and fused argmax
        // must both pick `high_id` for both `cap = 0.0` and `cap = 20.0`.
        const HIGH_LOGIT: f32 = 513.0 / 512.0;
        assert_eq!(
            half::bf16::from_f32(1.0).to_bits(),
            half::bf16::from_f32(HIGH_LOGIT).to_bits(),
            "test precondition: 1.0 and 513/512 must tie in BF16"
        );

        let build_bf16_tie_head = |uniform: bool, high_id: usize| -> Result<LinearProj> {
            let weight_cols = (k / 8) as usize;
            let scale_cols = (k / 16) as usize;
            let bias_cols = (k / 128) as usize;
            let nsb = (k / 256) as usize;
            let mut words = vec![0x1111_1111u32; n as usize * weight_cols];
            // Bump exactly one nibble of `high_id` from 1 to 2 -> sum = 513/512 = 1.001953125.
            words[high_id * weight_cols] = 0x1111_1112u32;

            let mut scales = vec![0u8; n as usize * scale_cols];
            for &row in &[17usize, high_id] {
                for sb in 0..nsb {
                    let base = row * scale_cols + sb * 16;
                    for sub in 0..8 {
                        scales[base + sub * 2] = 1;
                        scales[base + sub * 2 + 1] = 0;
                    }
                }
            }
            if !uniform {
                // Force non-uniform Q4_K@t64 on unused row 0 with dot = 0.75 < 1.0.
                for sb in 0..nsb {
                    let base = sb * 16;
                    for sub in 0..8 {
                        scales[base + sub * 2] = if sub % 2 == 0 { 1 } else { 2 };
                        scales[base + sub * 2 + 1] = 0;
                    }
                }
            }

            let d_row = half::f16::from_f32(1.0 / 512.0).to_bits();
            let d_row0 = half::f16::from_f32(1.0 / 1024.0).to_bits();
            let mut biases = vec![0u16; n as usize * bias_cols];
            for row in 0..n as usize {
                let d_bits = if !uniform && row == 0 { d_row0 } else { d_row };
                for sb in 0..nsb {
                    biases[row * bias_cols + sb * 2] = d_bits;
                    biases[row * bias_cols + sb * 2 + 1] = 0;
                }
            }

            let mut ql = QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8])?,
                MxArray::from_uint8(&scales, &[n, k / 16])?,
                Some(MxArray::from_float16(&biases, &[n, k / 128])?),
                None,
                32,
                4,
                "q4k".to_string(),
            );
            assert!(ql.tile_kquant_layout()?);
            assert_eq!(ql.is_q4k_uniform(), uniform);
            Ok(LinearProj::Quantized(ql))
        };

        let x_ones = MxArray::ones(&[32, k], Some(DType::BFloat16))?;
        for (variant, uniform) in [("q4k", false), ("q4ku", true)] {
            for (tie_kind, high_id) in [("intra-tile", 29usize), ("cross-tile", 149usize)] {
                let head = build_bf16_tie_head(uniform, high_id)?;
                for m in ms {
                    let xm = x_ones.slice_axis(0, 0, m)?;
                    let f32_logits = head.forward_logits_keep_f32(&xm)?;
                    assert_eq!(f32_logits.dtype()?, DType::Float32);
                    f32_logits.eval();
                    let lv = f32_logits.to_float32()?;
                    for r in 0..m as usize {
                        assert_eq!(
                            lv[r * n as usize + 17].to_bits(),
                            1.0f32.to_bits(),
                            "CUDA {variant} {tie_kind} M={m} r={r}: row 17 must be exact 1.0"
                        );
                        assert_eq!(
                            lv[r * n as usize + high_id].to_bits(),
                            HIGH_LOGIT.to_bits(),
                            "CUDA {variant} {tie_kind} M={m} r={r}: row {high_id} must be exact 513/512"
                        );
                    }

                    for cap in caps {
                        let got_ids = head
                            .try_q4k_head_argmax(&xm, cap)?
                            .expect("CUDA BF16-tie try_q4k_head_argmax must engage");
                        let capped = mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap(
                            &f32_logits,
                            None,
                            n as usize,
                            cap,
                            false,
                        )?;
                        let want_ids = capped.argmax(-1, Some(false))?.astype(DType::Int32)?;
                        MxArray::eval_arrays(&[&got_ids, &want_ids])?;
                        let expected = vec![high_id as i32; m as usize];
                        assert_eq!(
                            got_ids.to_int32()?.as_ref(),
                            expected.as_slice(),
                            "CUDA {variant} {tie_kind} M={m} cap={cap}: fused argmax must pick 1.001953125 (token {high_id}) over 1.0 (token 17)"
                        );
                        assert_eq!(
                            want_ids.to_int32()?.as_ref(),
                            expected.as_slice(),
                            "CUDA {variant} {tie_kind} M={m} cap={cap}: softcap(f32_logits).argmax must pick 1.001953125 (token {high_id}) over 1.0 (token 17)"
                        );
                    }
                }
            }
        }

        // Saturated softcap tie: row 17 = 400.0, row 149 = 440.0.
        // At cap = 0.0 -> 149 wins; at cap = 20.0 -> both saturate to 20*tanh(20) so 17 wins.
        let build_saturated_tie_head = |uniform: bool| -> Result<LinearProj> {
            let weight_cols = (k / 8) as usize;
            let scale_cols = (k / 16) as usize;
            let bias_cols = (k / 128) as usize;
            let nsb = (k / 256) as usize;
            let words = vec![0x1111_1111u32; n as usize * weight_cols];
            let mut scales = vec![0u8; n as usize * scale_cols];
            for &(row, sc) in &[(17usize, 50u8), (149usize, 55u8)] {
                for sb in 0..nsb {
                    let base = row * scale_cols + sb * 16;
                    for sub in 0..8 {
                        scales[base + sub * 2] = sc;
                        scales[base + sub * 2 + 1] = 0;
                    }
                }
            }
            if !uniform {
                for sb in 0..nsb {
                    let base = sb * 16;
                    for sub in 0..8 {
                        scales[base + sub * 2] = if sub % 2 == 0 { 1 } else { 2 };
                        scales[base + sub * 2 + 1] = 0;
                    }
                }
            }
            // d = 1/64 -> 512 * sc / 64 = 8 * sc (sc=50 -> 400.0, sc=55 -> 440.0).
            let d_bits = half::f16::from_f32(1.0 / 64.0).to_bits();
            let mut biases = vec![0u16; n as usize * bias_cols];
            for row in 0..n as usize {
                for sb in 0..nsb {
                    biases[row * bias_cols + sb * 2] = d_bits;
                    biases[row * bias_cols + sb * 2 + 1] = 0;
                }
            }
            let mut ql = QuantizedLinear::new(
                MxArray::from_uint32(&words, &[n, k / 8])?,
                MxArray::from_uint8(&scales, &[n, k / 16])?,
                Some(MxArray::from_float16(&biases, &[n, k / 128])?),
                None,
                32,
                4,
                "q4k".to_string(),
            );
            assert!(ql.tile_kquant_layout()?);
            assert_eq!(ql.is_q4k_uniform(), uniform);
            Ok(LinearProj::Quantized(ql))
        };

        for (variant, uniform) in [("q4k", false), ("q4ku", true)] {
            let head = build_saturated_tie_head(uniform)?;
            for m in ms {
                let xm = x_ones.slice_axis(0, 0, m)?;
                let f32_logits = head.forward_logits_keep_f32(&xm)?;
                assert_eq!(f32_logits.dtype()?, DType::Float32);
                for &(cap, want_tok) in &[(0.0f32, 149i32), (20.0f32, 17i32)] {
                    let got_ids = head
                        .try_q4k_head_argmax(&xm, cap)?
                        .expect("CUDA saturated-tie try_q4k_head_argmax must engage");
                    let capped = mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap(
                        &f32_logits,
                        None,
                        n as usize,
                        cap,
                        false,
                    )?;
                    let want_ids = capped.argmax(-1, Some(false))?.astype(DType::Int32)?;
                    MxArray::eval_arrays(&[&got_ids, &want_ids])?;
                    let expected = vec![want_tok; m as usize];
                    assert_eq!(
                        got_ids.to_int32()?.as_ref(),
                        expected.as_slice(),
                        "CUDA {variant} saturated-tie M={m} cap={cap}: fused argmax mismatch"
                    );
                    assert_eq!(
                        want_ids.to_int32()?.as_ref(),
                        expected.as_slice(),
                        "CUDA {variant} saturated-tie M={m} cap={cap}: softcap(f32_logits).argmax mismatch"
                    );
                }
            }
        }

        Ok(())
    }

    /// Regression test (Codex finding #3): zero-width `K == 0` (and `N == 0`)
    /// uniform `q4ku@t64` operands must be rejected cleanly on BOTH Metal and
    /// CPU without hitting `x.size() / K` integer divide-by-zero.
    #[test]
    fn q4k_uniform_zero_width_k_rejected_without_divide_by_zero() -> Result<()> {
        #[cfg(target_os = "macos")]
        if !unsafe { sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let check_current_device = |tag: &str| -> Result<()> {
            // M = 4, N = 64, K = 0
            for dt in [DType::BFloat16, DType::Float32] {
                let x_empty = MxArray::zeros(&[4, 0], Some(dt))?;
                let w_empty = MxArray::zeros(&[64, 0], Some(DType::Uint32))?;
                let s_sentinel = MxArray::from_uint8(&[0u8], &[1])?;
                let b_empty = MxArray::zeros(&[64, 0], Some(DType::Float32))?;
                let ptr = unsafe {
                    sys::mlx_quantized_matmul(
                        x_empty.as_raw_ptr(),
                        w_empty.as_raw_ptr(),
                        s_sentinel.as_raw_ptr(),
                        b_empty.as_raw_ptr(),
                        true,
                        32,
                        4,
                        c"q4k@t64".as_ptr(),
                    )
                };
                assert!(
                    ptr.is_null(),
                    "{tag} ({dt:?}): K == 0 uniform q4k@t64 must be rejected cleanly"
                );
            }

            // M = 4, N = 0, K = 256
            let x_ok = MxArray::zeros(&[4, 256], Some(DType::BFloat16))?;
            let w_zero_n = MxArray::zeros(&[0, 32], Some(DType::Uint32))?;
            let s_sentinel = MxArray::from_uint8(&[0u8], &[1])?;
            let b_zero_n = MxArray::zeros(&[0, 2], Some(DType::Float32))?;
            let ptr = unsafe {
                sys::mlx_quantized_matmul(
                    x_ok.as_raw_ptr(),
                    w_zero_n.as_raw_ptr(),
                    s_sentinel.as_raw_ptr(),
                    b_zero_n.as_raw_ptr(),
                    true,
                    32,
                    4,
                    c"q4k@t64".as_ptr(),
                )
            };
            assert!(
                ptr.is_null(),
                "{tag}: N == 0 uniform q4k@t64 must be rejected cleanly"
            );
            Ok(())
        };

        if std::env::var_os("MLX_TEST_Q4KU_ZERO_K_CPU_CHILD").is_some() {
            unsafe { sys::mlx_set_default_device(0) };
            return check_current_device("CPU");
        }

        // Verify on default device (Metal GPU on macOS).
        check_current_device("default")?;

        // Also verify explicitly on CPU in an isolated child process so sibling
        // parallel tests never observe a mutated default device.
        let exe = std::env::current_exe()
            .map_err(|e| Error::from_reason(format!("failed to locate test binary: {e}")))?;
        let output = std::process::Command::new(exe)
            .env("MLX_TEST_Q4KU_ZERO_K_CPU_CHILD", "1")
            .args([
                "--exact",
                "models::quantized_linear::kquant_tiled_tests::q4k_uniform_zero_width_k_rejected_without_divide_by_zero",
                "--nocapture",
            ])
            .output()
            .map_err(|e| Error::from_reason(format!("CPU child spawn failed: {e}")))?;
        assert!(
            output.status.success(),
            "CPU child test failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    /// Regression test (Codex Round-2 finding #1): uniform `q4ku@t64` INT8
    /// prefill residual, SwiGLU, and `swiglu_i8out` epilogues must prepare
    /// strided or misaligned BF16 `aux` views BEFORE binding the compute
    /// pipeline state, matching an aligned contiguous `aux` bit-for-bit.
    #[test]
    fn q4k_uniform_int8_epilogue_handles_strided_and_misaligned_aux() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            if !unsafe {
                sys::mlx_metal_is_available() && sys::mlx_kquant_q4k_matrix_nax_supported()
            } {
                return Ok(());
            }

            let (n, k, m) = (256i64, 512i64, 97i64);
            let mut proj = build_uniform_q4k(n, k, 0xE501);
            assert!(proj.tile_kquant_layout()?);
            assert!(proj.is_q4k_uniform());

            let inp = x(m, k, 0xE502); // [1, m, k]
            let pre = PreparedInt8Prefill::try_new(&inp)?
                .expect("PreparedInt8Prefill must succeed on Metal NAX");

            // Build deterministic BF16 aux data in three backing layouts:
            // 1. Contiguous 16-byte-aligned reference `[1, m, n]`
            // 2. Strided & non-16B-aligned slice `[1, m, n]` from `[1, m, n + 16]` at col offset 3 (6 bytes)
            // 3. Row-contiguous non-16B-aligned view `[1, m, n]` from flat `[m * n + 3]` at offset 3 (6 bytes)
            let mut st = 0xE503u32;
            let raw_bits: Vec<u16> = (0..(m * n) as usize)
                .map(|_| {
                    let v = ((lcg(&mut st) >> 16) as i32 - 32_768) as f32 / 32_768.0;
                    (v.to_bits() >> 16) as u16
                })
                .collect();
            let aux_contig = MxArray::from_bfloat16(&raw_bits, &[1, m, n])?;

            let wide_cols = (n + 16) as usize;
            let mut wide_bits = vec![0u16; (m as usize) * wide_cols];
            for row in 0..m as usize {
                let dst = row * wide_cols + 3;
                let src = row * (n as usize);
                wide_bits[dst..dst + n as usize].copy_from_slice(&raw_bits[src..src + n as usize]);
            }
            let wide_buf = MxArray::from_bfloat16(&wide_bits, &[1, m, n + 16])?;
            wide_buf.eval();
            let aux_strided = wide_buf.slice_axis(2, 3, 3 + n)?;
            aux_strided.eval();

            let mut flat_bits = vec![0u16; (m * n) as usize + 3];
            flat_bits[3..].copy_from_slice(&raw_bits);
            let flat_buf = MxArray::from_bfloat16(&flat_bits, &[m * n + 3])?;
            flat_buf.eval();
            let aux_misaligned = flat_buf.slice_axis(0, 3, 3 + m * n)?.reshape(&[1, m, n])?;
            aux_misaligned.eval();

            let ref_res = proj
                .try_store_epilogue_int8_prefill(&pre, &aux_contig, StoreEpilogue::Residual)?
                .expect("uniform q4ku INT8 residual epilogue must succeed");
            let ref_swiglu = proj
                .try_store_epilogue_int8_prefill(&pre, &aux_contig, StoreEpilogue::Swiglu)?
                .expect("uniform q4ku INT8 swiglu epilogue must succeed");
            let ref_i8out = proj
                .try_swiglu_i8out_int8_prefill(&pre, &aux_contig)?
                .expect("uniform q4ku INT8 swiglu_i8out must succeed");

            for (label, aux_view) in [
                ("strided+offset", &aux_strided),
                ("contiguous+misaligned", &aux_misaligned),
            ] {
                let got_res = proj
                    .try_store_epilogue_int8_prefill(&pre, aux_view, StoreEpilogue::Residual)?
                    .expect("residual epilogue must succeed");
                assert_eq!(
                    bits_of(&got_res),
                    bits_of(&ref_res),
                    "uniform q4ku INT8 residual mismatch for {label} aux"
                );

                let got_swiglu = proj
                    .try_store_epilogue_int8_prefill(&pre, aux_view, StoreEpilogue::Swiglu)?
                    .expect("swiglu epilogue must succeed");
                assert_eq!(
                    bits_of(&got_swiglu),
                    bits_of(&ref_swiglu),
                    "uniform q4ku INT8 swiglu mismatch for {label} aux"
                );

                let got_i8out = proj
                    .try_swiglu_i8out_int8_prefill(&pre, aux_view)?
                    .expect("swiglu_i8out must succeed");
                assert_eq!(
                    got_i8out.xq.to_int8()?,
                    ref_i8out.xq.to_int8()?,
                    "uniform q4ku INT8 swiglu_i8out xq mismatch for {label} aux"
                );
                assert_eq!(
                    bits_of(&got_i8out.x_sa),
                    bits_of(&ref_i8out.x_sa),
                    "uniform q4ku INT8 swiglu_i8out x_sa mismatch for {label} aux"
                );
                assert_eq!(
                    bits_of(&got_i8out.x_ysum),
                    bits_of(&ref_i8out.x_ysum),
                    "uniform q4ku INT8 swiglu_i8out x_ysum mismatch for {label} aux"
                );
            }
            Ok(())
        }
    }

    /// Regression test (Codex Round-2 finding #4): `MLPVariant::swiglu_store`
    /// must gate `q4k_uniform_swiglu_store` on `gate_up.is_none()`, so
    /// `forward_store_residual` prefers the populated merged `gate_up` on
    /// uniform `q4ku` projections instead of bypassing it.
    #[test]
    fn q4k_uniform_mlp_residual_prefill_prefers_merged_gate_up() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            if !unsafe {
                sys::mlx_metal_is_available() && sys::mlx_kquant_q4k_matrix_nax_supported()
            } {
                return Ok(());
            }

            let (h, inter) = (512i64, 256i64);
            let make_uniform = |n: i64, k: i64, seed: u32| -> Result<QuantizedLinear> {
                let mut proj = build_uniform_q4k(n, k, seed);
                assert!(proj.tile_kquant_layout()?);
                assert!(proj.is_q4k_uniform());
                Ok(proj)
            };

            // 1. Standard finalize_gate_up() workflow on uniform q4ku:
            //    forward_store_residual matches residual + forward bit-for-bit.
            let mut merged_mlp = MLPVariant::Quantized {
                gate_proj: make_uniform(inter, h, 0xE601)?,
                up_proj: make_uniform(inter, h, 0xE602)?,
                down_proj: make_uniform(h, inter, 0xE603)?,
                gate_up: None,
            };
            merged_mlp.finalize_gate_up()?;
            assert!(
                matches!(
                    merged_mlp,
                    MLPVariant::Quantized {
                        gate_up: Some(_),
                        ..
                    }
                ),
                "uniform q4ku MLP must populate gate_up on finalize_gate_up"
            );
            for m in [1i64, 2, 8, 16, 65] {
                let inp = x(m, h, 0xE610 + m as u32);
                let res = x(m, h, 0xE620 + m as u32);
                let got = merged_mlp.forward_store_residual(&inp, &res)?;
                let want = res.add(&merged_mlp.forward(&inp)?)?;
                assert_eq!(
                    bits_of(&got),
                    bits_of(&want),
                    "finalized uniform q4ku MLP forward_store_residual mismatch at M={m}"
                );
            }

            // 2. Direct dispatch proof: populate gate_up with distinct merged
            //    weights (seed B) while keeping gate_proj/up_proj at seed A.
            //    forward_store_residual MUST execute gate_up (seed B), NOT
            //    bypass gate_up into q4k_uniform_swiglu_store(gate_proj, up_proj).
            let gate_a = make_uniform(inter, h, 0xE701)?;
            let up_a = make_uniform(inter, h, 0xE702)?;
            let gate_b = make_uniform(inter, h, 0xE703)?;
            let up_b = make_uniform(inter, h, 0xE704)?;
            let merged_b = gate_b
                .concat_rows(&up_b)?
                .expect("two uniform q4ku projections must merge");
            let down_shared = make_uniform(h, inter, 0xE705)?;
            let unmerged_a = MLPVariant::Quantized {
                gate_proj: make_uniform(inter, h, 0xE701)?,
                up_proj: make_uniform(inter, h, 0xE702)?,
                down_proj: make_uniform(h, inter, 0xE705)?,
                gate_up: None,
            };
            let sentinel_mlp = MLPVariant::Quantized {
                gate_proj: gate_a,
                up_proj: up_a,
                down_proj: down_shared,
                gate_up: Some(Box::new((merged_b, inter))),
            };
            for m in [1i64, 8, 65] {
                let inp = x(m, h, 0xE710 + m as u32);
                let res = x(m, h, 0xE720 + m as u32);
                let got = sentinel_mlp.forward_store_residual(&inp, &res)?;
                let expected_from_gate_up = res.add(&sentinel_mlp.forward(&inp)?)?;
                let from_unmerged_a = unmerged_a.forward_store_residual(&inp, &res)?;
                assert_eq!(
                    bits_of(&got),
                    bits_of(&expected_from_gate_up),
                    "M={m}: forward_store_residual must use populated gate_up"
                );
                assert_ne!(
                    bits_of(&got),
                    bits_of(&from_unmerged_a),
                    "M={m}: forward_store_residual must not bypass gate_up into q4k_uniform_swiglu_store"
                );
            }
            Ok(())
        }
    }
}

mod plain_fp8_expert_tests {
    use super::*;
    use mlx_core::array::DType;

    #[test]
    fn plain_fp8_expert_builder_uses_bf16_gather_mm_fallback() {
        let values = (0..24).map(|i| (i as f32 - 12.0) / 8.0).collect::<Vec<_>>();
        let source = MxArray::from_float32(&values, &[2, 3, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let (weight, scales) =
            mlx_core::quant::fp8_weight::quantize_per_output_channel(&source, "experts").unwrap();
        let params = HashMap::from([
            ("experts.weight".into(), weight.clone()),
            ("experts.scales".into(), scales.clone()),
        ]);
        let qsl = try_build_fp8_e4m3_quantized_switch_linear(&params, "experts")
            .unwrap()
            .unwrap();
        assert_eq!(qsl.get_weight().dtype().unwrap(), DType::Uint8);
        assert_eq!(qsl.get_scales().shape().unwrap().to_vec(), vec![2, 3, 1]);
        assert_eq!(
            qsl.reconstructed_fp8_weight().unwrap().nbytes(),
            2 * 3 * 4 * std::mem::size_of::<u16>(),
            "loader-visible residency must expose the retained BF16 expert reconstruction"
        );

        let x = MxArray::from_float32(
            &[1.0, -0.5, 0.25, 2.0, -1.0, 0.75, 0.5, 1.25],
            &[2, 1, 1, 4],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let indices = MxArray::from_int32(&[0, 1], &[2, 1]).unwrap();
        let got = qsl.forward(&x, &indices, false).unwrap();
        let dequant =
            mlx_core::quant::fp8_weight::validate_and_dequantize(&weight, &scales, 3, "experts")
                .unwrap();
        let want = x
            .gather_mm(
                &dequant.transpose(Some(&[0, 2, 1])).unwrap(),
                &indices,
                false,
            )
            .unwrap();
        got.eval();
        want.eval();
        assert_eq!(
            got.to_uint16_native().unwrap(),
            want.to_uint16_native().unwrap()
        );
    }

    #[test]
    fn plain_fp8_expert_builder_rejects_malformed_storage() {
        let weight = MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap();
        let scales = MxArray::from_float32(&[1.0, 1.0, 1.0], &[3, 1]).unwrap();
        let params = HashMap::from([
            ("experts.weight".into(), weight),
            ("experts.scales".into(), scales),
        ]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());

        let wrong_weight_dtype = MxArray::from_float32(&[0.0; 24], &[2, 3, 4]).unwrap();
        let valid_scales = MxArray::from_float32(&[1.0; 6], &[2, 3, 1]).unwrap();
        let params = HashMap::from([
            ("experts.weight".into(), wrong_weight_dtype),
            ("experts.scales".into(), valid_scales.clone()),
        ]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());

        let wrong_scale_dtype = MxArray::from_uint8(&[1; 6], &[2, 3, 1]).unwrap();
        let params = HashMap::from([
            (
                "experts.weight".into(),
                MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap(),
            ),
            ("experts.scales".into(), wrong_scale_dtype),
        ]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());

        let params = HashMap::from([(
            "experts.weight".into(),
            MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap(),
        )]);
        assert!(try_build_fp8_e4m3_quantized_switch_linear(&params, "experts").is_err());
    }
}

mod switch_affine_dtype_tests {
    use super::*;
    use mlx_core::array::DType;

    #[test]
    fn affine_q4_gather_qmm_restores_bfloat16_activation_dtype() {
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 32], &[1, 1, 1, 32])
                .unwrap();
        let indices = MxArray::from_int32(&[0], &[1, 1]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 4], &[1, 1, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits()], &[1, 1, 1]).unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits()], &[1, 1, 1]).unwrap();

        let linear = QuantizedSwitchLinear::new(
            weight,
            scales,
            Some(biases),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let actual = linear.forward(&input, &indices, false).unwrap();
        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
    }

    #[test]
    fn quantized_switch_linear_with_transpose_false_matches_untransposed_gather_qmm() {
        // PrivacyFilter layout: weight [E=2, in=4, out_packed=4] (bits=4, gs=32 -> out=32),
        // scales/biases [E=2, in=4, out/32=1].
        let input =
            MxArray::from_bfloat16(&[half::bf16::from_f32(0.5).to_bits(); 2 * 4], &[2, 1, 1, 4])
                .unwrap();
        let indices = MxArray::from_uint32(&[0, 1], &[2, 1]).unwrap();
        let weight = MxArray::from_uint32(&[0x7654_3210; 2 * 4 * 4], &[2, 4, 4]).unwrap();
        let scales =
            MxArray::from_float16(&[half::f16::from_f32(0.03125).to_bits(); 2 * 4], &[2, 4, 1])
                .unwrap();
        let biases =
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits(); 2 * 4], &[2, 4, 1])
                .unwrap();

        let raw_handle = unsafe {
            sys::mlx_gather_qmm(
                input.as_raw_ptr(),
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                std::ptr::null_mut(),
                indices.as_raw_ptr(),
                false,
                32,
                4,
                c"affine".as_ptr(),
                false,
            )
        };
        let expected = MxArray::from_handle(raw_handle, "raw_untransposed_gather_qmm")
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let qsl = QuantizedSwitchLinear::new(
            weight,
            scales,
            Some(biases),
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        )
        .with_transpose(false);
        assert!(!qsl.transpose());
        let actual = qsl.forward(&input, &indices, false).unwrap();
        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
        assert_eq!(actual.shape().unwrap().to_vec(), vec![2, 1, 1, 32]);
        actual.eval();
        expected.eval();
        assert_eq!(
            actual.to_uint16_native().unwrap(),
            expected.to_uint16_native().unwrap(),
            "with_transpose(false) must match untransposed mlx_gather_qmm"
        );
    }
}

mod gate_up_merge_tests {
    use super::*;
    use mlx_core::array::DType;

    /// Affine-quantize a `[N, K]` bf16 weight with `mlx_quantize`, returning the
    /// packed `(weight, scales, biases)` triple `QuantizedLinear::new` expects.
    fn quantize_affine(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
    ) -> (MxArray, MxArray, MxArray) {
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
            MxArray::from_handle(out_b, "b").expect("b"),
        )
    }

    fn bf16_weight(seed: u64, n: i64, k: i64) -> MxArray {
        // Deterministic pseudo-random-ish pattern, no RNG dependency.
        let len = (n * k) as usize;
        let vals: Vec<u16> = (0..len)
            .map(|i| {
                let h = (i as u64).wrapping_mul(0x9E37_79B9).wrapping_add(seed);
                half::bf16::from_f32(((h % 1024) as f32 - 512.0) / 128.0).to_bits()
            })
            .collect();
        MxArray::from_bfloat16(&vals, &[n, k]).unwrap()
    }

    fn make_affine_linear(weight: &MxArray, group_size: i32, bits: i32) -> QuantizedLinear {
        let (w, s, b) = quantize_affine(weight, group_size, bits);
        QuantizedLinear::new(
            w,
            s,
            Some(b),
            None,
            group_size,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        )
    }

    fn assert_bit_identical(a: &MxArray, b: &MxArray, ctx: &str) {
        a.eval();
        b.eval();
        assert_eq!(
            a.to_uint16_native().unwrap(),
            b.to_uint16_native().unwrap(),
            "{ctx}: outputs differ"
        );
    }

    #[test]
    fn concat_rows_matches_separate_forwards_bit_identical() {
        let (n1, n2, k) = (48i64, 32i64, 128i64);
        let gate = make_affine_linear(&bf16_weight(7, n1, k), 32, 4);
        let up = make_affine_linear(&bf16_weight(11, n2, k), 32, 4);

        let merged = gate
            .concat_rows(&up)
            .unwrap()
            .expect("same-format projections must merge");

        // Different M tile widths exercise qmv / qmv_wide / qmm dispatch.
        for m in [1i64, 2, 4, 6, 8, 16] {
            let x = bf16_weight(3 + m as u64, m, k);
            let combined = merged.forward(&x).unwrap();
            let last = combined.ndim().unwrap() as usize - 1;
            let got_gate = combined.slice_axis(last, 0, n1).unwrap();
            let got_up = combined.slice_axis(last, n1, n1 + n2).unwrap();
            assert_bit_identical(&got_gate, &gate.forward(&x).unwrap(), "gate half");
            assert_bit_identical(&got_up, &up.forward(&x).unwrap(), "up half");
        }
    }

    #[test]
    fn concat_rows_rejects_incompatible_pairs() {
        let w = bf16_weight(5, 32, 128);
        let gate = make_affine_linear(&w, 32, 4);
        let other_group = make_affine_linear(&w, 64, 4);
        let other_bits = make_affine_linear(&w, 32, 8);
        let mxfp4 = {
            let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
            let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
            let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
            assert!(unsafe {
                sys::mlx_quantize(
                    w.as_raw_ptr(),
                    32,
                    4,
                    c"mxfp4".as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                )
            });
            QuantizedLinear::new(
                MxArray::from_handle(out_q, "q").unwrap(),
                MxArray::from_handle(out_s, "s").unwrap(),
                None,
                None,
                32,
                4,
                MXFP4_MODE.to_string(),
            )
        };
        assert!(gate.concat_rows(&other_group).unwrap().is_none());
        assert!(gate.concat_rows(&other_bits).unwrap().is_none());
        assert!(gate.concat_rows(&mxfp4).unwrap().is_none());

        // Mismatched K (input width) cannot share a matmul.
        let narrow = make_affine_linear(&bf16_weight(9, 32, 64), 32, 4);
        assert!(gate.concat_rows(&narrow).unwrap().is_none());
    }

    /// Two keyed mxfp8 calibration sites merge (loaders attach `amax_key` to
    /// every attn/GDN site regardless of recipe): the merged projection
    /// records the shared input's `max|x|` under BOTH keys, and each key's
    /// slice view keeps recording under its own key when the merged path is
    /// not taken.
    #[test]
    fn concat_rows_preserves_calibration_keys() {
        use mlx_core::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};

        let _g = CALIB_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ActivationAmaxCollector::disarm_current_thread();
        let _ = ActivationAmaxCollector::take();

        let (n, k) = (32i64, 64i64); // k % MXFP8_GROUP_SIZE == 0
        let w_bf16 = bf16_weight(29, 2 * n, k);
        let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
        assert!(unsafe {
            sys::mlx_quantize(
                w_bf16.as_raw_ptr(),
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        });
        let w_q = MxArray::from_handle(out_q, "q").unwrap();
        let scales = MxArray::from_handle(out_s, "s").unwrap();
        let make = |w: &MxArray, s: &MxArray, key: &str| {
            QuantizedLinear::new(
                w.clone(),
                s.clone(),
                None,
                None,
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                MXFP8_MODE.to_string(),
            )
            .with_amax_key(Some(key.to_string()))
        };
        let key_a = "layers.0.self_attn.k_proj";
        let key_b = "layers.0.self_attn.v_proj";
        let a = make(
            &w_q.slice_axis(0, 0, n).unwrap(),
            &scales.slice_axis(0, 0, n).unwrap(),
            key_a,
        );
        let b = make(
            &w_q.slice_axis(0, n, 2 * n).unwrap(),
            &scales.slice_axis(0, n, 2 * n).unwrap(),
            key_b,
        );
        let merged = a
            .concat_rows(&b)
            .unwrap()
            .expect("two keyed mxfp8 sites must merge");

        let x = bf16_weight(31, 4, k);
        let expected = {
            let xv = x.astype(DType::Float32).unwrap();
            xv.eval();
            xv.to_float32()
                .unwrap()
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
        };

        // Merged forward records under both source keys.
        ActivationAmaxCollector::arm_current_thread();
        let _ = merged.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        for key in [key_a, key_b] {
            let got = recorded
                .get(key)
                .copied()
                .unwrap_or_else(|| panic!("merged projection must record under {key}"));
            assert!(
                (got - expected).abs() <= 1e-4,
                "{key}: recorded {got} vs expected {expected}"
            );
        }

        // A keyless slice view re-keyed to its source still records on its
        // own (the env-killed-merge fallback path).
        let view = merged
            .slice_rows(0, n)
            .unwrap()
            .with_amax_key(Some(key_a.to_string()));
        ActivationAmaxCollector::arm_current_thread();
        let _ = view.forward(&x).unwrap();
        ActivationAmaxCollector::disarm_current_thread();
        let recorded = ActivationAmaxCollector::take();
        assert!(recorded.contains_key(key_a));
        assert!(!recorded.contains_key(key_b));
    }

    #[test]
    fn quantized_mlp_finalize_gate_up_is_bit_identical_and_keeps_getters() {
        let (i, k) = (64i64, 128i64);
        let gate = make_affine_linear(&bf16_weight(13, i, k), 32, 4);
        let up = make_affine_linear(&bf16_weight(17, i, k), 32, 4);
        // down: [K_out=K_hidden, K_in=I] — reuse the affine helper.
        let down = make_affine_linear(&bf16_weight(19, k, i), 32, 4);

        let gate_w = gate.get_weight().clone();
        let up_w = up.get_weight().clone();
        let mut mlp = MLPVariant::Quantized {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
            gate_up: None,
        };

        for m in [1i64, 6, 8] {
            let x = bf16_weight(23 + m as u64, m, k);
            let want = mlp.forward(&x).unwrap();
            // Re-finalize must be a no-op once merged (idempotent).
            mlp.finalize_gate_up().unwrap();
            mlp.finalize_gate_up().unwrap();
            let got = mlp.forward(&x).unwrap();
            assert_bit_identical(&got, &want, "merged vs unmerged MLP");
        }

        // Getters still expose per-projection packed rows (views).
        assert_eq!(
            mlp.get_gate_proj_weight().shape().unwrap().to_vec(),
            gate_w.shape().unwrap().to_vec()
        );
        assert_eq!(
            mlp.get_gate_proj_weight().to_uint32().unwrap().to_vec(),
            gate_w.to_uint32().unwrap().to_vec(),
            "gate rows must be the leading slice of the merged weight"
        );
        assert_eq!(
            mlp.get_up_proj_weight().to_uint32().unwrap().to_vec(),
            up_w.to_uint32().unwrap().to_vec(),
        );
    }
}

mod affine_qmv_wide_lock_tests {
    use super::*;
    use mlx_core::array::DType;

    fn quantize(weight: &MxArray, group_size: i32, bits: i32) -> (MxArray, MxArray, MxArray) {
        let mut q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        (
            MxArray::from_handle(q, "q").unwrap(),
            MxArray::from_handle(s, "s").unwrap(),
            MxArray::from_handle(b, "b").unwrap(),
        )
    }

    /// Deterministic values without an RNG; `fine` leaves bits that BF16
    /// cannot hold, so the F32 variant is a genuine F32 input.
    fn pattern(seed: u64, len: usize, fine: bool) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let h = (i as u64 ^ seed)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(17)
                    .wrapping_add(seed);
                let coarse = ((h % 2048) as f32 - 1024.0) / 256.0;
                if fine {
                    coarse + ((h >> 20) % 1000) as f32 * 1.0e-6
                } else {
                    coarse
                }
            })
            .collect()
    }

    fn fnv(hash: &mut u64, bytes: impl IntoIterator<Item = u8>) {
        for byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    fn qmm(x: &MxArray, w: &MxArray, s: &MxArray, b: &MxArray, gs: i32, bits: i32) -> MxArray {
        let handle = unsafe {
            sys::mlx_quantized_matmul(
                x.as_raw_ptr(),
                w.as_raw_ptr(),
                s.as_raw_ptr(),
                b.as_raw_ptr(),
                true,
                gs,
                bits,
                c"affine".as_ptr(),
            )
        };
        let y = MxArray::from_handle(handle, "qmm").unwrap();
        y.eval();
        y
    }

    /// Output bits of the affine `qmv_wide` kernels (M = 2..8, both tile caps)
    /// recorded on an M5 (GPU gen 17) before the kernel gained a separate
    /// scale type. Variants: BF16 x with BF16 sidecars, F32 x with F32
    /// sidecars, and BF16 x with F32 sidecars (promoted to the F32 kernel).
    /// Singleton `[1, ...]` batch views keep every case on `_batch_0` `qmv_wide`
    /// across NAX (`#4682`), non-NAX `g17p`, and `MLX_ENABLE_TF32=0`.
    #[test]
    fn affine_qmv_wide_outputs_hash_locked() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_qmv_wide_outputs_hash_locked: no Metal");
            return;
        }
        let arch = unsafe { sys::mlx_gpu_architecture_gen() };
        if arch != 17 {
            eprintln!(
                "SKIP affine_qmv_wide_outputs_hash_locked: hashes recorded on GPU gen 17, this is {arch}"
            );
            return;
        }
        const EXPECTED: &[(&str, u64)] = &[
            ("gs32_b4_n40_k768_bf16", 0xE959_49D8_9222_7145),
            ("gs32_b4_n40_k768_f32", 0xFE8D_BABC_6F5B_8694),
            ("gs32_b4_n40_k768_bf16x_f32s", 0xF5F3_A62C_0411_87AE),
            ("gs32_b4_n2048_k256_bf16", 0xC223_B96B_B6A3_B1B3),
            ("gs32_b4_n2048_k256_f32", 0x778A_0F43_DA22_BE73),
            ("gs32_b4_n2048_k256_bf16x_f32s", 0xE69D_EF7C_3E8D_1976),
            ("gs32_b8_n40_k768_bf16", 0x3112_1A8E_72EF_DECE),
            ("gs32_b8_n40_k768_f32", 0xC8F3_AB62_6C10_B00D),
            ("gs32_b8_n40_k768_bf16x_f32s", 0x2F08_A8D9_4DCD_E1C9),
            ("gs32_b8_n2048_k256_bf16", 0x1D05_D26E_BC61_1E68),
            ("gs32_b8_n2048_k256_f32", 0xBC58_F0AA_5264_5C74),
            ("gs32_b8_n2048_k256_bf16x_f32s", 0x7C7B_A989_7953_C2FC),
            ("gs64_b4_n40_k768_bf16", 0x4AEC_574E_57B0_B5E8),
            ("gs64_b4_n40_k768_f32", 0x3622_6BBE_2B41_2E20),
            ("gs64_b4_n40_k768_bf16x_f32s", 0x990D_3728_44D1_5BFE),
            ("gs64_b4_n2048_k256_bf16", 0x1C8A_762F_8862_241B),
            ("gs64_b4_n2048_k256_f32", 0x476C_6C5D_C588_994E),
            ("gs64_b4_n2048_k256_bf16x_f32s", 0xBD06_D6D6_979F_8AC8),
            ("gs64_b8_n40_k768_bf16", 0x1A8B_4D7E_5314_2D71),
            ("gs64_b8_n40_k768_f32", 0x1F6E_E45D_4D22_C7E4),
            ("gs64_b8_n40_k768_bf16x_f32s", 0xC5EF_6FB7_CE18_8BBF),
            ("gs64_b8_n2048_k256_bf16", 0x3A53_A1D8_DF2A_1051),
            ("gs64_b8_n2048_k256_f32", 0xC90C_E0A3_BA3E_906D),
            ("gs64_b8_n2048_k256_bf16x_f32s", 0x2AE8_B026_94F3_C2AA),
        ];
        let mut got = Vec::new();
        for (gs, bits) in [(32, 4), (32, 8), (64, 4), (64, 8)] {
            for (n, k) in [(40i64, 768i64), (2048, 256)] {
                let wf = pattern(n as u64 * 31 + k as u64, (n * k) as usize, true);
                let w32 = MxArray::from_float32(&wf, &[n, k]).unwrap();
                let w16 = w32.astype(DType::BFloat16).unwrap();
                let (q16, s16, b16) = quantize(&w16, gs, bits);
                let (q32, s32, b32) = quantize(&w32, gs, bits);
                let (s16p, b16p) = (
                    s16.astype(DType::Float32).unwrap(),
                    b16.astype(DType::Float32).unwrap(),
                );
                // Upstream `#4682` routes non-batched `M = 8, N = 2048` (`M*N >= 16384`)
                // on NAX to `qmm_nax`. A zero-copy `[1, ...]` view clears `non_batched`
                // while keeping `B = 1` (`_batch_0`), holding all 24 cases on `qmv_wide`
                // across both NAX (`g17s`/`g17d`/`g17g`) and non-NAX (`g17p`) gen-17 GPUs.
                let (q16, s16, b16) = (
                    q16.expand_dims(0).unwrap(),
                    s16.expand_dims(0).unwrap(),
                    b16.expand_dims(0).unwrap(),
                );
                let (q32, s32, b32) = (
                    q32.expand_dims(0).unwrap(),
                    s32.expand_dims(0).unwrap(),
                    b32.expand_dims(0).unwrap(),
                );
                let (s16p, b16p) = (s16p.expand_dims(0).unwrap(), b16p.expand_dims(0).unwrap());
                for variant in ["bf16", "f32", "bf16x_f32s"] {
                    let mut hash = 0xCBF2_9CE4_8422_2325u64;
                    for m in 2i64..=8 {
                        let xf = pattern(m as u64 * 7 + bits as u64, (m * k) as usize, true);
                        let x32 = MxArray::from_float32(&xf, &[1, m, k]).unwrap();
                        let x16 = x32.astype(DType::BFloat16).unwrap();
                        let y = match variant {
                            "bf16" => qmm(&x16, &q16, &s16, &b16, gs, bits),
                            "f32" => qmm(&x32, &q32, &s32, &b32, gs, bits),
                            _ => qmm(&x16, &q16, &s16p, &b16p, gs, bits),
                        };
                        if y.dtype().unwrap() == DType::Float32 {
                            let v = y.to_float32().unwrap();
                            fnv(&mut hash, v.iter().flat_map(|f| f.to_bits().to_le_bytes()));
                        } else {
                            let v = y.to_uint16_native().unwrap();
                            fnv(&mut hash, v.iter().flat_map(|h| h.to_le_bytes()));
                        }
                    }
                    got.push((format!("gs{gs}_b{bits}_n{n}_k{k}_{variant}"), hash));
                }
            }
        }
        for (label, hash) in &got {
            eprintln!("        (\"{label}\", 0x{hash:016X}),");
        }
        let expected: Vec<(String, u64)> =
            EXPECTED.iter().map(|(l, h)| (l.to_string(), *h)).collect();
        assert_eq!(got, expected, "affine qmv_wide output bits moved");
    }

    fn bf16_bits(y: &MxArray) -> Vec<u16> {
        y.eval();
        assert_eq!(y.dtype().unwrap(), DType::BFloat16);
        y.to_uint16_native().unwrap()
    }

    /// The promoted path the mixed primitive replaces: F32 x, F32 kernels,
    /// then one cast to BF16. Set `pin_qmv_wide` for native `qmv_wide` rows
    /// (`gen >= 15`, `M = 2..=8`, `gs = 32`, `bits = 8`) so a zero-copy
    /// `[1, N, ...]` weight view clears `non_batched` and holds MLX's reference
    /// on `_batch_0` `affine_qmv_wide` across both NAX (`#4682` `qmm_splitk_nax`)
    /// and pre-NAX (`#4787` `affine_qmv_mma`) GPUs.
    fn promoted(
        x: &MxArray,
        w: &MxArray,
        s: &MxArray,
        b: &MxArray,
        gs: i32,
        bits: i32,
        pin_qmv_wide: bool,
    ) -> Vec<u16> {
        let x32 = x.astype(DType::Float32).unwrap();
        let y = if pin_qmv_wide {
            let w3 = w.expand_dims(0).unwrap();
            let s3 = s.expand_dims(0).unwrap();
            let b3 = b.expand_dims(0).unwrap();
            qmm(&x32, &w3, &s3, &b3, gs, bits)
        } else {
            qmm(&x32, w, s, b, gs, bits)
        };
        bf16_bits(&y.astype(DType::BFloat16).unwrap())
    }

    fn mixed_ffi(
        x: &MxArray,
        w: &MxArray,
        s: &MxArray,
        b: &MxArray,
        gs: i32,
        bits: i32,
    ) -> Option<MxArray> {
        let handle = unsafe {
            sys::mlx_quantized_matmul_affine_bf16(
                x.as_raw_ptr(),
                w.as_raw_ptr(),
                s.as_raw_ptr(),
                b.as_raw_ptr(),
                gs,
                bits,
            )
        };
        (!handle.is_null()).then(|| MxArray::from_handle(handle, "mixed").unwrap())
    }

    /// GGUF-style sidecars: FP16 storage (more mantissa than BF16, so a BF16
    /// rounding of a scale is visible), promoted to F32 at load.
    fn gguf_linear(n: i64, k: i64, gs: i32, bits: i32) -> QuantizedLinear {
        let w = MxArray::random_normal(&[n, k], 0.0, 0.05, Some(DType::Float32)).unwrap();
        let (q, s, b) = quantize(&w, gs, bits);
        let mut linear = QuantizedLinear::new(
            q,
            s.astype(DType::Float16).unwrap(),
            Some(b.astype(DType::Float16).unwrap()),
            None,
            gs,
            bits,
            DEFAULT_QUANT_MODE.to_string(),
        );
        linear
            .promote_affine_sidecars_to_f32(DType::BFloat16)
            .unwrap();
        assert_eq!(linear.get_scales().dtype().unwrap(), DType::Float32);
        linear
    }

    /// BF16 x with F32 affine sidecars: `QuantizedLinear::forward` (the
    /// mixed primitive for 2..=8 rows) and the mixed FFI at every row count
    /// (native qmv_wide or the in-primitive promoted fallback) must equal the
    /// promoted F32 path bit for bit.
    #[test]
    fn affine_q8_bf16_mixed_matches_promoted_path_bitwise() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_q8_bf16_mixed_matches_promoted_path_bitwise: no Metal");
            return;
        }
        let gpu_gen = unsafe { sys::mlx_test_kquant_gpu_gen() };
        let mut cases = 0;
        for (n, k) in [
            (96i64, 512i64),
            (256, 512),
            (2048, 512),
            (17, 512),
            (96, 128),
        ] {
            let linear = gguf_linear(n, k, 32, 8);
            let (w, s) = (linear.get_weight(), linear.get_scales());
            let b = linear.get_biases().unwrap();
            let rounded = s
                .astype(DType::BFloat16)
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            assert_ne!(
                rounded.to_float32().unwrap().to_vec(),
                s.to_float32().unwrap().to_vec(),
                "scales must carry more precision than BF16"
            );
            for seed in 0..2u64 {
                for amp in [1.0e-3f64, 30.0] {
                    for m in [1i64, 2, 4, 5, 7, 8, 9, 64] {
                        let x = MxArray::random_normal(&[1, m, k], 0.0, amp, Some(DType::Float32))
                            .unwrap()
                            .mul_scalar(1.0 + seed as f64 * 0.37)
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                        let native = gpu_gen >= 15 && k != 64 && k != 128 && (2..=8).contains(&m);
                        let want = promoted(&x, w, s, b, 32, 8, native);
                        let ctx = format!("N={n} K={k} M={m} seed={seed} amp={amp}");
                        assert_eq!(
                            bf16_bits(&linear.forward(&x).unwrap()),
                            want,
                            "forward {ctx}"
                        );
                        let check_nv =
                            gpu_gen >= 15 && n == 2048 && seed == 0 && (m == 5 || m == 7);
                        if check_nv {
                            unsafe { sys::mlx_test_kquant_counting(true) };
                        }
                        let direct = mixed_ffi(&x, w, s, b, 32, 8).expect("mixed FFI accepts");
                        let direct_bits = bf16_bits(&direct);
                        if check_nv {
                            let fam =
                                std::ffi::CString::new(format!("affine_mixed_qmv_wide_nv{m}"))
                                    .unwrap();
                            let count = unsafe { sys::mlx_test_kquant_family_count(fam.as_ptr()) };
                            unsafe { sys::mlx_test_kquant_counting(false) };
                            assert_eq!(
                                count, 1,
                                "{ctx}: must dispatch affine_mixed_qmv_wide_nv{m} (got {count})"
                            );
                        }
                        assert_eq!(direct_bits, want, "mixed FFI {ctx}");
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 5 * 2 * 2 * 8);
    }

    /// Operands the native kernel does not cover (4-bit / group 64, a
    /// transposed x, batched rows) take the in-primitive promoted fallback,
    /// which must also equal the promoted path bit for bit.
    #[test]
    fn affine_mixed_fallback_matches_promoted_path_bitwise() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_mixed_fallback_matches_promoted_path_bitwise: no Metal");
            return;
        }
        let mut cases = 0;
        for (gs, bits) in [(64, 8), (32, 4), (64, 4)] {
            let linear = gguf_linear(96, 768, gs, bits);
            let (w, s) = (linear.get_weight(), linear.get_scales());
            let b = linear.get_biases().unwrap();
            for m in [1i64, 2, 5, 8, 12] {
                let x = MxArray::random_normal(&[m, 768], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
                let want = promoted(&x, w, s, b, gs, bits, false);
                let got = mixed_ffi(&x, w, s, b, gs, bits).expect("mixed FFI accepts");
                assert_eq!(bf16_bits(&got), want, "gs={gs} bits={bits} M={m}");
                cases += 1;
            }
        }
        let linear = gguf_linear(96, 768, 32, 8);
        let (w, s) = (linear.get_weight(), linear.get_scales());
        let b = linear.get_biases().unwrap();
        let wide = MxArray::random_normal(&[768, 6], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        let transposed = wide.transpose(Some(&[1, 0])).unwrap();
        let batched =
            MxArray::random_normal(&[3, 4, 768], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        for x in [&transposed, &batched] {
            let want = promoted(x, w, s, b, 32, 8, false);
            assert_eq!(bf16_bits(&mixed_ffi(x, w, s, b, 32, 8).unwrap()), want);
            cases += 1;
        }
        assert_eq!(cases, 17);
    }

    #[test]
    fn affine_mixed_ffi_rejects_other_operands() {
        if !unsafe { sys::mlx_metal_is_available() } {
            eprintln!("SKIP affine_mixed_ffi_rejects_other_operands: no Metal");
            return;
        }
        let linear = gguf_linear(96, 256, 32, 8);
        let (w, s) = (linear.get_weight(), linear.get_scales());
        let b = linear.get_biases().unwrap();
        let x = MxArray::random_normal(&[4, 256], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        assert!(mixed_ffi(&x, w, s, b, 32, 8).is_some());
        let x16 = x.astype(DType::Float16).unwrap();
        assert!(mixed_ffi(&x16, w, s, b, 32, 8).is_none(), "f16 x");
        let x32 = x.astype(DType::Float32).unwrap();
        assert!(mixed_ffi(&x32, w, s, b, 32, 8).is_none(), "f32 x");
        let s16 = s.astype(DType::BFloat16).unwrap();
        let b16 = b.astype(DType::BFloat16).unwrap();
        assert!(
            mixed_ffi(&x, w, &s16, &b16, 32, 8).is_none(),
            "bf16 sidecars"
        );
        assert!(mixed_ffi(&x, w, s, &b16, 32, 8).is_none(), "mixed sidecars");
        assert!(
            mixed_ffi(&x, w, s, b, 64, 8).is_none(),
            "group size vs sidecar shape"
        );
        assert!(
            mixed_ffi(&x, w, s, b, 32, 4).is_none(),
            "bits vs packed width"
        );
        let narrow = MxArray::random_normal(&[4, 128], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        assert!(mixed_ffi(&narrow, w, s, b, 32, 8).is_none(), "K mismatch");
    }
}

/// Packed-row gather tests for [`QuantizedLinear::take_dequantized_rows`]:
/// every clef-loadable backend must produce rows bit-identical to
/// `dequantized_weight().take(ids)`.
mod clef_row_gather_tests {
    use super::*;
    use mlx_core::array::DType;

    fn quantize_affine(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
    ) -> (MxArray, MxArray, MxArray) {
        let mut q: *mut sys::mlx_array = std::ptr::null_mut();
        let mut s: *mut sys::mlx_array = std::ptr::null_mut();
        let mut b: *mut sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        (
            MxArray::from_handle(q, "q").unwrap(),
            MxArray::from_handle(s, "s").unwrap(),
            MxArray::from_handle(b, "b").unwrap(),
        )
    }

    fn ids_array(row_ids: &[u32]) -> MxArray {
        MxArray::from_uint32(row_ids, &[row_ids.len() as i64]).unwrap()
    }

    /// Bit-exact row parity: dequantized dtypes (f16/bf16/f32) widen to f32
    /// losslessly, so f32-vector equality is bitwise equality.
    fn assert_rows_bit_identical(got: &MxArray, want: &MxArray, ctx: &str) {
        got.eval();
        want.eval();
        let g = got
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let w = want
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_eq!(g, w, "{ctx}: gathered rows must equal dequantize-then-take");
    }

    /// A fabricated row-major Q6_K projection (`K` a whole 256-value
    /// super-block, `N` whole 64-row tiles): uint32 `[N, K*6/32]` codes,
    /// int8 `[N, 16]` sub-scales, f16 `[N, 1]` super-scales.
    fn synth_q6k(n: i64, k: i64, seed: u64) -> QuantizedLinear {
        let mut state = seed;
        let mut next_u32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let words = k * 6 / 32;
        let w: Vec<u32> = (0..n * words).map(|_| next_u32()).collect();
        let weight = MxArray::from_uint32(&w, &[n, words]).unwrap();
        let sv: Vec<f32> = (0..n * 16)
            .map(|_| (next_u32() % 255) as f32 - 127.0)
            .collect();
        let scales = MxArray::from_float32(&sv, &[n, 16])
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
        let bv: Vec<f32> = (0..n)
            .map(|_| (next_u32() % 100) as f32 * 1e-4 + 1e-3)
            .collect();
        let biases = MxArray::from_float32(&bv, &[n, 1])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        QuantizedLinear::new(weight, scales, Some(biases), None, 16, 6, "q6k".to_string())
    }

    /// A fabricated row-major Q4_K projection — the `has_min` contract the
    /// untile math must respect: uint32 `[N, K*4/32]` codes, uint8 `[N, 16]`
    /// packed (sc, m) sub-pairs, f16 `[N, 2]` `(d, dmin)` per super-block.
    fn synth_q4k(n: i64, k: i64, seed: u64) -> QuantizedLinear {
        let mut state = seed;
        let mut next_u32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let words = k * 4 / 32;
        let w: Vec<u32> = (0..n * words).map(|_| next_u32()).collect();
        let weight = MxArray::from_uint32(&w, &[n, words]).unwrap();
        let sv: Vec<i64> = (0..n * 16).map(|_| (next_u32() % 255) as i64).collect();
        let scales = MxArray::from_int64(&sv, &[n, 16])
            .unwrap()
            .astype(DType::Uint8)
            .unwrap();
        let bv: Vec<f32> = (0..n * 2)
            .map(|_| (next_u32() % 100) as f32 * 1e-4 + 1e-3)
            .collect();
        let biases = MxArray::from_float32(&bv, &[n, 2])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        QuantizedLinear::new(weight, scales, Some(biases), None, 32, 4, "q4k".to_string())
    }

    /// GGUF affine (Q8_0-style f16 sidecars, group 32): the packed gather
    /// must equal dequantize-then-take.
    #[test]
    fn affine_g32_gathered_rows_match_full_dequantize() {
        let (n, k) = (192i64, 256i64);
        let w = MxArray::random_normal(&[n, k], 0.0, 0.5, Some(DType::Float32)).unwrap();
        let (q, s, b) = quantize_affine(&w, 32, 8);
        let ql = QuantizedLinear::new(
            q,
            s.astype(DType::Float16).unwrap(),
            Some(b.astype(DType::Float16).unwrap()),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let ids: Vec<u32> = vec![0, 1, 63, 64, 65, 127, 191, 5, 5];
        let want = ql
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = ql.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "affine g32 b8");
    }

    /// Row-major K-quant: same contract (the Q4_K_M clef lm_head arrives as
    /// `q6k` on hosts without Metal tiling).
    #[test]
    fn q6k_row_major_gathered_rows_match_full_dequantize() {
        let ql = synth_q6k(192, 256, 0xC1EF_0001);
        let ids: Vec<u32> = vec![0, 63, 64, 127, 128, 191, 7];
        let want = ql
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = ql.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "q6k row-major");
    }

    /// Tiled64 K-quant: gather whole tiles, untile, then pick in-tile rows —
    /// must equal the row-major twin's dequantize-then-take, and must itself
    /// untile correctly (its own full dequant agrees too).
    #[test]
    fn q6k_t64_gathered_rows_match_full_dequantize() {
        let row_major = synth_q6k(192, 256, 0xC1EF_0001);
        let mut tiled = synth_q6k(192, 256, 0xC1EF_0001);
        assert!(
            tiled.tile_kquant_layout_any_shape().unwrap(),
            "q6k 192x256 must tile"
        );
        assert_eq!(tiled.mode(), "q6k@t64");
        let ids: Vec<u32> = vec![0, 63, 64, 127, 128, 191, 7, 100, 42];
        let want = row_major
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        // The tiled projection's own full-dequant reference agrees, so the
        // fast path is checked against BOTH references.
        let tiled_full = tiled
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        assert_rows_bit_identical(&tiled_full, &want, "q6k@t64 full dequant");
        let got = tiled.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "q6k@t64 gathered rows");
    }

    /// The has_min sibling: Q4_K carries dual `(d, dmin)` bias entries per
    /// super-block, so its Tiled64 untile unit differs from q6k's — gather,
    /// untile, and select must stay bit-exact under it.
    #[test]
    fn q4k_t64_gathered_rows_match_full_dequantize() {
        let row_major = synth_q4k(192, 256, 0xC1EF_0002);
        let mut tiled = synth_q4k(192, 256, 0xC1EF_0002);
        assert!(
            tiled.tile_kquant_layout_any_shape().unwrap(),
            "q4k 192x256 must tile"
        );
        assert_eq!(tiled.mode(), "q4k@t64");
        let ids: Vec<u32> = vec![0, 63, 64, 127, 128, 191, 7, 100, 42];
        let want = row_major
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = tiled.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "q4k@t64 gathered rows");
    }

    /// The affine K-quant contract (`a8g64@t64`): after the tile gather +
    /// untile the bytes dequantize as plain `affine`.
    #[test]
    fn affine_a8g64_t64_gathered_rows_match_full_dequantize() {
        let (n, k) = (192i64, 256i64);
        let w = MxArray::random_normal(&[n, k], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        let (q, s, b) = quantize_affine(&w, 64, 8);
        let s = s.astype(DType::BFloat16).unwrap();
        let b = b.astype(DType::BFloat16).unwrap();
        let row_major = QuantizedLinear::new(
            q.clone(),
            s.clone(),
            Some(b.clone()),
            None,
            64,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let mut tiled =
            QuantizedLinear::new(q, s, Some(b), None, 64, 8, DEFAULT_QUANT_MODE.to_string());
        assert!(
            tiled.tile_kquant_layout_any_shape().unwrap(),
            "affine 8/64 192x256 must tile"
        );
        assert_eq!(tiled.mode(), "a8g64@t64");
        let ids: Vec<u32> = vec![0, 63, 64, 127, 191, 9];
        let want = row_major
            .dequantized_weight()
            .unwrap()
            .take(&ids_array(&ids), 0)
            .unwrap();
        let got = tiled.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "a8g64@t64 gathered rows");
    }

    /// sym8 has no `mlx_dequantize` contract (`dequantized_weight` errors);
    /// the gather path decodes rows as int8 * f32 per-row scale.
    #[test]
    fn sym8_gathered_rows_scale_int8() {
        let (n, k) = (96i64, 64i64);
        let mut state = 0x5197_0001u64;
        let mut next_int = |lo: i32, hi: i32| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((state >> 33) % ((hi - lo + 1) as u64)) as i32
        };
        let q: Vec<f32> = (0..n * k).map(|_| next_int(-127, 127) as f32).collect();
        let weight = MxArray::from_float32(&q, &[n, k])
            .unwrap()
            .astype(DType::Int8)
            .unwrap();
        let sv: Vec<f32> = (0..n)
            .map(|_| 0.001 + (next_int(1, 1000) as f32) * 1e-5)
            .collect();
        let s_w = MxArray::from_float32(&sv, &[n]).unwrap();
        let ql = QuantizedLinear::new_sym8(weight.clone(), s_w.clone(), None);
        assert!(ql.dequantized_weight().is_err(), "sym8 has no dequant pack");
        let ids: Vec<u32> = vec![0, 3, 95, 3];
        let got = ql.take_dequantized_rows(&ids).unwrap();
        let want = weight
            .take(&ids_array(&ids), 0)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .mul(
                &s_w.take(&ids_array(&ids), 0)
                    .unwrap()
                    .expand_dims(-1)
                    .unwrap(),
            )
            .unwrap();
        assert_rows_bit_identical(&got, &want, "sym8 int8*scale rows");
    }

    /// Plain E4M3 keeps a resident BF16 reconstruction; the gather reads it
    /// directly (same table `dequantized_weight` returns).
    #[test]
    fn fp8_e4m3_gathered_rows_use_resident_reconstruction() {
        let recon = MxArray::random_normal(&[64, 32], 0.0, 0.1, Some(DType::BFloat16)).unwrap();
        let w = MxArray::zeros(&[64, 32], Some(DType::Uint8)).unwrap();
        let s = MxArray::full(&[64, 1], napi::Either::A(1.0f64), Some(DType::Float32)).unwrap();
        let ql = QuantizedLinear::new_fp8_e4m3(w, s, recon.clone(), None);
        let ids: Vec<u32> = vec![5, 0, 63];
        let want = recon.take(&ids_array(&ids), 0).unwrap();
        let got = ql.take_dequantized_rows(&ids).unwrap();
        assert_rows_bit_identical(&got, &want, "fp8_e4m3 resident rows");
    }

    #[test]
    fn quantized_switch_linear_outer_scale_applies_per_expert_and_preserves_dtype() -> Result<()> {
        use mlx_core::array::DType;
        // 3 experts, N=4, K=64 (NVFP4: weight [3, 4, 8] uint32, scales [3, 4, 4] uint8).
        // Pack all codes = 2 (E2M1 value 1.0) and all scales = 0x38 (E4M3 value 1.0).
        let weight_words = vec![0x2222_2222u32; 3 * 4 * 8];
        let scale_bytes = vec![0x38u8; 3 * 4 * 4];
        let outer_vals = vec![2.0f32, 0.5f32, -3.0f32];
        let weight = MxArray::from_uint32(&weight_words, &[3, 4, 8])?;
        let scales = MxArray::from_uint8(&scale_bytes, &[3, 4, 4])?;
        let outer = MxArray::from_float32(&outer_vals, &[3])?;

        let mut params = HashMap::new();
        params.insert("moe.down_proj.weight".to_string(), weight);
        params.insert("moe.down_proj.scales".to_string(), scales);
        params.insert("moe.down_proj.scale".to_string(), outer);

        let qsl = try_build_nvfp4_quantized_switch_linear(&params, "moe.down_proj")
            .expect("should build NVFP4 QuantizedSwitchLinear with .scale");
        assert!(qsl.outer_scale().is_some());

        // x: [T=2, 1, 1, K=64] BF16 ones -> raw dot per expert = 64.0
        let x = MxArray::from_float32(&vec![1.0f32; 2 * 64], &[2, 1, 1, 64])?
            .astype(DType::BFloat16)?;
        // indices: [T=2, top_k=2] -> [[0, 2], [1, 0]]
        let indices = MxArray::from_uint32(&[0, 2, 1, 0], &[2, 2])?;

        let raw = qsl.forward_without_outer_scale(&x, &indices, false)?;
        let scaled = qsl.forward(&x, &indices, false)?;
        assert_eq!(raw.dtype()?, DType::BFloat16);
        assert_eq!(scaled.dtype()?, DType::BFloat16);
        assert_eq!(scaled.shape()?.to_vec(), vec![2, 2, 1, 4]);

        let raw_vals = raw.to_float32()?;
        let scaled_vals = scaled.to_float32()?;
        for &v in raw_vals.iter() {
            assert!((v - 64.0).abs() < 1e-2, "raw expected 64.0, got {v}");
        }
        let expected_experts = [2.0f32, -3.0, 0.5, 2.0];
        for (slot, &mult) in expected_experts.iter().enumerate() {
            for j in 0..4 {
                let got = scaled_vals[slot * 4 + j];
                let want = 64.0 * mult;
                assert!(
                    (got - want).abs() < 1e-1,
                    "slot {slot} col {j}: got {got}, want {want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn nvfp4_2d_outer_scale_directions_bias_dequant_slice_concat_and_f16_overflow() -> Result<()> {
        use mlx_core::array::DType;
        // 2D NVFP4: N=8, K=64 -> weight [8, 8] uint32 (code 2 = E2M1 1.0), scales [8, 4] uint8 (0x38 = E4M3 1.0).
        // Unscaled W is all 1.0, so x = ones([1, 64]) -> raw matmul = 64.0.
        let w = MxArray::from_uint32(&vec![0x2222_2222u32; 8 * 8], &[8, 8])?;
        let s = MxArray::from_uint8(&[0x38u8; 8 * 4], &[8, 4])?;
        let bias = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8])?;

        // 1. Upstream MLX `.global_scale` (= amax): multiplies by amax / 2688.0.
        let amax = 5376.0f32; // amax / 2688.0 = 2.0
        let mut params_gs = HashMap::new();
        params_gs.insert("proj.weight".to_string(), w.clone());
        params_gs.insert("proj.scales".to_string(), s.clone());
        params_gs.insert(
            "proj.global_scale".to_string(),
            MxArray::from_float32(&[amax], &[1])?,
        );
        let mut ql_gs = try_build_nvfp4_quantized_linear_with_policy(
            &params_gs,
            "proj",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .expect("build 2D NVFP4 with global_scale");
        ql_gs.set_bias(Some(bias.clone()));
        assert_eq!(ql_gs.outer_scale().unwrap().to_float32()?[0], 2.0f32);

        let x_f32 = MxArray::ones(&[1, 64], Some(DType::Float32))?;
        let y_gs = ql_gs.forward(&x_f32)?.to_float32()?;
        // Expected: (64.0 * 2.0) + bias_j = 128.0 + (j + 1) (proves bias is NOT scaled!)
        for j in 0..8 {
            let want = 128.0 + (j + 1) as f32;
            assert!(
                (y_gs[j] - want).abs() < 1e-3,
                "2D global_scale col {j}: got {}, want {want}",
                y_gs[j]
            );
        }

        // dequantized_weight & take_dequantized_rows apply outer_scale (1.0 * 2.0 = 2.0)
        let dq = ql_gs.dequantized_weight()?.to_float32()?;
        assert!(dq.iter().all(|&v| (v - 2.0).abs() < 1e-4));
        let dq_rows = ql_gs.take_dequantized_rows(&[0, 7])?.to_float32()?;
        assert_eq!(dq_rows.len(), 2 * 64);
        assert!(dq_rows.iter().all(|&v| (v - 2.0).abs() < 1e-4));

        // concat_rows preserves NVFP4 outer_scale (and unscaled bias); slice_rows must preserve it too.
        let merged = ql_gs
            .concat_rows(&ql_gs)?
            .expect("NVFP4 concat_rows should support outer_scale");
        assert_eq!(merged.outer_scale().unwrap().to_float32()?[0], 2.0f32);
        let y_merged = merged.forward(&x_f32)?.to_float32()?;
        assert_eq!(y_merged.len(), 16);
        for j in 0..16 {
            let want = 128.0 + ((j % 8) + 1) as f32;
            assert!(
                (y_merged[j] - want).abs() < 1e-3,
                "concat_rows col {j}: got {}, want {want}",
                y_merged[j]
            );
        }
        let sliced = ql_gs.slice_rows(2, 6)?;
        assert_eq!(sliced.outer_scale().unwrap().to_float32()?[0], 2.0f32);
        let y_sl = sliced.forward(&x_f32)?.to_float32()?;
        for j in 0..4 {
            let want = 128.0 + (j + 3) as f32;
            assert!((y_sl[j] - want).abs() < 1e-3);
        }

        // 2. ModelOpt `.weight_scale_2` & GGUF `.scale` multiply DIRECTLY (NO / 2688.0).
        for sidecar in [".weight_scale_2", ".scale"] {
            let mut p = HashMap::new();
            p.insert("proj.weight".to_string(), w.clone());
            p.insert("proj.scales".to_string(), s.clone());
            p.insert(
                format!("proj{sidecar}"),
                MxArray::from_float32(&[0.5f32], &[1])?,
            );
            let ql = try_build_nvfp4_quantized_linear_with_policy(
                &p,
                "proj",
                Nvfp4OuterScalePolicy::Standard,
            )?
            .unwrap();
            let y = ql.forward(&x_f32)?.to_float32()?;
            assert!(
                y.iter().all(|&v| (v - 32.0).abs() < 1e-3),
                "{sidecar}: got {:?}",
                y.as_ref()
            );
        }

        // 3. compressed-tensors `.weight_global_scale` (= 2688 / amax): divides (1.0 / val).
        let mut p_ct = HashMap::new();
        p_ct.insert("proj.weight".to_string(), w.clone());
        p_ct.insert("proj.scales".to_string(), s.clone());
        p_ct.insert(
            "proj.weight_global_scale".to_string(),
            MxArray::from_float32(&[4.0f32], &[1])?,
        );
        let ql_ct = try_build_nvfp4_quantized_linear_with_policy(
            &p_ct,
            "proj",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .unwrap();
        let y_ct = ql_ct.forward(&x_f32)?.to_float32()?;
        assert!(y_ct.iter().all(|&v| (v - 16.0).abs() < 1e-3));

        // 4. Nemotron-H ExternalCaller policy must NOT touch `.global_scale`!
        let ql_ext = try_build_nvfp4_quantized_linear_with_policy(
            &params_gs,
            "proj",
            Nvfp4OuterScalePolicy::ExternalCaller,
        )?
        .unwrap();
        assert!(ql_ext.outer_scale().is_none());
        let y_ext = ql_ext.forward(&x_f32)?.to_float32()?;
        assert!(y_ext.iter().all(|&v| (v - 64.0).abs() < 1e-3));

        // 5. Float16 activation overflow guard: raw unscaled matmul > 65504 (F16 max),
        //    true scaled output = 50.0 (> 24.37 threshold!).
        //    Use E2M1 code 7 (6.0) + E4M3 scale 0x7E (448.0) -> each weight = 2688.0.
        //    With K=64 and x = 50 / 64 in F16, raw dot = 50 * 2688 = 134400 (overflows F16 to Inf!).
        //    With global_scale = 1.0 (outer_scale = 1 / 2688.0), true y = 50.0 (fits F16!).
        let w_max = MxArray::from_uint32(&vec![0x7777_7777u32; 8 * 8], &[8, 8])?;
        let s_max = MxArray::from_uint8(&[0x7Eu8; 8 * 4], &[8, 4])?;
        let mut p_ovf = HashMap::new();
        p_ovf.insert("ovf.weight".to_string(), w_max);
        p_ovf.insert("ovf.scales".to_string(), s_max);
        p_ovf.insert(
            "ovf.global_scale".to_string(),
            MxArray::from_float32(&[1.0f32], &[1])?,
        );
        let ql_ovf = try_build_nvfp4_quantized_linear_with_policy(
            &p_ovf,
            "ovf",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .unwrap();
        let x_f16 =
            MxArray::from_float32(&vec![50.0f32 / 64.0; 64], &[1, 64])?.astype(DType::Float16)?;
        let y_f16 = ql_ovf.forward(&x_f16)?;
        assert_eq!(y_f16.dtype()?, DType::Float16);
        let y_f16_vals = y_f16.astype(DType::Float32)?.to_float32()?;
        for &v in y_f16_vals.iter() {
            assert!(
                v.is_finite() && (v - 50.0).abs() < 0.25,
                "2D F16 overflow guard failed: got {v}"
            );
        }

        Ok(())
    }

    #[test]
    fn nvfp4_3d_outer_scale_edge_cases_and_f16_overflow() -> Result<()> {
        use mlx_core::array::DType;
        // 3D NVFP4: E=2, N=4, K=64, max E2M1 (6.0) * max E4M3 (448.0) = 2688.0 per weight.
        let w_max = MxArray::from_uint32(&vec![0x7777_7777u32; 2 * 4 * 8], &[2, 4, 8])?;
        let s_max = MxArray::from_uint8(&[0x7Eu8; 2 * 4 * 4], &[2, 4, 4])?;

        // Upstream MLX `.global_scale` [E, 1] + F16 overflow test (true output = 50.0 and 0.0)
        let mut p = HashMap::new();
        p.insert("e.weight".to_string(), w_max.clone());
        p.insert("e.scales".to_string(), s_max.clone());
        p.insert(
            "e.global_scale".to_string(),
            MxArray::from_float32(&[1.0f32, 0.0], &[2, 1])?,
        );
        let qsl = try_build_nvfp4_quantized_switch_linear_with_policy(
            &p,
            "e",
            Nvfp4OuterScalePolicy::Standard,
        )?
        .unwrap();
        assert_eq!(qsl.outer_scale().unwrap().shape()?.as_ref(), &[2]);
        let x_f16 = MxArray::from_float32(&vec![50.0f32 / 64.0; 64], &[1, 1, 1, 64])?
            .astype(DType::Float16)?;
        let idx = MxArray::from_uint32(&[0, 1], &[1, 2])?;
        let y = qsl.forward(&x_f16, &idx, false)?;
        assert_eq!(y.dtype()?, DType::Float16);
        let vals = y.astype(DType::Float32)?.to_float32()?;
        // Expert 0: 50.0 (no Inf!); Expert 1: scale 0.0 -> 0.0 (no NaN!)
        for &v in &vals[0..4] {
            assert!(v.is_finite() && (v - 50.0).abs() < 0.25, "e0 got {v}");
        }
        for &v in &vals[4..8] {
            assert!(v.is_finite() && v == 0.0, "e1 (zero scale) got {v}");
        }

        // Shape normalizations: [1, E], [E, 1, 1], scalar [1] and []
        for (raw_shape, raw_vals, want) in [
            (vec![1, 2], vec![2.0f32, 3.0], vec![2.0f32, 3.0]),
            (vec![2, 1, 1], vec![4.0f32, 5.0], vec![4.0f32, 5.0]),
            (vec![1], vec![7.0f32], vec![7.0f32, 7.0]),
            (vec![], vec![9.0f32], vec![9.0f32, 9.0]),
        ] {
            let norm = normalize_expert_outer_scale(
                &MxArray::from_float32(&raw_vals, &raw_shape)?,
                2,
                "test",
            )?;
            assert_eq!(norm.shape()?.as_ref(), &[2]);
            assert_eq!(norm.to_float32()?.as_ref(), want.as_slice());
        }

        // NaN / Inf rejection
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut p_bad = HashMap::new();
            p_bad.insert("e.weight".to_string(), w_max.clone());
            p_bad.insert("e.scales".to_string(), s_max.clone());
            p_bad.insert(
                "e.scale".to_string(),
                MxArray::from_float32(&[1.0, bad], &[2])?,
            );
            assert!(
                try_build_nvfp4_quantized_switch_linear_with_policy(
                    &p_bad,
                    "e",
                    Nvfp4OuterScalePolicy::Standard,
                )
                .is_err(),
                "must reject non-finite scale {bad}"
            );
        }

        // Conflicting sidecars rejection
        let mut p_conf = HashMap::new();
        p_conf.insert("e.weight".to_string(), w_max.clone());
        p_conf.insert("e.scales".to_string(), s_max.clone());
        p_conf.insert(
            "e.scale".to_string(),
            MxArray::from_float32(&[1.0, 1.0], &[2])?,
        );
        p_conf.insert(
            "e.global_scale".to_string(),
            MxArray::from_float32(&[2688.0, 2688.0], &[2])?,
        );
        let err = try_build_nvfp4_quantized_switch_linear_with_policy(
            &p_conf,
            "e",
            Nvfp4OuterScalePolicy::Standard,
        )
        .err()
        .expect("conflicting sidecars must error");
        assert!(err.reason.contains("Conflicting"), "{}", err.reason);

        // ExternalCaller skips auto-resolution on 3D too
        let qsl_ext = try_build_nvfp4_quantized_switch_linear_with_policy(
            &p,
            "e",
            Nvfp4OuterScalePolicy::ExternalCaller,
        )?
        .unwrap();
        assert!(qsl_ext.outer_scale().is_none());

        Ok(())
    }

    #[test]
    fn int8_prefill_nax_accuracy_epilogues_and_non_finite_propagation() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            use mlx_core::array::DType;
            use mlx_core::models::quant_dispatch::test_hooks::mode_to_str;
            use mlx_core::models::quant_dispatch::{PerLayerMode, kquant_mode_params};

            if !unsafe {
                sys::mlx_metal_is_available()
                    && sys::mlx_metal_is_nax_available()
                    && sys::mlx_default_device() == 1
            } {
                return Ok(());
            }

            fn lcg(st: &mut u32) -> u32 {
                *st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *st
            }
            fn rand_sym(st: &mut u32) -> f32 {
                // Uniform in [-1.5, 1.5]
                let u = ((lcg(st) >> 8) as f32) / ((1u32 << 24) as f32);
                (u - 0.5) * 3.0
            }
            fn build_tiled_mode(mode: PerLayerMode, n: i64, k: i64, seed: u32) -> QuantizedLinear {
                let kq = kquant_mode_params(mode).unwrap();
                let mut st = seed;
                let weight_cols = k * i64::from(kq.bits) / 32;
                let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
                let super_block = i64::from(kq.group_size) * i64::from(kq.super_ratio);
                let bias_cols = k / super_block * i64::from(kq.bias_entries_per_super_block);
                let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
                let scales_arr = if matches!(mode, PerLayerMode::Q4K | PerLayerMode::Q5K) {
                    // Unsigned (sc, m) pairs in 1..32 so weights have balanced range.
                    let scales: Vec<u8> = (0..n * scale_cols)
                        .map(|_| 1 + (lcg(&mut st) % 31) as u8)
                        .collect();
                    MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap()
                } else if mode == PerLayerMode::IQ3S {
                    // Packed uint8 companion pairs (qh byte, 4-bit scale nibble in 0..15).
                    let scales: Vec<u8> = (0..n * scale_cols)
                        .map(|idx| {
                            if idx % 2 == 0 {
                                (lcg(&mut st) & 0xFF) as u8
                            } else {
                                (lcg(&mut st) & 0x0F) as u8
                            }
                        })
                        .collect();
                    MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap()
                } else {
                    // Signed int8 scales in [-24, 24] \ {0}.
                    let scales: Vec<i8> = (0..n * scale_cols)
                        .map(|_| {
                            let v = ((lcg(&mut st) % 48) as i32) - 24;
                            if v == 0 { 1 } else { v as i8 }
                        })
                        .collect();
                    MxArray::from_int8(&scales, &[n, scale_cols]).unwrap()
                };
                // Small positive float16 super-scales to avoid bf16 overflow.
                let bias_base: u16 = if mode == PerLayerMode::IQ3S {
                    0x1c00
                } else {
                    0x2200
                };
                let biases: Vec<u16> = (0..n * bias_cols)
                    .map(|_| bias_base + (lcg(&mut st) % 0x0400) as u16)
                    .collect();
                let mut ql = QuantizedLinear::new(
                    MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                    scales_arr,
                    Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                    None,
                    kq.group_size,
                    kq.bits,
                    mode_to_str(mode).to_string(),
                );
                assert!(ql.tile_kquant_layout().unwrap(), "{mode:?} must tile");
                ql
            }

            // Q6_K stays on fast P0 BF16 p128 and must NOT claim INT8 prefill support.
            let q6k_ql = build_tiled_mode(PerLayerMode::Q6K, 128, 512, 0x6600);
            assert!(
                !q6k_ql.supports_int8_prefill(),
                "Q6K must stay on BF16 p128 and not support INT8 prefill"
            );

            let modes = [
                PerLayerMode::Q4K,
                PerLayerMode::Q5K,
                PerLayerMode::IQ3S,
                PerLayerMode::IQ4XS,
                PerLayerMode::IQ4NL,
            ];
            let n = 128i64;
            let mut st = 0x18A5_5EEDu32;

            // Exercise both odd num_sb (K=256 -> num_sb=1, K=768 -> num_sb=3)
            // and even num_sb (K=512), plus partial tail row counts across
            // BM=64 and BM=128 boundaries: M = 65, 97, 129, 161.
            for &(k, m) in &[
                (256i64, 65i64),
                (512, 65),
                (512, 97),
                (768, 129),
                (512, 161),
            ] {
                let mut x_vals: Vec<f32> = (0..m * k).map(|_| rand_sym(&mut st)).collect();
                // Make row 0 all zeros to exercise the amax <= 2^-100 zero-group branch.
                for v in &mut x_vals[0..k as usize] {
                    *v = 0.0;
                }
                let x = MxArray::from_float32(&x_vals, &[1, m, k])?.astype(DType::BFloat16)?;
                let aux_vals: Vec<f32> = (0..m * n).map(|_| rand_sym(&mut st)).collect();
                let aux = MxArray::from_float32(&aux_vals, &[1, m, n])?.astype(DType::BFloat16)?;

                let pre = PreparedInt8Prefill::try_new(&x)?
                    .expect("PreparedInt8Prefill::try_new must succeed on Metal NAX");

                for (mi, &mode) in modes.iter().enumerate() {
                    let ql =
                        build_tiled_mode(mode, n, k, 0xCAFE_0000u32 + mi as u32 * 97 + k as u32);
                    assert!(
                        ql.supports_int8_prefill(),
                        "{mode:?} must support INT8 prefill"
                    );

                    let cases: [(&str, MxArray, MxArray); 3] = [
                        (
                            "none",
                            ql.forward(&x)?,
                            ql.forward_int8_prefill(&pre)?
                                .expect("forward_int8_prefill must succeed"),
                        ),
                        (
                            "residual",
                            ql.try_store_epilogue(&x, &aux, StoreEpilogue::Residual)?
                                .expect("bf16 residual epilogue"),
                            ql.try_store_epilogue_int8_prefill(
                                &pre,
                                &aux,
                                StoreEpilogue::Residual,
                            )?
                            .expect("int8 residual epilogue"),
                        ),
                        (
                            "swiglu",
                            ql.try_store_epilogue(&x, &aux, StoreEpilogue::Swiglu)?
                                .expect("bf16 swiglu epilogue"),
                            ql.try_store_epilogue_int8_prefill(&pre, &aux, StoreEpilogue::Swiglu)?
                                .expect("int8 swiglu epilogue"),
                        ),
                    ];

                    for (ep_name, ref_arr, got_arr) in cases {
                        assert_eq!(got_arr.shape()?.as_ref(), &[1, m, n]);
                        assert_eq!(got_arr.dtype()?, DType::BFloat16);
                        let r = ref_arr.astype(DType::Float32)?.to_float32()?;
                        let g = got_arr.astype(DType::Float32)?.to_float32()?;
                        let mut dot = 0.0f64;
                        let mut rn2 = 0.0f64;
                        let mut gn2 = 0.0f64;
                        let mut diff2 = 0.0f64;
                        for (idx, (&rv, &gv)) in r.iter().zip(g.iter()).enumerate() {
                            assert!(
                                gv.is_finite(),
                                "{mode:?} K={k} M={m} ep={ep_name} idx={idx}: non-finite {gv}"
                            );
                            let rf = f64::from(rv);
                            let gf = f64::from(gv);
                            dot += rf * gf;
                            rn2 += rf * rf;
                            gn2 += gf * gf;
                            let d = gf - rf;
                            diff2 += d * d;
                        }
                        let cos = dot / (rn2.sqrt() * gn2.sqrt()).max(1e-12);
                        let rel_rmse = (diff2 / rn2.max(1e-12)).sqrt();
                        assert!(
                            cos > 0.999,
                            "{mode:?} K={k} M={m} ep={ep_name}: cosine {cos:.6} <= 0.999"
                        );
                        assert!(
                            rel_rmse < 0.02,
                            "{mode:?} K={k} M={m} ep={ep_name}: rel_rmse {rel_rmse:.6} >= 0.02"
                        );
                    }
                }
            }

            // Non-finite propagation: NaN, +Inf, -Inf must poison every column of their row
            // without corrupting neighboring rows (test odd num_sb K=256, 768 and even K=512
            // at M=129 covering all 4 SGs of tile 0 + tile 1 of BM=128).
            for &k in &[256i64, 512, 768] {
                let m = 129i64;
                let mut x_nf: Vec<f32> = (0..m * k).map(|_| rand_sym(&mut st)).collect();
                x_nf[3 * k as usize + 17] = f32::NAN;
                x_nf[31 * k as usize + 127] = f32::INFINITY;
                x_nf[64 * k as usize + (k as usize - 1)] = f32::NEG_INFINITY;
                x_nf[96 * k as usize + 63] = f32::NAN;
                x_nf[128 * k as usize + 1] = f32::INFINITY;
                let x_nf_arr = MxArray::from_float32(&x_nf, &[1, m, k])?.astype(DType::BFloat16)?;
                let aux_nf = MxArray::from_float32(&vec![0.5f32; (m * n) as usize], &[1, m, n])?
                    .astype(DType::BFloat16)?;
                let pre_nf = PreparedInt8Prefill::try_new(&x_nf_arr)?
                    .expect("PreparedInt8Prefill on non-finite input");

                for (mi, &mode) in modes.iter().enumerate() {
                    let ql =
                        build_tiled_mode(mode, n, k, 0xBEEF_0000u32 + mi as u32 * 31 + k as u32);
                    for (ep_name, got) in [
                        ("none", ql.forward_int8_prefill(&pre_nf)?.unwrap()),
                        (
                            "residual",
                            ql.try_store_epilogue_int8_prefill(
                                &pre_nf,
                                &aux_nf,
                                StoreEpilogue::Residual,
                            )?
                            .unwrap(),
                        ),
                        (
                            "swiglu",
                            ql.try_store_epilogue_int8_prefill(
                                &pre_nf,
                                &aux_nf,
                                StoreEpilogue::Swiglu,
                            )?
                            .unwrap(),
                        ),
                    ] {
                        let vals = got.astype(DType::Float32)?.to_float32()?;
                        for &bad_row in &[3usize, 31, 64, 96, 128] {
                            for col in 0..n as usize {
                                assert!(
                                    vals[bad_row * n as usize + col].is_nan(),
                                    "{mode:?} K={k} ep={ep_name}: row {bad_row} col {col} expected NaN, got {}",
                                    vals[bad_row * n as usize + col]
                                );
                            }
                        }
                        for &good_row in &[0usize, 2, 4, 32, 63, 95, 97, 127] {
                            for col in 0..n as usize {
                                assert!(
                                    vals[good_row * n as usize + col].is_finite(),
                                    "{mode:?} K={k} ep={ep_name}: clean row {good_row} col {col} got non-finite {}",
                                    vals[good_row * n as usize + col]
                                );
                            }
                        }
                    }
                }
            }

            Ok(())
        }
    }

    #[test]
    fn int8_prefill_nax_q4k_q5k_affine_cancellation_and_large_finite_activations() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            use mlx_core::array::DType;
            use mlx_core::models::quant_dispatch::test_hooks::mode_to_str;
            use mlx_core::models::quant_dispatch::{PerLayerMode, kquant_mode_params};

            if !unsafe {
                sys::mlx_metal_is_available()
                    && sys::mlx_metal_is_nax_available()
                    && sys::mlx_default_device() == 1
            } {
                return Ok(());
            }

            // Build a Tiled64 Q4_K or Q5_K weight `[N=64, K=5120]` where:
            //   - cols 0..32:  d = dmin = 1.0, sc = mn = 1, all codes q = 1 -> w = 0 exact
            //   - cols 32..48: d = dmin = half(1.0009765625) (non-bf16 11-bit half), sc = mn = 3,
            //                  all codes q = 1 -> w = 0 exact (verifies exact FP32 m-term, not bf16)
            //   - cols 48..56: d = dmin = 2^-14 (0x0400), sc = mn = 1, all codes q = 1 -> w = 0 exact
            //                  (verifies cancellation on 1e36 activations without overflow!)
            //   - cols 56..64: d = dmin = 2^-14 (0x0400), sc = mn = 1, all codes q = 0 -> w = -2^-14
            //                  (verifies finite nonzero output on 1e36 activations without overflow!)
            fn build_special_q45k(
                mode: PerLayerMode,
                k: i64,
                non_uniform: bool,
            ) -> QuantizedLinear {
                let kq = kquant_mode_params(mode).unwrap();
                let n = 64i64;
                let weight_cols = k * i64::from(kq.bits) / 32;
                let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
                let super_block = i64::from(kq.group_size) * i64::from(kq.super_ratio);
                let bias_cols = k / super_block * i64::from(kq.bias_entries_per_super_block);
                let units = (k / 32) as usize;
                let bits = kq.bits as usize;

                // One unit of 32 packed codes all equal to 1:
                let mut unit_ones = vec![0u32; bits];
                if bits == 4 {
                    unit_ones.fill(0x1111_1111u32);
                } else {
                    for j in 0..32usize {
                        let bit = j * bits;
                        unit_ones[bit / 32] |= 1u32 << (bit % 32);
                    }
                }

                let mut words = vec![0u32; (n * weight_cols) as usize];
                let mut scales = vec![1u8; (n * scale_cols) as usize];
                let mut biases = vec![0u16; (n * bias_cols) as usize];
                for row in 0..n as usize {
                    let (q_one, sc_val, d_bits) = if row < 32 {
                        (true, 1u8, 0x3c00u16) // 1.0f16
                    } else if row < 48 {
                        (true, 3u8, 0x3c01u16) // 1.0009765625f16 (non-bf16!)
                    } else if row < 56 {
                        (true, 1u8, 0x0400u16) // 2^-14 f16, q=1 -> w=0
                    } else {
                        (false, 1u8, 0x0400u16) // 2^-14 f16, q=0 -> w=-2^-14 * mn
                    };
                    if q_one {
                        for u in 0..units {
                            let base = row * weight_cols as usize + u * bits;
                            words[base..base + bits].copy_from_slice(&unit_ones);
                        }
                    }
                    let sbase = row * scale_cols as usize;
                    if non_uniform {
                        for u in 0..units {
                            let v = if (u & 1) == 1 { sc_val * 2 } else { sc_val };
                            scales[sbase + u * 2] = v;
                            scales[sbase + u * 2 + 1] = v;
                        }
                    } else {
                        scales[sbase..sbase + scale_cols as usize].fill(sc_val);
                    }
                    let bbase = row * bias_cols as usize;
                    biases[bbase..bbase + bias_cols as usize].fill(d_bits);
                }
                let mut ql = QuantizedLinear::new(
                    MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                    MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
                    Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                    None,
                    kq.group_size,
                    kq.bits,
                    mode_to_str(mode).to_string(),
                );
                assert!(ql.tile_kquant_layout().unwrap(), "{mode:?} must tile");
                assert!(ql.supports_int8_prefill(), "{mode:?} must support INT8");
                if mode == PerLayerMode::Q4K {
                    assert_eq!(
                        ql.is_q4k_uniform(),
                        !non_uniform,
                        "Q4K non_uniform={non_uniform} compaction mismatch"
                    );
                }
                ql
            }

            let m = 161i64;
            let n = 64i64;
            // Test both odd num_sb (K=768) and long even num_sb (K=5120) at M=161
            // (multi-tile BM128 + partial SG tail), covering cancellation at
            // |x| = 127/64, 1.0, 100.0, 1e10, 1e-6, and 1e36.
            for &k in &[768i64, 5120i64] {
                let mut x_vals = vec![0.0f32; (m * k) as usize];
                for row in 0..m as usize {
                    for col in 0..k as usize {
                        x_vals[row * k as usize + col] = if row < 32 {
                            // Exact Codex repro: 31 copies of 127/64 + 1 copy of 126/64 per 32-group
                            // (sum = 63.484375, which BF16 rounded to 63.5 -> drifted to ~-2.5 at K=5120).
                            if col % 32 == 31 {
                                126.0 / 64.0
                            } else {
                                127.0 / 64.0
                            }
                        } else if row < 48 {
                            // 24-bit repeating amax/127 scale (1.0 / 127.0): 31x 1.0 + 1x 0.5
                            if col % 32 == 31 { 0.5 } else { 1.0 }
                        } else if row < 80 {
                            100.0f32
                        } else if row < 112 {
                            1e10f32
                        } else if row < 144 {
                            1e-6f32
                        } else {
                            // Large finite activations (~1e36): must NOT overflow m-term to Inf/NaN!
                            1e36f32
                        };
                    }
                }
                let x = MxArray::from_float32(&x_vals, &[1, m, k])?.astype(DType::BFloat16)?;
                let pre = PreparedInt8Prefill::try_new(&x)?
                    .expect("PreparedInt8Prefill::try_new must succeed on Metal NAX");

                for (mode, non_uniform) in [
                    (PerLayerMode::Q4K, false),
                    (PerLayerMode::Q4K, true),
                    (PerLayerMode::Q5K, false),
                ] {
                    let ql = build_special_q45k(mode, k, non_uniform);
                    let out = ql
                        .forward_int8_prefill(&pre)?
                        .expect("forward_int8_prefill must succeed");
                    let got = out.astype(DType::Float32)?.to_float32()?;

                    // 1) Exact affine cancellation across K (cols 0..48, rows 0..144):
                    //    - cols 0..32 (d=1, sc=1 or {1,2}): exact 0.0 cancellation across all magnitudes
                    //    - cols 32..48 (d=1+2^-10, sc=3 or {3,6}): each 32-elem unit is 24-bit exact,
                    //      so summing 160 units exceeds 24-bit FP32; Pass-2-FIRST (`cf = m_acc +
                    //      sum(t_u)`) stays within <= 1 FP32 ULP (`rel <= 1.3e-7`, vs BF16's
                    //      ~1000x larger `-2.5` / `~1e10` drift) while cutting live acc regs 64->32.
                    let nu_scale = if non_uniform { 2.0f32 } else { 1.0f32 };
                    for row in 0..144usize {
                        for col in 0..48usize {
                            let tol = if row < 32 {
                                if col < 32 { 1e-4 } else { 2e-3 * nu_scale }
                            } else if row < 48 {
                                5e-3 * nu_scale
                            } else if row < 80 {
                                if col < 32 { 1e-2 } else { 0.25 * nu_scale }
                            } else if row < 112 {
                                if col < 32 { 1e5 } else { 4e7 * nu_scale }
                            } else if col < 32 {
                                1e-8
                            } else {
                                1e-7 * nu_scale
                            };
                            let v = got[row * n as usize + col];
                            assert!(
                                v.is_finite() && v.abs() <= tol,
                                "{mode:?} nu={non_uniform} K={k} cancel row={row} col={col}: expected ~0.0 (tol={tol}), got {v}"
                            );
                        }
                    }
                    // 2) Large finite 1e36 activations (rows 144..161, spanning BM=128 tile 1):
                    //    - cols 48..56 have w = 0 (d=dmin=2^-14, q=1) -> exact 0.0 without overflow
                    //    - cols 56..64 have w = -2^-14 * mn (q=0) -> finite -K * 1e36 * 2^-14 * avg_mn
                    let avg_mn = if non_uniform { 1.5f64 } else { 1.0f64 };
                    let expected_big = (-(k as f64) * 1e36f64 * (2.0f64).powi(-14) * avg_mn) as f32;
                    for row in 144..m as usize {
                        for col in 48..56usize {
                            let v = got[row * n as usize + col];
                            assert!(
                                v.is_finite() && v.abs() <= 1e29,
                                "{mode:?} nu={non_uniform} K={k} large-1e36-cancel row={row} col={col}: expected ~0.0, got {v}"
                            );
                        }
                        for col in 56..n as usize {
                            let v = got[row * n as usize + col];
                            assert!(
                                v.is_finite(),
                                "{mode:?} nu={non_uniform} K={k} large-1e36 row={row} col={col}: got non-finite {v}"
                            );
                            let rel = ((v - expected_big) / expected_big).abs();
                            assert!(
                                rel < 0.02,
                                "{mode:?} nu={non_uniform} K={k} large-1e36 row={row} col={col}: got {v}, expected {expected_big} (rel={rel})"
                            );
                        }
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn int8_prefill_nax_iq3s_and_q4k_swiglu_i8out_and_bm128_edge_cases() -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
        #[cfg(target_os = "macos")]
        {
            use mlx_core::array::DType;
            use mlx_core::models::quant_dispatch::test_hooks::mode_to_str;
            use mlx_core::models::quant_dispatch::{PerLayerMode, kquant_mode_params};
            use std::ffi::CString;

            if !unsafe {
                sys::mlx_metal_is_available()
                    && sys::mlx_metal_is_nax_available()
                    && sys::mlx_default_device() == 1
            } {
                return Ok(());
            }

            fn lcg(st: &mut u32) -> u32 {
                *st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *st
            }
            fn rand_sym(st: &mut u32) -> f32 {
                let u = ((lcg(st) >> 8) as f32) / ((1u32 << 24) as f32);
                (u - 0.5) * 3.0
            }
            fn bits_f32(a: &MxArray) -> Result<Vec<u32>> {
                Ok(a.to_float32()?.iter().copied().map(f32::to_bits).collect())
            }
            fn build_t64(mode: PerLayerMode, n: i64, k: i64, seed: u32) -> QuantizedLinear {
                let kq = kquant_mode_params(mode).unwrap();
                let mut st = seed;
                let weight_cols = k * i64::from(kq.bits) / 32;
                let scale_cols = k / i64::from(kq.group_size) * i64::from(kq.scale_bytes_per_group);
                let super_block = i64::from(kq.group_size) * i64::from(kq.super_ratio);
                let bias_cols = k / super_block * i64::from(kq.bias_entries_per_super_block);
                let words: Vec<u32> = (0..n * weight_cols).map(|_| lcg(&mut st)).collect();
                let scales: Vec<u8> = if mode == PerLayerMode::IQ3S {
                    (0..n * scale_cols)
                        .map(|idx| {
                            if idx % 2 == 0 {
                                (lcg(&mut st) & 0xFF) as u8
                            } else {
                                (lcg(&mut st) & 0x0F) as u8
                            }
                        })
                        .collect()
                } else {
                    (0..n * scale_cols)
                        .map(|_| 1 + (lcg(&mut st) % 31) as u8)
                        .collect()
                };
                let bias_base: u16 = if mode == PerLayerMode::IQ3S {
                    0x1c00
                } else {
                    0x2200
                };
                let biases: Vec<u16> = (0..n * bias_cols)
                    .map(|_| bias_base + (lcg(&mut st) % 0x0400) as u16)
                    .collect();
                let mut ql = QuantizedLinear::new(
                    MxArray::from_uint32(&words, &[n, weight_cols]).unwrap(),
                    MxArray::from_uint8(&scales, &[n, scale_cols]).unwrap(),
                    Some(MxArray::from_float16(&biases, &[n, bias_cols]).unwrap()),
                    None,
                    kq.group_size,
                    kq.bits,
                    mode_to_str(mode).to_string(),
                );
                assert!(ql.tile_kquant_layout().unwrap(), "{mode:?} must tile");
                ql
            }

            let mut st = 0x51A8_C0DEu32;

            // 1) Bit-exact `swiglu_i8out` parity for `IQ3_S` BM128 (8 SGs / 256 threads)
            //    and non-uniform `Q4_K` BM64 across odd/even `num_sb`, `tail_cols > 0`
            //    (`N = 256, 768`) and `tail_cols == 0` (`N = 512`), `M` crossing
            //    BM=64 and BM=128 boundaries (`65, 96, 97, 128, 129, 161`), and NaN/Inf
            //    in both `x` and `gate`.
            for mode in [PerLayerMode::IQ3S, PerLayerMode::Q4K] {
                for &(k, n) in &[(256i64, 256i64), (768, 256), (512, 512), (512, 768)] {
                    let ql = build_t64(mode, n, k, 0x9100 + k as u32 + n as u32);
                    for m in [65i64, 96, 97, 128, 129, 161] {
                        let mut x_vals: Vec<f32> = (0..m * k).map(|_| rand_sym(&mut st)).collect();
                        let mut g_vals: Vec<f32> = (0..m * n).map(|_| rand_sym(&mut st)).collect();
                        // Row 0 all zeros (zero-group branch); inject non-finite into x and gate
                        // on separate rows to verify exact 0x7fc00000 poisoning + clean neighbors.
                        for v in &mut x_vals[0..k as usize] {
                            *v = 0.0;
                        }
                        x_vals[3 * k as usize + 5] = f32::NAN;
                        g_vals[33 * n as usize + 7] = f32::INFINITY;
                        if m > 128 {
                            x_vals[128 * k as usize + 11] = f32::NEG_INFINITY;
                        }
                        let x_arr =
                            MxArray::from_float32(&x_vals, &[1, m, k])?.astype(DType::BFloat16)?;
                        let gate_arr =
                            MxArray::from_float32(&g_vals, &[1, m, n])?.astype(DType::BFloat16)?;
                        let pre = PreparedInt8Prefill::try_new(&x_arr)?
                            .expect("PreparedInt8Prefill must succeed");
                        let bf16_act = ql
                            .try_store_epilogue_int8_prefill(
                                &pre,
                                &gate_arr,
                                StoreEpilogue::Swiglu,
                            )?
                            .expect("swiglu bf16 epilogue must succeed");
                        let expected = PreparedInt8Prefill::try_new(&bf16_act)?
                            .expect("separate quantize must succeed");
                        let fused = ql
                            .try_swiglu_i8out_int8_prefill(&pre, &gate_arr)?
                            .expect("fused swiglu_i8out must succeed");

                        assert_eq!(fused.orig_shape, expected.orig_shape);
                        assert_eq!(
                            fused.xq.to_int8()?,
                            expected.xq.to_int8()?,
                            "{mode:?} K={k} N={n} M={m}: swiglu_i8out xq mismatch"
                        );
                        assert_eq!(
                            bits_f32(&fused.x_sa)?,
                            bits_f32(&expected.x_sa)?,
                            "{mode:?} K={k} N={n} M={m}: swiglu_i8out x_sa mismatch"
                        );
                        assert_eq!(
                            bits_f32(&fused.x_ysum)?,
                            bits_f32(&expected.x_ysum)?,
                            "{mode:?} K={k} N={n} M={m}: swiglu_i8out x_ysum mismatch"
                        );
                    }
                }
            }

            // 2) Direct C++ ABI coverage for small M < 65 (M = 1, 33, 64) on Q4_K BM64,
            //    Q5_K BM128, and IQ3_S BM128 (plain + res + swiglu + swiglu_i8out),
            //    confirming `sg_has_rows` guards unused SGs with zero OOB reads/writes.
            let k = 768i64; // odd num_sb = 3
            let n = 256i64; // N % 256 == 0 with tail_cols = 8 > 0 in out_x_ysum
            for mode in [PerLayerMode::Q4K, PerLayerMode::Q5K, PerLayerMode::IQ3S] {
                let ql = build_t64(mode, n, k, 0xA200 + mode as u32);
                let mode_c = CString::new(ql.mode()).unwrap();
                let biases = ql.get_biases().expect("tiled K-quant has biases");
                for m in [1i64, 33, 64] {
                    let x_vals: Vec<f32> = (0..m * k).map(|_| rand_sym(&mut st)).collect();
                    let aux_vals: Vec<f32> = (0..m * n).map(|_| rand_sym(&mut st)).collect();
                    let x_arr =
                        MxArray::from_float32(&x_vals, &[1, m, k])?.astype(DType::BFloat16)?;
                    let aux_arr =
                        MxArray::from_float32(&aux_vals, &[1, m, n])?.astype(DType::BFloat16)?;

                    let mut q_xq = std::ptr::null_mut();
                    let mut q_sa = std::ptr::null_mut();
                    let mut q_ys = std::ptr::null_mut();
                    assert_eq!(
                        unsafe {
                            sys::mlx_kquant_quantize_prefill_int8(
                                x_arr.as_raw_ptr(),
                                &mut q_xq,
                                &mut q_sa,
                                &mut q_ys,
                            )
                        },
                        1,
                        "quantize_prefill_int8 must succeed at M={m}"
                    );
                    let xq = MxArray::from_handle(q_xq, "small_m_xq")?;
                    let x_sa = MxArray::from_handle(q_sa, "small_m_xsa")?;
                    let x_ysum = MxArray::from_handle(q_ys, "small_m_xys")?;
                    let orig_shape = [1i64, m, k];

                    for (ep, ep_name) in [(0, "none"), (1, "res"), (2, "swiglu")] {
                        let mut out_ptr = std::ptr::null_mut();
                        let aux_ptr = if ep == 0 {
                            std::ptr::null_mut()
                        } else {
                            aux_arr.as_raw_ptr()
                        };
                        assert_eq!(
                            unsafe {
                                sys::mlx_kquant_matmul_int8(
                                    xq.as_raw_ptr(),
                                    x_sa.as_raw_ptr(),
                                    x_ysum.as_raw_ptr(),
                                    ql.get_weight().as_raw_ptr(),
                                    ql.get_scales().as_raw_ptr(),
                                    biases.as_raw_ptr(),
                                    aux_ptr,
                                    orig_shape.as_ptr(),
                                    orig_shape.len(),
                                    mode_c.as_ptr(),
                                    ep,
                                    &mut out_ptr,
                                )
                            },
                            1,
                            "{mode:?} M={m} ep={ep_name}: mlx_kquant_matmul_int8 must succeed"
                        );
                        let got = MxArray::from_handle(out_ptr, "small_m_out")?;
                        let ref_arr = if ep == 0 {
                            ql.forward(&x_arr)?
                        } else if ep == 1 {
                            ql.forward(&x_arr)?.add(&aux_arr)?
                        } else {
                            let y = ql.forward(&x_arr)?;
                            mlx_core::nn::Activations::swiglu_compiled(&aux_arr, &y)?
                        };
                        let r = ref_arr.astype(DType::Float32)?.to_float32()?;
                        let g = got.astype(DType::Float32)?.to_float32()?;
                        let (mut dot, mut rn2, mut gn2) = (0.0f64, 0.0f64, 0.0f64);
                        for (&rv, &gv) in r.iter().zip(g.iter()) {
                            assert!(
                                gv.is_finite(),
                                "{mode:?} M={m} ep={ep_name}: non-finite {gv}"
                            );
                            dot += f64::from(rv) * f64::from(gv);
                            rn2 += f64::from(rv) * f64::from(rv);
                            gn2 += f64::from(gv) * f64::from(gv);
                        }
                        let cos = dot / (rn2.sqrt() * gn2.sqrt()).max(1e-12);
                        assert!(
                            cos > 0.999,
                            "{mode:?} M={m} ep={ep_name}: cosine {cos:.6} <= 0.999"
                        );

                        if ep == 2 && matches!(mode, PerLayerMode::Q4K | PerLayerMode::IQ3S) {
                            let mut s_xq = std::ptr::null_mut();
                            let mut s_sa = std::ptr::null_mut();
                            let mut s_ys = std::ptr::null_mut();
                            assert_eq!(
                                unsafe {
                                    sys::mlx_kquant_quantize_prefill_int8(
                                        got.as_raw_ptr(),
                                        &mut s_xq,
                                        &mut s_sa,
                                        &mut s_ys,
                                    )
                                },
                                1
                            );
                            let exp_xq = MxArray::from_handle(s_xq, "exp_xq")?;
                            let exp_sa = MxArray::from_handle(s_sa, "exp_sa")?;
                            let exp_ys = MxArray::from_handle(s_ys, "exp_ys")?;

                            let mut f_xq = std::ptr::null_mut();
                            let mut f_sa = std::ptr::null_mut();
                            let mut f_ys = std::ptr::null_mut();
                            assert_eq!(
                                unsafe {
                                    sys::mlx_kquant_matmul_int8_swiglu_i8out(
                                        xq.as_raw_ptr(),
                                        x_sa.as_raw_ptr(),
                                        x_ysum.as_raw_ptr(),
                                        ql.get_weight().as_raw_ptr(),
                                        ql.get_scales().as_raw_ptr(),
                                        biases.as_raw_ptr(),
                                        aux_arr.as_raw_ptr(),
                                        orig_shape.as_ptr(),
                                        orig_shape.len(),
                                        mode_c.as_ptr(),
                                        &mut f_xq,
                                        &mut f_sa,
                                        &mut f_ys,
                                    )
                                },
                                1,
                                "{mode:?} M={m}: swiglu_i8out must succeed"
                            );
                            let fused_xq = MxArray::from_handle(f_xq, "fused_xq")?;
                            let fused_sa = MxArray::from_handle(f_sa, "fused_sa")?;
                            let fused_ys = MxArray::from_handle(f_ys, "fused_ys")?;
                            assert_eq!(
                                fused_xq.to_int8()?,
                                exp_xq.to_int8()?,
                                "{mode:?} M={m}: small-M swiglu_i8out xq mismatch"
                            );
                            assert_eq!(
                                bits_f32(&fused_sa)?,
                                bits_f32(&exp_sa)?,
                                "{mode:?} M={m}: small-M swiglu_i8out x_sa mismatch"
                            );
                            assert_eq!(
                                bits_f32(&fused_ys)?,
                                bits_f32(&exp_ys)?,
                                "{mode:?} M={m}: small-M swiglu_i8out x_ysum mismatch"
                            );
                        }
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn standard_bf16_lm_head_nax_matches_standard_linear_and_is_row_invariant() -> Result<()> {
        use mlx_core::array::DType;
        let metal_nax =
            unsafe { sys::mlx_metal_is_available() && sys::mlx_metal_is_nax_available() };
        let (v, k) = (256i64, 256i64);
        unsafe { sys::mlx_seed(0xBF16_1001) };
        let w = MxArray::random_normal(&[v, k], 0.0, 0.05, Some(DType::BFloat16))?;
        w.eval();
        let lin = Linear::from_weights(&w, None)?;
        let proj = LinearProj::Standard(lin);

        let x32 = MxArray::random_normal(&[4, 8, k], 0.0, 0.5, Some(DType::BFloat16))?;
        x32.eval();
        let x8 = x32.slice_axis(0, 0, 1)?;
        let x16 = x32.slice_axis(0, 0, 2)?;
        let x1 = x8.slice_axis(1, 0, 1)?;

        // M=1 falls back to standard BF16 forward.
        let y1 = proj.forward_logits(&x1)?;
        assert_eq!(y1.dtype()?, DType::BFloat16);

        // Reference: standard BF16 Linear::forward and FP32 matmul of BF16 input against BF16 weight.
        let std_bf16_32 = proj.forward(&x32)?;
        assert_eq!(std_bf16_32.dtype()?, DType::BFloat16);
        let ref32 = x32
            .reshape(&[32, k])?
            .astype(DType::Float32)?
            .matmul(&w.astype(DType::Float32)?.transpose(None)?)?;
        let ref32_vals = ref32.to_float32()?;

        for (lanes, x) in [(1i64, &x8), (2, &x16), (4, &x32)] {
            let got_logits = proj.forward_logits(x)?;
            let got_keep = proj.forward_logits_keep_f32(x)?;
            let got_lanes = proj.forward_logits_lanes(x)?;
            let expected_shape = [lanes, 8, v];
            assert_eq!(got_logits.shape()?.as_ref(), &expected_shape);
            assert_eq!(got_keep.shape()?.as_ref(), &expected_shape);
            assert_eq!(got_lanes.shape()?.as_ref(), &expected_shape);
            assert_eq!(got_logits.dtype()?, DType::BFloat16);
            assert_eq!(got_lanes.dtype()?, DType::BFloat16);
            if metal_nax {
                assert_eq!(got_keep.dtype()?, DType::Float32);
            } else {
                assert_eq!(got_keep.dtype()?, DType::BFloat16);
            }
            let got_bf16 = got_logits.to_uint16_native()?;
            let lanes_bf16 = got_lanes.to_uint16_native()?;
            assert_eq!(
                got_bf16, lanes_bf16,
                "lanes={lanes}: forward_logits vs forward_logits_lanes BF16 bits"
            );
            let got_vals = got_logits.astype(DType::Float32)?.to_float32()?;
            let keep_vals = got_keep.astype(DType::Float32)?.to_float32()?;
            assert_eq!(got_vals.len(), (lanes * 8 * v) as usize);
            let mut max_abs_bf16 = 0.0f32;
            let mut max_abs_f32 = 0.0f32;
            for (idx, (&g, &f)) in got_vals.iter().zip(keep_vals.iter()).enumerate() {
                max_abs_bf16 = max_abs_bf16.max((g - ref32_vals[idx]).abs());
                max_abs_f32 = max_abs_f32.max((f - ref32_vals[idx]).abs());
            }
            assert!(
                max_abs_bf16 < 2e-2,
                "lanes={lanes}: BF16 max abs error vs f32 reference {max_abs_bf16} too large"
            );
            assert!(
                max_abs_f32 < 5e-3,
                "lanes={lanes}: keep_f32 max abs error vs f32 reference {max_abs_f32} too large"
            );
        }

        // Lane 0 rows must be bit-identical across M=8, M=16, and M=32 for both BF16 and F32!
        if metal_nax {
            let b8 = proj.forward_logits(&x8)?.to_uint16_native()?;
            let b16 = proj
                .forward_logits_lanes(&x16)?
                .slice_axis(0, 0, 1)?
                .to_uint16_native()?;
            let b32 = proj
                .forward_logits_lanes(&x32)?
                .slice_axis(0, 0, 1)?
                .to_uint16_native()?;
            assert_eq!(b8, b16, "M=8 vs M=16 lane-0 BF16 bit invariance");
            assert_eq!(b8, b32, "M=8 vs M=32 lane-0 BF16 bit invariance");

            let f8: Vec<u32> = proj
                .forward_logits_keep_f32(&x8)?
                .to_float32()?
                .iter()
                .map(|f| f.to_bits())
                .collect();
            let f16: Vec<u32> = proj
                .forward_logits_keep_f32(&x16)?
                .slice_axis(0, 0, 1)?
                .to_float32()?
                .iter()
                .map(|f| f.to_bits())
                .collect();
            let f32_l0: Vec<u32> = proj
                .forward_logits_keep_f32(&x32)?
                .slice_axis(0, 0, 1)?
                .to_float32()?
                .iter()
                .map(|f| f.to_bits())
                .collect();
            assert_eq!(f8, f16, "M=8 vs M=16 lane-0 F32 bit invariance");
            assert_eq!(f8, f32_l0, "M=8 vs M=32 lane-0 F32 bit invariance");
        }
        Ok(())
    }
}

mod cuda_phase3c_tests {
    use super::*;
    use mlx_core::array::DType;

    #[test]
    fn detect_q8_symmetric_128_f16_keeps_biases_and_rejects_asymmetric() -> Result<()> {
        let (n, k) = (64i64, 512i64);
        let groups = (n * (k / 32)) as usize;
        let weight =
            MxArray::from_uint32(&vec![0x8182_8384u32; (n * (k / 4)) as usize], &[n, k / 4])?;
        let scale_f32: Vec<f32> = (0..groups)
            .map(|i| ((i % 17) as f32 + 1.0) * 0.0025)
            .collect();
        let scales_u16: Vec<u16> = scale_f32
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let sym_biases_u16: Vec<u16> = scales_u16
            .iter()
            .map(|&bits| {
                let s = half::f16::from_bits(bits).to_f32();
                half::f16::from_f32(-128.0 * s).to_bits()
            })
            .collect();
        let asym_biases_u16: Vec<u16> = sym_biases_u16
            .iter()
            .enumerate()
            .map(|(i, &bits)| {
                if i == 0 {
                    half::f16::from_f32(half::f16::from_bits(bits).to_f32() + 0.5).to_bits()
                } else {
                    bits
                }
            })
            .collect();

        let scales = MxArray::from_float16(&scales_u16, &[n, k / 32])?;
        let sym_biases = MxArray::from_float16(&sym_biases_u16, &[n, k / 32])?;
        let asym_biases = MxArray::from_float16(&asym_biases_u16, &[n, k / 32])?;

        let mut sym = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(sym_biases),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(!sym.is_q8_symmetric_128());
        assert!(sym.detect_q8_symmetric_128_f16()?);
        assert!(sym.is_q8_symmetric_128());
        assert!(sym.get_biases().is_some(), "biases must remain intact");

        // Survives concat_rows and finalize_packed_q_gate_block.
        let merged = sym
            .concat_rows(&sym)?
            .expect("symmetric Q8_0 rows must concatenate");
        assert!(merged.is_q8_symmetric_128());
        let mut qg = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            sym.get_biases().cloned(),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(qg.detect_q8_symmetric_128_f16()?);
        assert!(qg.finalize_packed_q_gate_block(2, 16)?);
        assert!(qg.is_q8_symmetric_128());

        let mut asym = QuantizedLinear::new(
            weight,
            scales,
            Some(asym_biases),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(!asym.detect_q8_symmetric_128_f16()?);
        assert!(!asym.is_q8_symmetric_128());
        Ok(())
    }

    #[test]
    fn cuda_q8_f16_prefill_and_few_apply_additive_bias_at_k512() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }
        // Matches shared_expert.down_proj K=512 (smaller N=256 for fast test).
        let (n, k) = (256i64, 512i64);
        let packed: Vec<u32> = (0..(n * (k / 4)) as usize)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect();
        let scales_u16: Vec<u16> = (0..(n * (k / 32)) as usize)
            .map(|i| half::f16::from_f32(((i % 13) as f32 + 1.0) * 0.002).to_bits())
            .collect();
        let biases_u16: Vec<u16> = scales_u16
            .iter()
            .map(|&bits| {
                half::f16::from_f32(-128.0 * half::f16::from_bits(bits).to_f32()).to_bits()
            })
            .collect();
        let bias_vals: Vec<f32> = (0..n as usize).map(|i| (i as f32 - 128.0) * 0.05).collect();
        let bias = MxArray::from_float32(&bias_vals, &[n])?;

        let mut ql = QuantizedLinear::new(
            MxArray::from_uint32(&packed, &[n, k / 4])?,
            MxArray::from_float16(&scales_u16, &[n, k / 32])?,
            Some(MxArray::from_float16(&biases_u16, &[n, k / 32])?),
            Some(bias.clone()),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(ql.detect_q8_symmetric_128_f16()?);
        let ref_w_t = ql
            .dequantize_current_weight()?
            .astype(DType::Float32)?
            .transpose(Some(&[1, 0]))?;

        for m in [8i64, 32, 128] {
            let x = MxArray::random_normal(&[1, m, k], 0.0, 0.25, Some(DType::BFloat16))?;
            let got = ql.forward(&x)?;
            assert_eq!(got.dtype()?, DType::BFloat16);
            assert!(
                !ql.cuda_dense_prefill_resident(),
                "Q8_0 F16 K=512 M={m} must use direct CUDA kernel, not dense BF16 cache"
            );
            let want = x.astype(DType::Float32)?.matmul(&ref_w_t)?.add(&bias)?;
            let a = got.astype(DType::Float32)?.to_float32()?;
            let e = want.to_float32()?;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&av, &ev) in a.iter().zip(e.iter()) {
                let d = f64::from(av - ev);
                err_sq += d * d;
                ref_sq += f64::from(ev) * f64::from(ev);
            }
            let nrmse = (err_sq / ref_sq.max(1e-12)).sqrt();
            let lim = if m >= 128 { 1.5e-2 } else { 6e-3 };
            assert!(
                nrmse <= lim,
                "Q8_0+bias K=512 M={m}: nrmse={nrmse:.3e} > {lim:.3e}"
            );
        }
        Ok(())
    }

    #[test]
    fn cuda_nvfp4_dense_few_and_prefill_outer_scale_bias_and_cache_invalidation() -> Result<()> {
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }
        // Test both 128-aligned N (hits Blackwell FP4 TC qqmm_impl at M>=64) and
        // non-128-aligned N=96 (hits exact BF16 TC fallback inside Hy4Nvfp4PrefillCuda).
        let k = 128i64;
        for n in [128i64, 96i64] {
            // E2M1 code 2 = 1.0; E4M3 0x38 = 1.0 -> all weights = 1.0.
            let w =
                MxArray::from_uint32(&vec![0x2222_2222u32; (n * (k / 8)) as usize], &[n, k / 8])?;
            let s1 = MxArray::from_uint8(&vec![0x38u8; (n * (k / 16)) as usize], &[n, k / 16])?;
            let bias_vals: Vec<f32> = (0..n as usize).map(|j| (j as f32 + 1.0) * 0.25).collect();
            let bias = MxArray::from_float32(&bias_vals, &[n])?;

            let mut ql = QuantizedLinear::new(
                w,
                s1,
                None,
                Some(bias),
                NVFP4_GROUP_SIZE,
                NVFP4_BITS,
                NVFP4_MODE.to_string(),
            )
            .with_outer_scale(MxArray::from_float32(&[0.5f32], &[1])?);

            // Use x = 0.75 so amax/6.0 = 0.125 (exact power of 2 in E4M3FN) and
            // 0.75 / 0.125 = 6.0 (exact in E2M1), keeping Blackwell FP4xFP4 qqmm exact.
            for m in [1i64, 8, 32, 64] {
                let x = MxArray::from_float32(&vec![0.75f32; (m * k) as usize], &[1, m, k])?
                    .astype(DType::BFloat16)?;
                let y = ql.forward(&x)?;
                assert_eq!(y.dtype()?, DType::BFloat16);
                let vals = y.astype(DType::Float32)?.to_float32()?;
                // Raw dot = 128 * 0.75 = 96.0; scaled by outer_scale 0.5 -> 48.0; + bias_j (unscaled!).
                for row in 0..m as usize {
                    for j in 0..n as usize {
                        let want = 48.0 + (j as f32 + 1.0) * 0.25;
                        let got = vals[row * n as usize + j];
                        assert!(
                            (got - want).abs() < 0.5,
                            "NVFP4 N={n} M={m} row={row} col={j}: got {got}, want {want}"
                        );
                    }
                }
            }

            // `forward_keep_f32` preserves Float32 when `outer_scale` is present.
            let x64 = MxArray::from_float32(&vec![0.75f32; (64 * k) as usize], &[1, 64, k])?
                .astype(DType::BFloat16)?;
            let y_f32 = ql.forward_keep_f32(&x64)?;
            assert_eq!(y_f32.dtype()?, DType::Float32);

            // `set_scales` must invalidate cached pre-swizzled scales: E4M3 0x40 = 2.0.
            let s2 = MxArray::from_uint8(&vec![0x40u8; (n * (k / 16)) as usize], &[n, k / 16])?;
            ql.set_scales(s2);
            let y2 = ql.forward(&x64)?.astype(DType::Float32)?.to_float32()?;
            // Raw dot = 256 * 0.75 = 192.0; * 0.5 -> 96.0; + bias_j.
            for j in 0..n as usize {
                let want = 96.0 + (j as f32 + 1.0) * 0.25;
                assert!(
                    (y2[j] - want).abs() < 0.5,
                    "NVFP4 post-set_scales N={n} col={j}: got {}, want {want}",
                    y2[j]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_kquant_k512_prefill_and_few_use_packed_kernels_and_persistent_workspace() -> Result<()>
    {
        use mlx_core::models::quant_dispatch::kquant_mode_tiled_enabled;
        if mlx_core::accelerator::host_has_cuda() {
            for mode in [
                PerLayerMode::Q3K,
                PerLayerMode::Q4K,
                PerLayerMode::Q5K,
                PerLayerMode::Q6K,
                PerLayerMode::IQ4NL,
                PerLayerMode::IQ4XS,
            ] {
                assert!(
                    kquant_mode_tiled_enabled(mode),
                    "{mode:?} must tile on CUDA"
                );
            }
            assert!(!kquant_mode_tiled_enabled(PerLayerMode::Q2K));
        }
        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }
        let (n, k) = (128i64, 512i64);
        let packed: Vec<u32> = (0..(n * (k / 8)) as usize)
            .map(|i| 0x0123_4567u32.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
            .collect();
        let scales_u8: Vec<u8> = (0..(n * (k / 16)) as usize)
            .map(|i| (i % 47 + 1) as u8)
            .collect();
        let biases_u16: Vec<u16> = (0..(n * (k / 128)) as usize)
            .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
            .collect();
        let weight = MxArray::from_uint32(&packed, &[n, k / 8])?;
        let scales = MxArray::from_uint8(&scales_u8, &[n, k / 16])?;
        let biases = MxArray::from_float16(&biases_u16, &[n, k / 128])?;

        let mut tiled = QuantizedLinear::new(
            weight.clone(),
            scales.clone(),
            Some(biases.clone()),
            None,
            32,
            4,
            "q4k".to_string(),
        );
        assert!(tiled.tile_kquant_layout()?);

        // Run M=8 (few), M=64 (prefill #1), and M=128 (prefill #2, growing persistent workspace).
        for m in [8i64, 64, 128] {
            let x = MxArray::random_normal(&[1, m, k], 0.0, 0.5, Some(DType::BFloat16))?;
            let got = tiled.forward(&x)?;
            assert!(
                !tiled.cuda_dense_prefill_resident(),
                "Q4K@t64 K=512 M={m} must use packed CUDA kernel, not dense BF16 cache"
            );
            let reference = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        weight.as_raw_ptr(),
                        scales.as_raw_ptr(),
                        biases.as_raw_ptr(),
                        true,
                        32,
                        4,
                        c"q4k".as_ptr(),
                    )
                },
                "q4k k512 reference",
            )?;
            let actual = got.astype(DType::Float32)?.to_float32()?;
            let expected = reference.astype(DType::Float32)?.to_float32()?;
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                err += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 5e-4, "Q4K@t64 K=512 M={m}: NMSE={nmse}");
        }
        Ok(())
    }

    #[test]
    fn cuda_kquant_prefill_workspace_releases_on_idle_and_reuses() -> Result<()> {
        use mlx_core::array::memory::{
            clear_cache, get_active_memory, get_cache_memory, synchronize,
        };

        if !mlx_core::accelerator::cuda_ops_available() {
            return Ok(());
        }

        synchronize();
        clear_cache();
        let baseline_active = get_active_memory();

        let make_tiled_q4k =
            |n: i64, k: i64, seed: u32| -> Result<(QuantizedLinear, MxArray, MxArray, MxArray)> {
                let packed: Vec<u32> = (0..(n * (k / 8)) as usize)
                    .map(|i| seed.wrapping_mul(i as u32 + 1) ^ 0x5a5a_5a5a)
                    .collect();
                let scales_u8: Vec<u8> = (0..(n * (k / 16)) as usize)
                    .map(|i| ((i + seed as usize) % 47 + 1) as u8)
                    .collect();
                let biases_u16: Vec<u16> = (0..(n * (k / 128)) as usize)
                    .map(|i| half::f16::from_f32(if i % 2 == 0 { 0.01 } else { 0.001 }).to_bits())
                    .collect();
                let weight = MxArray::from_uint32(&packed, &[n, k / 8])?;
                let scales = MxArray::from_uint8(&scales_u8, &[n, k / 16])?;
                let biases = MxArray::from_float16(&biases_u16, &[n, k / 128])?;
                let mut ql = QuantizedLinear::new(
                    weight.clone(),
                    scales.clone(),
                    Some(biases.clone()),
                    None,
                    32,
                    4,
                    "q4k".to_string(),
                );
                assert!(ql.tile_kquant_layout()?);
                Ok((ql, weight, scales, biases))
            };

        let check_nmse = |label: &str,
                          got: &MxArray,
                          x: &MxArray,
                          w: &MxArray,
                          s: &MxArray,
                          b: &MxArray|
         -> Result<()> {
            let reference = MxArray::from_handle(
                unsafe {
                    sys::mlx_quantized_matmul(
                        x.as_raw_ptr(),
                        w.as_raw_ptr(),
                        s.as_raw_ptr(),
                        b.as_raw_ptr(),
                        true,
                        32,
                        4,
                        c"q4k".as_ptr(),
                    )
                },
                "q4k workspace test reference",
            )?;
            let actual = got.astype(DType::Float32)?.to_float32()?;
            let expected = reference.astype(DType::Float32)?.to_float32()?;
            let mut err = 0.0f64;
            let mut norm = 0.0f64;
            for (&a, &e) in actual.iter().zip(expected.iter()) {
                err += f64::from(a - e).powi(2);
                norm += f64::from(e).powi(2);
            }
            let nmse = err / norm.max(f64::MIN_POSITIVE);
            assert!(nmse < 5e-4, "{label}: NMSE={nmse}");
            Ok(())
        };

        // Run two full cycles (allocate -> reuse & grow -> idle release -> reallocate -> release).
        for cycle in 0..2 {
            {
                let k = 512i64;
                let (ql1, w1, s1, b1) = make_tiled_q4k(128, k, 0x0123_4567 + cycle)?;
                let (ql2, w2, s2, b2) = make_tiled_q4k(256, k, 0x0765_4321 + cycle)?;

                // Batched single-op KQuantPrefill reuse in one CUDA Graph (M=64) + growth (M=256).
                for m in [64i64, 256] {
                    // Use deterministic host BF16 input (avoids touching MLX's global RNG KeySequence).
                    let x_bits: Vec<u16> = (0..(m * k) as usize)
                        .map(|i| {
                            let v = ((((i as u32)
                                .wrapping_mul(1664525)
                                .wrapping_add(1013904223 ^ cycle))
                                >> 16) as f32
                                / 32768.0
                                - 1.0)
                                * 0.5;
                            half::bf16::from_f32(v).to_bits()
                        })
                        .collect();
                    let x = MxArray::from_bfloat16(&x_bits, &[1, m, k])?;
                    let y1 = ql1.forward(&x)?;
                    let y2 = ql2.forward(&x)?;
                    MxArray::eval_arrays(&[&y1, &y2])?;
                    check_nmse(
                        &format!("cycle={cycle} single1 M={m}"),
                        &y1,
                        &x,
                        &w1,
                        &s1,
                        &b1,
                    )?;
                    check_nmse(
                        &format!("cycle={cycle} single2 M={m}"),
                        &y2,
                        &x,
                        &w2,
                        &s2,
                        &b2,
                    )?;

                    // Multi-projection KQuantPrefillMulti sharing the same workspace.
                    let multi = cuda_kquant_multi_ql(&x, &[&ql1, &ql2])?
                        .expect("tiled Q4K prefill must dispatch to KQuantPrefillMulti");
                    assert_eq!(multi.len(), 2);
                    MxArray::eval_arrays(&[&multi[0], &multi[1]])?;
                    check_nmse(
                        &format!("cycle={cycle} multi0 M={m}"),
                        &multi[0],
                        &x,
                        &w1,
                        &s1,
                        &b1,
                    )?;
                    check_nmse(
                        &format!("cycle={cycle} multi1 M={m}"),
                        &multi[1],
                        &x,
                        &w2,
                        &s2,
                        &b2,
                    )?;
                }
            }

            synchronize();
            clear_cache();
            let active_after = get_active_memory();
            assert_eq!(
                active_after, baseline_active,
                "cycle={cycle}: KQuantPrefillWorkspace must release all active GPU memory on idle (before={baseline_active}, after={active_after})"
            );
            assert_eq!(
                get_cache_memory(),
                0.0,
                "cycle={cycle}: clear_cache() must release recycled KQuant workspace memory"
            );
        }

        Ok(())
    }
}

#[path = "quantized_linear_lane_tier_tests.rs"]
mod lane_tier_tests;

#[path = "quantized_linear_gguf_planes_tests.rs"]
mod gguf_planes_tests;

#[path = "gemma4/recorded_qmv.rs"]
mod recorded_qmv_tests;
