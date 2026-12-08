use mlx_core::array::state_codec::{
    STATE_CODEC_BLOCK, dequantize_f32_block32, quantize_f32_block32, quantize_f32_block32_reference,
};
use mlx_core::array::{DType, MxArray};

/// Verifies Splash StateCodec edge cases (zeros, `-0.0`, subnormals,
/// `[-127..127]`, `+Inf`, `-Inf`, `NaN` via `0x7fc0` quiet NaN BF16 scale),
/// bit-exact parity between Metal and the MLX-op reference, and roundtrip
/// accuracy on the full Flash-Next `[1, 48, 128, 128]` recurrent state shape.
///
/// Mutation: clamping NaN/Inf to finite max instead of emitting `0x7fc0`
/// causes NaN/Inf blocks to restore finite -> red.
#[test]
fn state_codec_metal_matches_reference_and_splash_edge_cases() {
    // 8 blocks of 32 elements testing every Splash edge case:
    // 0: all +0.0 / -0.0
    // 1: tiny subnormals that underflow BF16 scale to 0
    // 2: exact integer multiples spanning [-127..127]
    // 3: contains +Inf -> scale MUST be 0x7fc0, codes 0, restored all NaN
    // 4: contains -Inf -> scale MUST be 0x7fc0, codes 0, restored all NaN
    // 5: contains quiet NaN -> scale MUST be 0x7fc0, codes 0, restored all NaN
    // 6: mixed sign values with large finite peak
    // 7: negative-only values
    let mut edge = vec![0.0f32; 8 * STATE_CODEC_BLOCK];
    // Block 0: +0.0 and -0.0
    for (i, slot) in edge.iter_mut().enumerate().take(STATE_CODEC_BLOCK) {
        *slot = if i % 2 == 0 { 0.0 } else { -0.0 };
    }
    // Block 1: subnormals
    for i in 0..STATE_CODEC_BLOCK {
        edge[STATE_CODEC_BLOCK + i] = if i % 2 == 0 { 1e-42f32 } else { -1e-42f32 };
    }
    // Block 2: exact integer multiples of scale = 1.0 (amax = 127.0)
    for i in 0..STATE_CODEC_BLOCK {
        let v = match i {
            0 => 127.0f32,
            1 => -127.0f32,
            _ => ((i as i32) * 8 - 124) as f32,
        };
        edge[2 * STATE_CODEC_BLOCK + i] = v;
    }
    // Block 3: +Inf mixed with finite values
    for i in 0..STATE_CODEC_BLOCK {
        edge[3 * STATE_CODEC_BLOCK + i] = i as f32;
    }
    edge[3 * STATE_CODEC_BLOCK + 17] = f32::INFINITY;
    // Block 4: -Inf mixed with finite values
    for i in 0..STATE_CODEC_BLOCK {
        edge[4 * STATE_CODEC_BLOCK + i] = -(i as f32);
    }
    edge[4 * STATE_CODEC_BLOCK + 5] = f32::NEG_INFINITY;
    // Block 5: NaN mixed with finite values
    for i in 0..STATE_CODEC_BLOCK {
        edge[5 * STATE_CODEC_BLOCK + i] = (i as f32) * 0.25;
    }
    edge[5 * STATE_CODEC_BLOCK + 31] = f32::NAN;
    // Block 6: large finite dynamic range
    for i in 0..STATE_CODEC_BLOCK {
        edge[6 * STATE_CODEC_BLOCK + i] = ((i as f32) - 15.5) * 1e6;
    }
    // Block 7: negative-only
    for i in 0..STATE_CODEC_BLOCK {
        edge[7 * STATE_CODEC_BLOCK + i] = -((i + 1) as f32) * 0.03125;
    }

    let x = MxArray::from_float32(&edge, &[2, 4 * STATE_CODEC_BLOCK as i64]).unwrap();
    let (codes, scales) = quantize_f32_block32(&x).unwrap();
    let (ref_codes, ref_scales) = quantize_f32_block32_reference(&x).unwrap();

    assert_eq!(codes.dtype().unwrap(), DType::Int8);
    assert_eq!(scales.dtype().unwrap(), DType::BFloat16);
    assert_eq!(codes.shape().unwrap().as_ref(), &[2, 128]);
    assert_eq!(scales.shape().unwrap().as_ref(), &[2, 4]);

    let got_codes = codes.to_int8().unwrap();
    let want_codes = ref_codes.to_int8().unwrap();
    let got_scales = scales.to_uint16_native().unwrap();
    let want_scales = ref_scales.to_uint16_native().unwrap();
    assert_eq!(
        got_codes, want_codes,
        "Metal and reference codes must match bit-for-bit"
    );
    assert_eq!(
        got_scales, want_scales,
        "Metal and reference scales must match bit-for-bit"
    );

    // Block 0 (zeros) and Block 1 (subnormals): scale == 0, codes == 0
    assert_eq!(got_scales[0], 0);
    assert!(got_codes[0..32].iter().all(|&c| c == 0));
    assert_eq!(got_scales[1], 0);
    assert!(got_codes[32..64].iter().all(|&c| c == 0));

    // Block 2: exact scale = 1.0 (0x3f80), codes exact
    assert_eq!(got_scales[2], 0x3f80);
    assert_eq!(got_codes[2 * 32], 127);
    assert_eq!(got_codes[2 * 32 + 1], -127);

    // Blocks 3, 4, 5 (+Inf, -Inf, NaN): scale MUST be 0x7fc0 quiet NaN, codes 0
    for b in [3usize, 4, 5] {
        assert_eq!(
            got_scales[b], 0x7fc0,
            "non-finite block {b} must emit 0x7fc0 quiet NaN BF16 scale"
        );
        assert!(
            got_codes[b * 32..(b + 1) * 32].iter().all(|&c| c == 0),
            "non-finite block {b} must emit zero codes"
        );
    }

    // Dequantize and check NaN preservation + exact block 2 + zeros
    let restored = dequantize_f32_block32(&codes, &scales).unwrap();
    assert_eq!(restored.dtype().unwrap(), DType::Float32);
    assert_eq!(restored.shape().unwrap().as_ref(), &[2, 128]);
    let restored_vec = restored.to_float32_vec().unwrap();
    for b in [0usize, 1] {
        assert!(restored_vec[b * 32..(b + 1) * 32].iter().all(|&v| v == 0.0));
    }
    for i in 0..STATE_CODEC_BLOCK {
        assert_eq!(restored_vec[2 * 32 + i], edge[2 * 32 + i]);
    }
    for b in [3usize, 4, 5] {
        assert!(
            restored_vec[b * 32..(b + 1) * 32]
                .iter()
                .all(|v| v.is_nan()),
            "non-finite block {b} must NEVER restore finite values"
        );
    }

    // Full Flash-Next linear layer recurrent shape: [1, 48, 128, 128]
    let n = 48 * 128 * 128;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let data: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 32) as u32) as f32 / (u32::MAX as f32);
            (u * 2.0 - 1.0) * 3.5
        })
        .collect();
    let big = MxArray::from_float32(&data, &[1, 48, 128, 128]).unwrap();
    let (big_codes, big_scales) = quantize_f32_block32(&big).unwrap();
    let (big_ref_codes, big_ref_scales) = quantize_f32_block32_reference(&big).unwrap();
    assert_eq!(big_codes.nbytes(), 786_432);
    assert_eq!(big_scales.nbytes(), 49_152);
    assert_eq!(
        big_codes.to_int8().unwrap(),
        big_ref_codes.to_int8().unwrap()
    );
    assert_eq!(
        big_scales.to_uint16_native().unwrap(),
        big_ref_scales.to_uint16_native().unwrap()
    );
    let big_out = dequantize_f32_block32(&big_codes, &big_scales)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    let mut max_rel = 0.0f64;
    let mut sum_rel = 0.0f64;
    let mut count = 0usize;
    for (src_blk, dst_blk) in data
        .as_chunks::<STATE_CODEC_BLOCK>()
        .0
        .iter()
        .zip(big_out.as_chunks::<STATE_CODEC_BLOCK>().0.iter())
    {
        let peak = src_blk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs())) as f64;
        if peak == 0.0 {
            continue;
        }
        for (&s, &d) in src_blk.iter().zip(dst_blk) {
            let rel = (f64::from(s) - f64::from(d)).abs() / peak;
            if rel > max_rel {
                max_rel = rel;
            }
            sum_rel += rel;
            count += 1;
        }
    }
    let mean_rel = sum_rel / count as f64;
    assert!(max_rel < 1.5e-2, "max rel err {max_rel} exceeded 1.5e-2");
    assert!(mean_rel < 2e-3, "mean rel err {mean_rel} exceeded 2e-3");
}

#[test]
fn state_codec_rejects_invalid_inputs() {
    let wrong_dtype = MxArray::from_int32(&[0; 32], &[32]).unwrap();
    assert!(quantize_f32_block32(&wrong_dtype).is_err());

    let bad_dim = MxArray::from_float32(&[0.0; 16], &[16]).unwrap();
    assert!(quantize_f32_block32(&bad_dim).is_err());

    let ok_codes = MxArray::from_int8(&[0; 64], &[2, 32]).unwrap();
    let bad_scales = MxArray::from_bfloat16(&[0; 4], &[2, 2]).unwrap();
    assert!(dequantize_f32_block32(&ok_codes, &bad_scales).is_err());
}
