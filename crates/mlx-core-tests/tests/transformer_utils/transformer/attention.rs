use std::ptr;

use mlx_core::array::MxArray;
use mlx_core::transformer::attention::Attention;
use mlx_sys as sys;

fn assert_bit_equal(label: &str, actual: &MxArray, expected: &MxArray) {
    assert_eq!(
        actual.shape().expect("actual shape").as_ref(),
        expected.shape().expect("expected shape").as_ref(),
        "{label} shape"
    );
    let actual = actual.to_float32().expect("actual values");
    let expected = expected.to_float32().expect("expected values");
    assert_eq!(actual.as_ref(), expected.as_ref(), "{label} values");
}

fn assert_close(label: &str, actual: &MxArray, expected: &MxArray, tolerance: f32) {
    assert_eq!(
        actual.shape().expect("actual shape").as_ref(),
        expected.shape().expect("expected shape").as_ref(),
        "{label} shape"
    );
    let actual = actual.to_float32().expect("actual values");
    let expected = expected.to_float32().expect("expected values");
    let max_abs = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs <= tolerance,
        "{label} max abs diff {max_abs} exceeds {tolerance}"
    );
}

#[test]
fn array_offset_rope_is_bit_equal_to_scalar_rows() {
    let x = MxArray::from_float32(
        &[
            0.25, -0.5, 0.75, 1.0, -1.25, 1.5, -1.75, 2.0, 0.125, 0.375, -0.625, 0.875, 1.125,
            -1.375, 1.625, -1.875, -0.2, 0.4, -0.6, 0.8, -1.0, 1.2, -1.4, 1.6,
        ],
        &[3, 2, 1, 4],
    )
    .expect("input");
    let offsets = MxArray::from_int32(&[0, 7, 31], &[3]).expect("offsets");
    let batched_handle = unsafe {
        sys::mlx_fast_rope_with_freqs(
            x.as_raw_ptr(),
            4,
            false,
            10_000.0,
            1.0,
            offsets.as_raw_ptr(),
            ptr::null_mut(),
        )
    };
    let batched = MxArray::from_handle(batched_handle, "batched rope").expect("batched rope");
    let mut serial = Vec::new();
    for (row, offset) in [0, 7, 31].into_iter().enumerate() {
        let row = x
            .slice(&[row as i64, 0, 0, 0], &[row as i64 + 1, 2, 1, 4])
            .expect("row slice");
        let handle =
            unsafe { sys::mlx_fast_rope(row.as_raw_ptr(), 4, false, 10_000.0, 1.0, offset) };
        serial.push(MxArray::from_handle(handle, "scalar rope").expect("scalar rope"));
    }
    let expected =
        MxArray::concatenate_many(serial.iter().collect(), Some(0)).expect("concat scalar rope");
    assert_bit_equal("rope", &batched, &expected);
}

#[test]
fn array_offset_qkv_matches_scalar_rows_within_batched_gemm_tolerance() {
    let mut attention =
        Attention::new(8, 2, 1, Some(4), Some(10_000.0), Some(true), None).expect("attention");
    let weights = |len: usize| {
        (0..len)
            .map(|i| ((i as i32 % 17) - 8) as f32 * 0.03125)
            .collect::<Vec<_>>()
    };
    attention
        .q_proj_mut()
        .set_weight(&MxArray::from_float32(&weights(64), &[8, 8]).expect("q weight"))
        .expect("set q weight");
    attention
        .k_proj_mut()
        .set_weight(&MxArray::from_float32(&weights(32), &[4, 8]).expect("k weight"))
        .expect("set k weight");
    attention
        .v_proj_mut()
        .set_weight(&MxArray::from_float32(&weights(32), &[4, 8]).expect("v weight"))
        .expect("set v weight");
    let x = MxArray::from_float32(
        &[
            0.25, -0.5, 0.75, 1.0, -1.25, 1.5, -1.75, 2.0, 0.125, 0.375, -0.625, 0.875, 1.125,
            -1.375, 1.625, -1.875, -0.2, 0.4, -0.6, 0.8, -1.0, 1.2, -1.4, 1.6,
        ],
        &[3, 1, 8],
    )
    .expect("input");
    let offsets = MxArray::from_int32(&[0, 7, 31], &[3]).expect("offsets");

    let batched = attention
        .compute_qkv_with_offsets(&x, &offsets)
        .expect("batched qkv");
    let mut serial = Vec::new();
    for (row, offset) in [0, 7, 31].into_iter().enumerate() {
        let row = x
            .slice(&[row as i64, 0, 0], &[row as i64 + 1, 1, 8])
            .expect("row slice");
        serial.push(attention.compute_qkv(&row, offset).expect("scalar qkv"));
    }
    let expected_q =
        MxArray::concatenate_many(serial.iter().map(|qkv| &qkv.queries).collect(), Some(0))
            .expect("concat q");
    let expected_k =
        MxArray::concatenate_many(serial.iter().map(|qkv| &qkv.keys).collect(), Some(0))
            .expect("concat k");
    let expected_v =
        MxArray::concatenate_many(serial.iter().map(|qkv| &qkv.values).collect(), Some(0))
            .expect("concat v");

    // MLX chooses a different GEMM reduction for M=N than for N separate
    // M=1 projections. RoPE itself is bit-exact (the test above); this
    // bound isolates the expected projection-order difference without
    // permitting a row/offset mix-up.
    assert_close("queries", &batched.queries, &expected_q, 1e-3);
    assert_close("keys", &batched.keys, &expected_k, 1e-3);
    assert_close("values", &batched.values, &expected_v, 1e-3);
}

#[test]
fn array_offset_qkv_rejects_non_decode_shapes_and_offsets() {
    let attention = Attention::new(8, 2, 1, Some(4), None, None, None).expect("attention");
    let prefill = MxArray::zeros(&[2, 3, 8], None).expect("prefill");
    let offsets = MxArray::from_int32(&[0, 1], &[2]).expect("offsets");
    let err = attention
        .compute_qkv_with_offsets(&prefill, &offsets)
        .err()
        .expect("multi-token rows must be rejected");
    assert!(err.to_string().contains("[N, 1, hidden]"));

    let decode = MxArray::zeros(&[2, 1, 8], None).expect("decode");
    let wrong_len = MxArray::from_int32(&[0], &[1]).expect("wrong offsets");
    let err = attention
        .compute_qkv_with_offsets(&decode, &wrong_len)
        .err()
        .expect("offset row mismatch must be rejected");
    assert!(err.to_string().contains("shape [2]"));

    let wrong_dtype = MxArray::from_float32(&[0.0, 1.0], &[2]).expect("float offsets");
    let err = attention
        .compute_qkv_with_offsets(&decode, &wrong_dtype)
        .err()
        .expect("float offsets must be rejected");
    assert!(err.to_string().contains("int32 rope_offsets"));
}
