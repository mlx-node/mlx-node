use mlx_core::array::{DType, MxArray};
use mlx_core::nn::RoPE;
use mlx_core::nn::rope_scaling::{RopeScaling, rotary_inverse_frequencies};
use mlx_sys as sys;

#[test]
fn test_rope_creation() {
    let rope = RoPE::new(64, None, None, None);
    assert_eq!(rope.dims(), 64);
    assert!(!rope.traditional());
    assert_eq!(rope.base(), 10000.0);
    assert_eq!(rope.scale(), 1.0);
}

#[test]
fn test_rope_creation_with_options() {
    let rope = RoPE::new(128, Some(true), Some(500000.0), Some(2.0));
    assert_eq!(rope.dims(), 128);
    assert!(rope.traditional());
    assert_eq!(rope.base(), 500000.0);
    assert_eq!(rope.scale(), 2.0);
}

#[test]
fn test_rope_clone() {
    let rope = RoPE::new(64, Some(true), Some(10000.0), Some(1.5));
    let cloned = rope.clone();
    assert_eq!(rope.dims(), cloned.dims());
    assert_eq!(rope.traditional(), cloned.traditional());
    assert_eq!(rope.base(), cloned.base());
    assert_eq!(rope.scale(), cloned.scale());
}

#[test]
fn test_rope_forward() {
    let rope = RoPE::new(8, None, None, None);
    // Create input tensor [batch=1, seq=4, dims=8]
    let x = MxArray::zeros(&[1, 4, 8], None).unwrap();
    let result = rope.forward(&x, None).unwrap();
    let shape = result.shape().unwrap();
    assert_eq!(shape[0], 1);
    assert_eq!(shape[1], 4);
    assert_eq!(shape[2], 8);
}

#[test]
fn test_rope_forward_with_offset() {
    let rope = RoPE::new(8, None, None, None);
    let x = MxArray::zeros(&[1, 4, 8], None).unwrap();
    let result = rope.forward(&x, Some(10)).unwrap();
    let shape = result.shape().unwrap();
    assert_eq!(shape[0], 1);
    assert_eq!(shape[1], 4);
    assert_eq!(shape[2], 8);
}

#[test]
fn test_rope_forward_with_offsets_validates_batch_shape() {
    let rope = RoPE::new(8, None, None, None);
    let x = MxArray::zeros(&[2, 1, 1, 8], None).unwrap();
    let offsets = MxArray::from_int32(&[3], &[1]).unwrap();
    let error = match rope.forward_with_offsets(&x, &offsets) {
        Ok(_) => panic!("mismatched batch offsets must fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("offsets shape [2]"));
}

#[test]
fn test_rope_forward_with_offsets_matches_scalar_rows() {
    let rope = RoPE::new(4, None, Some(10_000.0), None);
    let x = MxArray::from_float32(
        &[
            0.25, -0.5, 0.75, 1.0, -1.25, 1.5, -1.75, 2.0, 0.125, 0.375, -0.625, 0.875,
        ],
        &[3, 1, 1, 4],
    )
    .unwrap();
    let offsets = MxArray::from_int32(&[0, 7, 31], &[3]).unwrap();
    let batched = rope.forward_with_offsets(&x, &offsets).unwrap();
    let mut scalar = Vec::new();
    for (row, offset) in [0, 7, 31].into_iter().enumerate() {
        let row = x
            .slice(&[row as i64, 0, 0, 0], &[row as i64 + 1, 1, 1, 4])
            .unwrap();
        scalar.push(rope.forward(&row, Some(offset)).unwrap());
    }
    let scalar = MxArray::concatenate_many(scalar.iter().collect(), Some(0)).unwrap();
    let batched = batched.to_float32().unwrap();
    let scalar = scalar.to_float32().unwrap();
    assert_eq!(batched.as_ref(), scalar.as_ref());
}

fn sample(len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index * 37 % 101) as f32 / 50.0) - 1.0)
        .collect()
}

fn yarn_rope() -> (RoPE, Vec<f32>, f32) {
    let scaling = RopeScaling {
        factor: 1.5625,
        original_context_tokens: 262_144,
    };
    let rope = RoPE::yarn(64, 256, 1e7, &scaling).unwrap();
    let inverse = rotary_inverse_frequencies(1e7, 32, &scaling).unwrap();
    (rope, inverse, scaling.attention_factor())
}

/// Rotated dims of `[1, heads, seq, 256]` against the kernel's own f32
/// angle `f32(position) * (1 / period)` with cos/sin in f64.
fn assert_yarn_rotation(input: &[f32], output: &[f32], offset: i32, tolerance: f64) {
    let (_, inverse, factor) = yarn_rope();
    let (heads, seq) = (2usize, 5usize);
    for head in 0..heads {
        for t in 0..seq {
            let row = (head * seq + t) * 256;
            let position = (offset + t as i32) as f32;
            for pair in 0..32 {
                let period = 1.0f32 / inverse[pair];
                let angle = f64::from(position * (1.0f32 / period));
                let (x1, x2) = (
                    f64::from(input[row + pair]),
                    f64::from(input[row + pair + 32]),
                );
                let af = f64::from(factor);
                let first = (x1 * angle.cos() - x2 * angle.sin()) * af;
                let second = (x1 * angle.sin() + x2 * angle.cos()) * af;
                for (got, want) in [
                    (output[row + pair], first),
                    (output[row + pair + 32], second),
                ] {
                    assert!(
                        (f64::from(got) - want).abs() <= tolerance,
                        "offset {offset} head {head} t {t} pair {pair}: {got} vs {want}"
                    );
                }
            }
            for dim in 64..256 {
                assert_eq!(output[row + dim].to_bits(), input[row + dim].to_bits());
            }
        }
    }
}

/// The rotated dims of a YaRN RoPE take Splash's table and attention
/// factor, the tail dims pass through. Mutations: skip the
/// `rotated_scale` multiply → red; null periods in the scaled
/// `forward_with_offsets` → red.
#[test]
fn yarn_rope_scales_the_rotated_dims() {
    let (rope, _, _) = yarn_rope();
    assert!(rope.is_scaled());
    let input = sample(2 * 5 * 256);
    let x = MxArray::from_float32(&input, &[1, 2, 5, 256]).unwrap();
    for (offset, tolerance) in [(0, 1e-5), (7, 1e-5), (4093, 1e-3)] {
        let scalar = rope.forward(&x, Some(offset)).unwrap();
        let offsets = MxArray::from_int32(&[offset], &[1]).unwrap();
        let batched = rope.forward_with_offsets(&x, &offsets).unwrap();
        assert_eq!(scalar.dtype().unwrap(), DType::Float32);
        let scalar = scalar.to_float32().unwrap();
        let batched = batched.to_float32().unwrap();
        assert_eq!(scalar.as_ref(), batched.as_ref());
        assert_yarn_rotation(&input, scalar.as_ref(), offset, tolerance);
    }
    let bf16 = x.astype(DType::BFloat16).unwrap();
    let rounded = bf16.astype(DType::Float32).unwrap().to_float32().unwrap();
    let out = rope.forward(&bf16, Some(7)).unwrap();
    assert_eq!(out.dtype().unwrap(), DType::BFloat16);
    let out = out.astype(DType::Float32).unwrap().to_float32().unwrap();
    let f32_out = rope
        .forward(
            &MxArray::from_float32(rounded.as_ref(), &[1, 2, 5, 256]).unwrap(),
            Some(7),
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(out.as_ref(), f32_out.as_ref());
    for row in 0..10 {
        for dim in 64..256 {
            assert_eq!(
                out[row * 256 + dim].to_bits(),
                rounded[row * 256 + dim].to_bits()
            );
        }
    }
}

/// Without YaRN `RoPE::yarn` is the plain kernel bit for bit. Mutation:
/// the unscaled `forward` through a periods table → red.
#[test]
fn unscaled_rope_is_the_plain_kernel() {
    let rope = RoPE::yarn(64, 256, 1e7, &RopeScaling::default()).unwrap();
    assert!(!rope.is_scaled());
    let input = sample(2 * 5 * 256);
    for dtype in [DType::Float32, DType::BFloat16] {
        let x = MxArray::from_float32(&input, &[1, 2, 5, 256])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let direct = MxArray::from_handle(
            unsafe { sys::mlx_fast_rope(x.as_raw_ptr(), 64, false, 1e7, 1.0, 4093) },
            "rope",
        )
        .unwrap();
        let offsets = MxArray::from_int32(&[4093], &[1]).unwrap();
        let direct_offsets = MxArray::from_handle(
            unsafe {
                sys::mlx_fast_rope_with_freqs(
                    x.as_raw_ptr(),
                    64,
                    false,
                    1e7,
                    1.0,
                    offsets.as_raw_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "rope",
        )
        .unwrap();
        let read = |array: MxArray| {
            array
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(read(rope.forward(&x, Some(4093)).unwrap()), read(direct));
        assert_eq!(
            read(rope.forward_with_offsets(&x, &offsets).unwrap()),
            read(direct_offsets)
        );
    }
}

#[test]
fn with_freqs_inf_padded_preserves_bf16_and_matches_batched_offsets() {
    // Proportional RoPE pattern: first half_rotated dims use base^(2i/dims),
    // remaining dims are inf-padded (identity rotation).
    let dims = 16i32;
    let half_dims = (dims / 2) as usize;
    let half_rotated = 2usize;
    let base = 1_000_000.0f64;
    let mut freqs_data = Vec::with_capacity(half_dims);
    for i in 0..half_rotated {
        freqs_data.push(base.powf((2 * i) as f64 / dims as f64) as f32);
    }
    freqs_data.extend(std::iter::repeat_n(f32::INFINITY, half_dims - half_rotated));
    let freqs = MxArray::from_float32(&freqs_data, &[half_dims as i64]).unwrap();

    let rope = RoPE::with_freqs(dims, false, freqs, None);
    assert!(rope.is_scaled());

    let input = sample(2 * dims as usize);
    let x_bf16 = MxArray::from_float32(&input, &[2, 1, 1, dims as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let offsets = MxArray::from_int32(&[3, 19], &[2]).unwrap();
    let batched = rope.forward_with_offsets(&x_bf16, &offsets).unwrap();
    assert_eq!(batched.dtype().unwrap(), DType::BFloat16);

    let row0 = rope
        .forward(&x_bf16.slice_axis(0, 0, 1).unwrap(), Some(3))
        .unwrap();
    let row1 = rope
        .forward(&x_bf16.slice_axis(0, 1, 2).unwrap(), Some(19))
        .unwrap();
    let expected = MxArray::concatenate(&row0, &row1, 0).unwrap();
    assert_eq!(
        batched
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        expected
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref()
    );
}

#[test]
fn with_freqs_scalar_prescale_preserves_bf16_and_matches_direct_ffi() {
    let dims = 8i32;
    let factor = 1.35f64;
    let freqs = MxArray::from_float32(&[1.0, 10.0, 100.0, 1000.0], &[4]).unwrap();
    let rope = RoPE::with_freqs(dims, true, freqs.clone(), Some(factor));

    let input = sample(2 * 3 * dims as usize);
    let x_bf16 = MxArray::from_float32(&input, &[1, 2, 3, dims as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let got = rope.forward(&x_bf16, Some(0)).unwrap();
    assert_eq!(got.dtype().unwrap(), DType::BFloat16);

    let pre_scaled = x_bf16.mul_scalar(factor).unwrap();
    let offset = MxArray::from_int32(&[0], &[1]).unwrap();
    let want = MxArray::from_handle(
        unsafe {
            sys::mlx_fast_rope_with_freqs(
                pre_scaled.as_raw_ptr(),
                dims,
                true,
                0.0,
                1.0,
                offset.as_raw_ptr(),
                freqs.as_raw_ptr(),
            )
        },
        "direct_rope_with_freqs",
    )
    .unwrap();
    assert_eq!(
        got.astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        want.astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref()
    );
}
