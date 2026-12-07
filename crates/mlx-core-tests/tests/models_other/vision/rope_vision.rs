use mlx_core::array::{DType, MxArray};
use mlx_core::vision::rope_vision::{
    MultimodalRoPE, VisionRotaryEmbedding, apply_interleaved_rotary,
    apply_multimodal_rotary_pos_emb_interleaved, apply_rotary_pos_emb_vision,
    apply_rotary_pos_emb_vision_precomputed, precompute_rotary_cos_sin, rotate_half,
    select_interleaved_cos_sin,
};
use napi::bindgen_prelude::Result;

#[test]
fn test_vision_rope_creation() {
    let rope = VisionRotaryEmbedding::new(32, None);
    assert_eq!(rope.dim(), 32);
    assert_eq!(rope.theta(), 10000.0);
}

#[test]
fn test_vision_rope_forward() {
    let rope = VisionRotaryEmbedding::new(32, None);
    let freqs = rope.forward(16).unwrap();

    let shape: Vec<i64> = freqs.shape().unwrap().as_ref().to_vec();
    // [seq_len=16, dim/2=16]
    assert_eq!(shape, vec![16, 16]);
}

#[test]
fn test_rotate_half() {
    // Create tensor [2, 4] -> split into [2, 2] each
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let x = MxArray::from_float32(&data, &[2, 4]).unwrap();

    let rotated = rotate_half(&x).unwrap();
    let result = rotated.to_float32().unwrap();

    // Expected: [-x2, x1] = [[-3, -4, 1, 2], [-7, -8, 5, 6]]
    assert_eq!(result[0], -3.0);
    assert_eq!(result[1], -4.0);
    assert_eq!(result[2], 1.0);
    assert_eq!(result[3], 2.0);
}

#[test]
fn test_mrope_forward_output_shapes() {
    let mrope = MultimodalRoPE::new(128, 131072, Some(500000.0), vec![16, 24, 24]).unwrap();

    let x = MxArray::zeros(&[1, 4, 128], Some(DType::Float32)).unwrap();
    let position_ids = MxArray::zeros(&[3, 1, 4], Some(DType::Float32)).unwrap();

    let (cos, sin) = mrope.forward(&x, &position_ids).unwrap();

    let cos_shape: Vec<i64> = cos.shape().unwrap().as_ref().to_vec();
    let sin_shape: Vec<i64> = sin.shape().unwrap().as_ref().to_vec();
    assert_eq!(cos_shape, vec![3, 1, 4, 128]);
    assert_eq!(sin_shape, vec![3, 1, 4, 128]);
}

#[test]
fn test_mrope_invalid_section_length() {
    let result = MultimodalRoPE::new(128, 131072, Some(500000.0), vec![16, 24]);
    assert!(result.is_err());
}

#[test]
fn test_mrope_getter() {
    let mrope = MultimodalRoPE::new(128, 131072, Some(500000.0), vec![16, 24, 24]).unwrap();
    assert_eq!(mrope.mrope_section_arr(), &[16, 24, 24]);
}

#[test]
fn test_interleaved_selection_axis_assignment() {
    let head_dim = 12i64;
    let mut cos_data = Vec::with_capacity(3 * head_dim as usize);
    for axis in 0..3 {
        for _ in 0..head_dim {
            cos_data.push(axis as f32);
        }
    }
    let cos = MxArray::from_float32(&cos_data, &[3, 1, 1, head_dim]).unwrap();
    let sin = MxArray::zeros(&[3, 1, 1, head_dim], Some(DType::Float32)).unwrap();
    let q = MxArray::ones(&[1, 1, 1, head_dim], Some(DType::Float32)).unwrap();
    let k = MxArray::ones(&[1, 1, 1, head_dim], Some(DType::Float32)).unwrap();

    let (q_out, _k_out) =
        apply_multimodal_rotary_pos_emb_interleaved(&q, &k, &cos, &sin, vec![3, 2, 1]).unwrap();

    let expected: [f32; 12] = [
        0.0, 1.0, 2.0, 0.0, 1.0, 0.0, // sel_half
        0.0, 1.0, 2.0, 0.0, 1.0, 0.0, // mirrored
    ];
    let got = q_out.to_float32().unwrap();
    assert_eq!(got.as_ref(), &expected[..]);
}

#[test]
fn test_interleaved_text_invariance() {
    let rope_dims = 64i32;
    let mrope = MultimodalRoPE::new(rope_dims, 4096, Some(100_000.0), vec![11, 11, 10]).unwrap();

    let seq_len = 5i64;
    let mut pos_data = Vec::with_capacity(3 * seq_len as usize);
    for _ in 0..3 {
        for p in 0..seq_len {
            pos_data.push(p as f32);
        }
    }
    let pos = MxArray::from_float32(&pos_data, &[3, 1, seq_len]).unwrap();

    let x = MxArray::zeros(&[1, seq_len, rope_dims as i64], Some(DType::Float32)).unwrap();
    let (cos, sin) = mrope.forward(&x, &pos).unwrap();

    let head_dim = 96i64;
    let heads = 2i64;
    let q = MxArray::random_uniform(
        &[1, heads, seq_len, head_dim],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();
    let k = MxArray::random_uniform(
        &[1, heads, seq_len, head_dim],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();

    let cos_t = cos
        .slice_axis(0, 0, 1)
        .unwrap()
        .reshape(&[1, 1, seq_len, rope_dims as i64])
        .unwrap();
    let sin_t = sin
        .slice_axis(0, 0, 1)
        .unwrap()
        .reshape(&[1, 1, seq_len, rope_dims as i64])
        .unwrap();
    let (q_ref, k_ref) = apply_interleaved_rotary(&q, &k, &cos_t, &sin_t).unwrap();
    let (q_int, k_int) =
        apply_multimodal_rotary_pos_emb_interleaved(&q, &k, &cos, &sin, vec![11, 11, 10]).unwrap();

    assert_eq!(
        q_ref.to_float32().unwrap().as_ref(),
        q_int.to_float32().unwrap().as_ref(),
        "interleaved Q must equal single-axis RoPE Q for text tokens (t==h==w)"
    );
    assert_eq!(
        k_ref.to_float32().unwrap().as_ref(),
        k_int.to_float32().unwrap().as_ref(),
        "interleaved K must equal single-axis RoPE K for text tokens (t==h==w)"
    );
}

#[test]
fn test_precomputed_cos_sin_reused_across_layers_matches_per_layer_recompute() {
    let rope_dims = 64i32;
    let mrope_section = vec![11i32, 11, 10];
    let mrope =
        MultimodalRoPE::new(rope_dims, 4096, Some(100_000.0), mrope_section.clone()).unwrap();

    let seq_len = 5i64;
    let mut pos_data = Vec::with_capacity(3 * seq_len as usize);
    for axis in 0..3i64 {
        for p in 0..seq_len {
            pos_data.push((p + axis * 100) as f32);
        }
    }
    let pos = MxArray::from_float32(&pos_data, &[3, 1, seq_len]).unwrap();
    let x = MxArray::zeros(&[1, seq_len, rope_dims as i64], Some(DType::Float32)).unwrap();
    let (cos, sin) = mrope.forward(&x, &pos).unwrap();

    let head_dim = 96i64;
    let heads = 2i64;
    let q_layer1 = MxArray::random_uniform(
        &[1, heads, seq_len, head_dim],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();
    let k_layer1 = MxArray::random_uniform(
        &[1, heads, seq_len, head_dim],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();
    let q_layer2 = MxArray::random_uniform(
        &[1, heads, seq_len, head_dim],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();
    let k_layer2 = MxArray::random_uniform(
        &[1, heads, seq_len, head_dim],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();

    let (q1_ref, k1_ref) = apply_multimodal_rotary_pos_emb_interleaved(
        &q_layer1,
        &k_layer1,
        &cos,
        &sin,
        mrope_section.clone(),
    )
    .unwrap();
    let (q2_ref, k2_ref) = apply_multimodal_rotary_pos_emb_interleaved(
        &q_layer2,
        &k_layer2,
        &cos,
        &sin,
        mrope_section.clone(),
    )
    .unwrap();

    let (cos_final, sin_final) = select_interleaved_cos_sin(&cos, &sin, &mrope_section).unwrap();
    let (q1_opt, k1_opt) =
        apply_interleaved_rotary(&q_layer1, &k_layer1, &cos_final, &sin_final).unwrap();
    let (q2_opt, k2_opt) =
        apply_interleaved_rotary(&q_layer2, &k_layer2, &cos_final, &sin_final).unwrap();

    assert_eq!(
        q1_ref.to_float32().unwrap().as_ref(),
        q1_opt.to_float32().unwrap().as_ref(),
        "layer 1 Q must match the pre-fix per-layer recompute"
    );
    assert_eq!(
        k1_ref.to_float32().unwrap().as_ref(),
        k1_opt.to_float32().unwrap().as_ref(),
        "layer 1 K must match the pre-fix per-layer recompute"
    );
    assert_eq!(
        q2_ref.to_float32().unwrap().as_ref(),
        q2_opt.to_float32().unwrap().as_ref(),
        "layer 2 Q (reused cos/sin) must match the pre-fix per-layer recompute"
    );
    assert_eq!(
        k2_ref.to_float32().unwrap().as_ref(),
        k2_opt.to_float32().unwrap().as_ref(),
        "layer 2 K (reused cos/sin) must match the pre-fix per-layer recompute"
    );
}

#[test]
fn test_precomputed_rotary_matches_direct_for_fp32_and_bf16() -> Result<()> {
    let seq_len = 6i64;
    let num_heads = 2i64;
    let head_dim = 8i64;
    let freq_dim = head_dim / 2;

    let freq_data: Vec<f32> = (0..(seq_len * freq_dim) as usize)
        .map(|i| (i as f32) * 0.13)
        .collect();
    let freqs = MxArray::from_float32(&freq_data, &[seq_len, freq_dim])?;

    let (cos, sin) = precompute_rotary_cos_sin(&freqs)?;
    assert_eq!(cos.dtype()?, DType::Float32);
    assert_eq!(sin.dtype()?, DType::Float32);
    assert_eq!(cos.shape()?.as_ref(), &[seq_len, 1, head_dim]);
    assert_eq!(sin.shape()?.as_ref(), &[seq_len, 1, head_dim]);

    let tensor_data: Vec<f32> = (0..(seq_len * num_heads * head_dim) as usize)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
        .collect();
    let tensor_4d_f32 = MxArray::from_float32(&tensor_data, &[1, seq_len, num_heads, head_dim])?;
    let tensor_3d_f32 = MxArray::from_float32(&tensor_data, &[seq_len, num_heads, head_dim])?;

    let direct_f32 = apply_rotary_pos_emb_vision(&tensor_4d_f32, &freqs)?.squeeze(Some(&[0]))?;
    let precomp_f32 = apply_rotary_pos_emb_vision_precomputed(&tensor_3d_f32, &cos, &sin)?;
    assert_eq!(precomp_f32.dtype()?, DType::Float32);
    assert_eq!(
        direct_f32.to_float32()?.as_ref(),
        precomp_f32.to_float32()?.as_ref()
    );

    let tensor_4d_bf16 = tensor_4d_f32.astype(DType::BFloat16)?;
    let tensor_3d_bf16 = tensor_3d_f32.astype(DType::BFloat16)?;
    let direct_bf16 = apply_rotary_pos_emb_vision(&tensor_4d_bf16, &freqs)?.squeeze(Some(&[0]))?;
    let precomp_bf16 = apply_rotary_pos_emb_vision_precomputed(&tensor_3d_bf16, &cos, &sin)?;
    assert_eq!(precomp_bf16.dtype()?, DType::BFloat16);
    assert_eq!(
        direct_bf16.to_float32()?.as_ref(),
        precomp_bf16.to_float32()?.as_ref()
    );

    Ok(())
}
