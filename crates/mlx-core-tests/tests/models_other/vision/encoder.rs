use mlx_core::array::{DType, MxArray};
use mlx_core::vision::encoder::{VisionAttention, VisionMLP};

fn random_array(shape: &[i64]) -> MxArray {
    let size: usize = shape.iter().map(|&s| s as usize).product();
    let data: Vec<f32> = (0..size)
        .map(|i| ((i % 100) as f32 - 50.0) / 100.0)
        .collect();
    MxArray::from_float32(&data, shape).unwrap()
}

#[test]
fn test_vision_mlp() {
    let dim = 32i64;
    let intermediate = 64i64;

    let fc1_weight = random_array(&[intermediate, dim]);
    let fc2_weight = random_array(&[dim, intermediate]);

    let mlp = VisionMLP::new(&fc1_weight, None, &fc2_weight, None).unwrap();

    let input = random_array(&[16, dim]);
    let output = mlp.forward(&input).unwrap();

    let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
    assert_eq!(shape, vec![16, dim]);
}

#[test]
fn test_vision_attention() {
    let dim = 32u32;
    let num_heads = 4u32;
    let seq_len = 16i64;

    let qkv_weight = random_array(&[(dim * 3) as i64, dim as i64]);
    let qkv_bias_data = vec![0.0f32; (dim * 3) as usize];
    let qkv_bias = MxArray::from_float32(&qkv_bias_data, &[(dim * 3) as i64]).unwrap();
    let out_weight = random_array(&[dim as i64, dim as i64]);

    let attn = VisionAttention::new(
        dim,
        num_heads,
        &qkv_weight,
        Some(&qkv_bias),
        &out_weight,
        None,
    )
    .unwrap();

    let input = random_array(&[seq_len, dim as i64]);
    let cu_seqlens_data = vec![0i32, seq_len as i32];
    let cu_seqlens = MxArray::from_int32(&cu_seqlens_data, &[2]).unwrap();

    let output = attn.forward(&input, &cu_seqlens, None).unwrap();

    let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
    assert_eq!(shape, vec![seq_len, dim as i64]);
}

#[test]
fn segmented_attention_matches_block_diagonal_mask() {
    let dim = 16u32;
    let num_heads = 4u32;
    let seq_len = 6i64;
    let boundaries = [0i64, 4, 6];

    let qkv_weight = random_array(&[(dim * 3) as i64, dim as i64]);
    let out_weight = random_array(&[dim as i64, dim as i64]);
    let attn = VisionAttention::new(dim, num_heads, &qkv_weight, None, &out_weight, None).unwrap();
    let input = random_array(&[seq_len, dim as i64]);

    let cu_seqlens = MxArray::from_int32(&[0, 4, 6], &[3]).unwrap();
    let mask = VisionAttention::build_attention_mask(&cu_seqlens, seq_len, DType::Float32).unwrap();
    let masked = attn.forward_with_mask(&input, Some(&mask), None).unwrap();
    let segmented = attn.forward_segmented(&input, &boundaries, None).unwrap();
    MxArray::eval_arrays_with_context(
        &[&masked, &segmented],
        "vision_segmented_attention_equivalence",
    )
    .unwrap();

    let masked = masked.to_float32().unwrap();
    let segmented = segmented.to_float32().unwrap();
    assert_eq!(masked.len(), segmented.len());
    for (index, (expected, actual)) in masked.iter().zip(segmented.iter()).enumerate() {
        let error = (expected - actual).abs();
        assert!(
            error <= 1e-4,
            "segmented attention differs from block-mask attention at {index}: \
             expected {expected}, got {actual}, error {error}"
        );
    }
}

/// Throwaway microbenchmark (not part of the fix) isolating the exact
/// cost this task removes: rebuilding `build_attention_mask` once per
/// transformer layer (27x, old behavior) vs building it once and reusing
/// the handle (1x, new behavior), at realistic Qwen3.5-VL document-OCR
/// patch counts. Run manually:
/// `cargo test -p mlx-core-tests --test models_other vision::encoder::bench_build_attention_mask_27x_vs_1x -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_build_attention_mask_27x_vs_1x() {
    use std::time::Instant;

    const NUM_LAYERS: usize = 27;
    const WARMUP: usize = 3;
    const ITERS: usize = 20;

    for &seq_len in &[2048i64, 4096i64] {
        // Single-image cu_seqlens: one segment spanning the whole image.
        let cu_seqlens = MxArray::from_int32(&[0, seq_len as i32], &[2]).unwrap();

        // Warmup both variants.
        for _ in 0..WARMUP {
            for _ in 0..NUM_LAYERS {
                let m =
                    VisionAttention::build_attention_mask(&cu_seqlens, seq_len, DType::BFloat16)
                        .unwrap();
                m.eval();
            }
            let m = VisionAttention::build_attention_mask(&cu_seqlens, seq_len, DType::BFloat16)
                .unwrap();
            m.eval();
        }

        // Old-shape cost: rebuild the mask once per layer (27x).
        let start = Instant::now();
        for _ in 0..ITERS {
            for _ in 0..NUM_LAYERS {
                let m =
                    VisionAttention::build_attention_mask(&cu_seqlens, seq_len, DType::BFloat16)
                        .unwrap();
                m.eval();
            }
        }
        let old_elapsed = start.elapsed();

        // New-shape cost: build once, reuse the handle 27x (the mask
        // itself isn't rebuilt; this measures only the one build call).
        let start = Instant::now();
        for _ in 0..ITERS {
            let m = VisionAttention::build_attention_mask(&cu_seqlens, seq_len, DType::BFloat16)
                .unwrap();
            m.eval();
        }
        let new_elapsed = start.elapsed();

        let old_avg_us = old_elapsed.as_micros() as f64 / ITERS as f64;
        let new_avg_us = new_elapsed.as_micros() as f64 / ITERS as f64;
        println!(
            "seq_len={seq_len}: old(27x)={old_avg_us:.1}us/iter new(1x)={new_avg_us:.1}us/iter ratio={:.2}x",
            old_avg_us / new_avg_us
        );
    }
}
