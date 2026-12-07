use mlx_core::array::{DType, MxArray};
use mlx_core::vision::interpolate::bilinear_interpolate;
use napi::bindgen_prelude::Result;

/// CPU-based bilinear interpolation (kept for reference/testing)
///
/// This is the original implementation that does GPU->CPU->GPU roundtrip.
/// Kept for testing and comparison purposes.
fn bilinear_interpolate_cpu(image: &MxArray, new_height: i64, new_width: i64) -> Result<MxArray> {
    let shape = image.shape()?;
    let h_in = shape[0];
    let w_in = shape[1];

    // Compute sampling positions
    let row_positions: Vec<f32> = if new_height == 1 {
        vec![0.0f32]
    } else {
        // align_corners=false style: (i + 0.5) * h_in / new_height - 0.5
        (0..new_height)
            .map(|i| (i as f32 + 0.5) * h_in as f32 / new_height as f32 - 0.5)
            .collect()
    };

    let col_positions: Vec<f32> = if new_width == 1 {
        vec![0.0f32]
    } else {
        (0..new_width)
            .map(|i| (i as f32 + 0.5) * w_in as f32 / new_width as f32 - 0.5)
            .collect()
    };

    // Compute floor and ceil indices
    let row_floor: Vec<i32> = row_positions.iter().map(|&r| r.floor() as i32).collect();
    let col_floor: Vec<i32> = col_positions.iter().map(|&c| c.floor() as i32).collect();

    // Clamp indices to valid range
    let row_floor: Vec<i32> = row_floor
        .iter()
        .map(|&r| r.clamp(0, h_in as i32 - 1))
        .collect();
    let row_ceil: Vec<i32> = row_floor
        .iter()
        .map(|&r| (r + 1).clamp(0, h_in as i32 - 1))
        .collect();
    let col_floor: Vec<i32> = col_floor
        .iter()
        .map(|&c| c.clamp(0, w_in as i32 - 1))
        .collect();
    let col_ceil: Vec<i32> = col_floor
        .iter()
        .map(|&c| (c + 1).clamp(0, w_in as i32 - 1))
        .collect();

    // Compute interpolation weights
    let row_weight: Vec<f32> = row_positions
        .iter()
        .zip(row_floor.iter())
        .map(|(&r, &rf)| (r - rf as f32).clamp(0.0, 1.0))
        .collect();
    let col_weight: Vec<f32> = col_positions
        .iter()
        .zip(col_floor.iter())
        .map(|(&c, &cf)| (c - cf as f32).clamp(0.0, 1.0))
        .collect();

    // Flatten image for easier indexing: [h*w, ...]
    let extra_dims: Vec<i64> = shape[2..].to_vec();
    let flat_spatial = h_in * w_in;
    let mut flat_shape = vec![flat_spatial];
    flat_shape.extend(&extra_dims);
    let image_flat = image.reshape(&flat_shape)?;

    // Build result by iterating over output positions
    let mut result_data: Vec<f32> = Vec::new();

    // Get flat image data (GPU -> CPU transfer)
    let image_data = image_flat.to_float32()?;

    // Calculate extra dimension size
    let extra_size: i64 = extra_dims.iter().product::<i64>().max(1);

    for i in 0..new_height as usize {
        for j in 0..new_width as usize {
            let r0 = row_floor[i] as i64;
            let r1 = row_ceil[i] as i64;
            let c0 = col_floor[j] as i64;
            let c1 = col_ceil[j] as i64;

            let rw = row_weight[i];
            let cw = col_weight[j];

            // Indices into flat image
            let idx_00 = (r0 * w_in + c0) * extra_size;
            let idx_01 = (r0 * w_in + c1) * extra_size;
            let idx_10 = (r1 * w_in + c0) * extra_size;
            let idx_11 = (r1 * w_in + c1) * extra_size;

            // Bilinear blend for each extra dimension element
            for k in 0..extra_size as usize {
                let v00 = image_data[(idx_00 as usize) + k];
                let v01 = image_data[(idx_01 as usize) + k];
                let v10 = image_data[(idx_10 as usize) + k];
                let v11 = image_data[(idx_11 as usize) + k];

                let value = (1.0 - rw) * (1.0 - cw) * v00
                    + (1.0 - rw) * cw * v01
                    + rw * (1.0 - cw) * v10
                    + rw * cw * v11;
                result_data.push(value);
            }
        }
    }

    // Reshape result (CPU -> GPU transfer)
    let mut result_shape = vec![new_height, new_width];
    result_shape.extend(&extra_dims);
    MxArray::from_float32(&result_data, &result_shape)
}

#[test]
fn test_interpolate_same_size() {
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let image = MxArray::from_float32(&data, &[2, 2]).unwrap();

    let result = bilinear_interpolate(&image, 2, 2).unwrap();
    let result_data = result.to_float32().unwrap();

    assert_eq!(result_data.len(), 4);
    // Should be approximately same values
    for (a, b) in data.iter().zip(result_data.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn test_interpolate_upscale() {
    // 2x2 -> 4x4
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let image = MxArray::from_float32(&data, &[2, 2]).unwrap();

    let result = bilinear_interpolate(&image, 4, 4).unwrap();
    let shape: Vec<i64> = result.shape().unwrap().as_ref().to_vec();

    assert_eq!(shape, vec![4, 4]);

    let result_data = result.to_float32().unwrap();
    assert_eq!(result_data.len(), 16);
}

#[test]
fn test_interpolate_downscale() {
    // 4x4 -> 2x2
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let image = MxArray::from_float32(&data, &[4, 4]).unwrap();

    let result = bilinear_interpolate(&image, 2, 2).unwrap();
    let shape: Vec<i64> = result.shape().unwrap().as_ref().to_vec();

    assert_eq!(shape, vec![2, 2]);
}

#[test]
fn test_interpolate_with_extra_dims() {
    // 2x2x3 (like position embeddings) -> 4x4x3
    let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let image = MxArray::from_float32(&data, &[2, 2, 3]).unwrap();

    let result = bilinear_interpolate(&image, 4, 4).unwrap();
    let shape: Vec<i64> = result.shape().unwrap().as_ref().to_vec();

    assert_eq!(shape, vec![4, 4, 3]);
}

#[test]
fn test_gpu_vs_cpu_correctness() {
    // Test that GPU implementation produces same results as CPU
    // Use a variety of sizes to test edge cases

    // Test case 1: Simple 2x2 -> 3x3
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let image = MxArray::from_float32(&data, &[2, 2]).unwrap();

    let gpu_result = bilinear_interpolate(&image, 3, 3).unwrap();
    let cpu_result = bilinear_interpolate_cpu(&image, 3, 3).unwrap();

    let gpu_data = gpu_result.to_float32().unwrap();
    let cpu_data = cpu_result.to_float32().unwrap();

    assert_eq!(gpu_data.len(), cpu_data.len());
    for (i, (g, c)) in gpu_data.iter().zip(cpu_data.iter()).enumerate() {
        // Use 1e-4 tolerance for floating point differences between CPU and GPU
        assert!(
            (g - c).abs() < 1e-4,
            "Mismatch at index {}: GPU={}, CPU={}",
            i,
            g,
            c
        );
    }

    // Test case 2: With extra dimension (like position embeddings)
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let image = MxArray::from_float32(&data, &[2, 3, 4]).unwrap();

    let gpu_result = bilinear_interpolate(&image, 5, 7).unwrap();
    let cpu_result = bilinear_interpolate_cpu(&image, 5, 7).unwrap();

    let gpu_data = gpu_result.to_float32().unwrap();
    let cpu_data = cpu_result.to_float32().unwrap();

    assert_eq!(gpu_data.len(), cpu_data.len());
    for (i, (g, c)) in gpu_data.iter().zip(cpu_data.iter()).enumerate() {
        assert!(
            (g - c).abs() < 1e-4,
            "Mismatch at index {}: GPU={}, CPU={}",
            i,
            g,
            c
        );
    }

    // Test case 3: Downscaling
    let data: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let image = MxArray::from_float32(&data, &[8, 8]).unwrap();

    let gpu_result = bilinear_interpolate(&image, 3, 3).unwrap();
    let cpu_result = bilinear_interpolate_cpu(&image, 3, 3).unwrap();

    let gpu_data = gpu_result.to_float32().unwrap();
    let cpu_data = cpu_result.to_float32().unwrap();

    assert_eq!(gpu_data.len(), cpu_data.len());
    for (i, (g, c)) in gpu_data.iter().zip(cpu_data.iter()).enumerate() {
        assert!(
            (g - c).abs() < 1e-4,
            "Mismatch at index {}: GPU={}, CPU={}",
            i,
            g,
            c
        );
    }
}

#[test]
fn test_interpolate_realistic_pos_embedding_size() {
    // Test with realistic position embedding dimensions
    // e.g., 27x27 grid with 1152 channels (like vision transformers)
    let h = 27;
    let w = 27;
    let channels = 128; // Using smaller channels for test speed
    let data: Vec<f32> = (0..(h * w * channels))
        .map(|i| (i as f32 / 1000.0).sin())
        .collect();
    let image = MxArray::from_float32(&data, &[h as i64, w as i64, channels as i64]).unwrap();

    // Resize to 24x24
    let result = bilinear_interpolate(&image, 24, 24).unwrap();
    let shape: Vec<i64> = result.shape().unwrap().as_ref().to_vec();

    assert_eq!(shape, vec![24, 24, channels as i64]);

    // Verify the result is not all zeros or NaN
    let result_data = result.to_float32().unwrap();
    let non_zero = result_data.iter().filter(|&&x| x.abs() > 1e-10).count();
    assert!(
        non_zero > result_data.len() / 2,
        "Result has too many zeros"
    );
    assert!(
        result_data.iter().all(|x| x.is_finite()),
        "Result contains NaN or Inf"
    );
}

#[test]
fn test_interpolate_1x1_align_corners_false() {
    // 4x4 -> 1x1: align_corners=false samples at (1.5, 1.5), averaging
    // the 4 center pixels (1,1)=5, (1,2)=6, (2,1)=9, (2,2)=10 -> 7.5.
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let image = MxArray::from_float32(&data, &[4, 4]).unwrap();

    let result = bilinear_interpolate(&image, 1, 1).unwrap();
    let shape: Vec<i64> = result.shape().unwrap().as_ref().to_vec();
    assert_eq!(shape, vec![1, 1]);

    let result_data = result.to_float32().unwrap();
    assert!(
        (result_data[0] - 7.5).abs() < 1e-5,
        "expected 7.5, got {}",
        result_data[0]
    );
}

#[test]
fn test_interpolate_preserves_bfloat16_dtype() -> Result<()> {
    let data: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let image_f32 = MxArray::from_float32(&data, &[2, 2, 4])?;
    let image_bf16 = image_f32.astype(DType::BFloat16)?;

    let result_bf16 = bilinear_interpolate(&image_bf16, 4, 4)?;
    assert_eq!(result_bf16.dtype()?, DType::BFloat16);
    assert_eq!(result_bf16.shape()?.as_ref(), &[4, 4, 4]);

    let ref_f32 = bilinear_interpolate(&image_f32, 4, 4)?;
    let got = result_bf16.to_float32()?;
    let expected = ref_f32.to_float32()?;
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected.iter()) {
        assert!(
            (a - b).abs() < 2e-2,
            "BF16 interpolation diverged from FP32: got {a}, expected {b}"
        );
    }
    Ok(())
}
