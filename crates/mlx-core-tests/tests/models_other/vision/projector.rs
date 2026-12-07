use mlx_core::array::MxArray;
use mlx_core::vision::projector::SpatialProjector;

fn random_array(shape: &[i64]) -> MxArray {
    let size: usize = shape.iter().map(|&s| s as usize).product();
    let data: Vec<f32> = (0..size)
        .map(|i| ((i % 100) as f32 - 50.0) / 100.0)
        .collect();
    MxArray::from_float32(&data, shape).unwrap()
}

#[test]
fn test_spatial_projector() {
    let dim = 16i64;
    let context_dim = 32i64;
    let merge = 2u32;
    let hidden_size = dim * (merge as i64).pow(2); // 16 * 4 = 64

    // Create weights
    let pre_norm_weight_data = vec![1.0f32; dim as usize];
    let pre_norm_weight = MxArray::from_float32(&pre_norm_weight_data, &[dim]).unwrap();
    let pre_norm_bias_data = vec![0.0f32; dim as usize];
    let pre_norm_bias = MxArray::from_float32(&pre_norm_bias_data, &[dim]).unwrap();

    let linear_1_weight = random_array(&[hidden_size, hidden_size]);
    let linear_1_bias_data = vec![0.0f32; hidden_size as usize];
    let linear_1_bias = MxArray::from_float32(&linear_1_bias_data, &[hidden_size]).unwrap();

    let linear_2_weight = random_array(&[context_dim, hidden_size]);
    let linear_2_bias_data = vec![0.0f32; context_dim as usize];
    let linear_2_bias = MxArray::from_float32(&linear_2_bias_data, &[context_dim]).unwrap();

    let projector = SpatialProjector::new(
        merge,
        &pre_norm_weight,
        &pre_norm_bias,
        &linear_1_weight,
        &linear_1_bias,
        &linear_2_weight,
        &linear_2_bias,
    )
    .unwrap();

    // Input: 1 image with grid [1, 4, 4] = 16 patches
    let x = random_array(&[16, dim]);
    let grid_thw_data = vec![1i32, 4, 4];
    let grid_thw = MxArray::from_int32(&grid_thw_data, &[1, 3]).unwrap();

    let output = projector.forward(&x, &grid_thw).unwrap();
    let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();

    // After 2x2 merge: 16 patches -> 4 patches
    // Output: [4, context_dim=32]
    assert_eq!(shape, vec![4, context_dim]);
}

#[test]
fn test_spatial_projector_multiple_images() {
    let dim = 8i64;
    let context_dim = 16i64;
    let merge = 2u32;
    let hidden_size = dim * (merge as i64).pow(2); // 8 * 4 = 32

    // Create weights (simplified for test)
    let pre_norm_weight_data = vec![1.0f32; dim as usize];
    let pre_norm_weight = MxArray::from_float32(&pre_norm_weight_data, &[dim]).unwrap();
    let pre_norm_bias_data = vec![0.0f32; dim as usize];
    let pre_norm_bias = MxArray::from_float32(&pre_norm_bias_data, &[dim]).unwrap();

    let linear_1_weight = random_array(&[hidden_size, hidden_size]);
    let linear_1_bias_data = vec![0.0f32; hidden_size as usize];
    let linear_1_bias = MxArray::from_float32(&linear_1_bias_data, &[hidden_size]).unwrap();

    let linear_2_weight = random_array(&[context_dim, hidden_size]);
    let linear_2_bias_data = vec![0.0f32; context_dim as usize];
    let linear_2_bias = MxArray::from_float32(&linear_2_bias_data, &[context_dim]).unwrap();

    let projector = SpatialProjector::new(
        merge,
        &pre_norm_weight,
        &pre_norm_bias,
        &linear_1_weight,
        &linear_1_bias,
        &linear_2_weight,
        &linear_2_bias,
    )
    .unwrap();

    // Input: 2 images
    // Image 1: [1, 4, 4] = 16 patches
    // Image 2: [1, 2, 2] = 4 patches
    // Total: 20 patches
    let x = random_array(&[20, dim]);
    let grid_thw_data = vec![1i32, 4, 4, 1, 2, 2];
    let grid_thw = MxArray::from_int32(&grid_thw_data, &[2, 3]).unwrap();

    let output = projector.forward(&x, &grid_thw).unwrap();
    let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();

    // After 2x2 merge:
    // Image 1: 16 -> 4 patches
    // Image 2: 4 -> 1 patch
    // Total: 5 merged patches
    assert_eq!(shape, vec![5, context_dim]);
}
