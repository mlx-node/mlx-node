use mlx_core::array::MxArray;
use mlx_core::vision::cnn::layers::{FrozenBatchNorm2d, MaxPool2d};

#[test]
fn test_frozen_batch_norm() {
    let weight = MxArray::from_float32(&[1.0, 1.0, 1.0, 1.0], &[4]).unwrap();
    let bias = MxArray::from_float32(&[0.0, 0.0, 0.0, 0.0], &[4]).unwrap();
    let running_mean = MxArray::from_float32(&[0.0, 0.0, 0.0, 0.0], &[4]).unwrap();
    let running_var = MxArray::from_float32(&[1.0, 1.0, 1.0, 1.0], &[4]).unwrap();

    let bn = FrozenBatchNorm2d::new(&weight, &bias, &running_mean, &running_var, 1e-5);

    let input = MxArray::from_float32(
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ],
        &[1, 2, 2, 4],
    )
    .unwrap();

    let output = bn.forward(&input).unwrap();
    let output_shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
    assert_eq!(output_shape, vec![1, 2, 2, 4]);
}

#[test]
fn test_max_pool_2d_k2_s1_ceil() {
    let pool = MaxPool2d::new(2, 1, true);

    let input = MxArray::from_float32(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        &[1, 3, 3, 1],
    )
    .unwrap();

    let output = pool.forward(&input).unwrap();
    let output_shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
    assert_eq!(output_shape, vec![1, 2, 2, 1]);

    output.eval();
    let data: Vec<f32> = output.to_float32().unwrap().to_vec();
    assert_eq!(data[0], 5.0);
    assert_eq!(data[1], 6.0);
    assert_eq!(data[2], 8.0);
    assert_eq!(data[3], 9.0);
}
