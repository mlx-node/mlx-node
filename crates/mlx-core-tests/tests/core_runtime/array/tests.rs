use mlx_core::array::{DType, MxArray};
use napi::bindgen_prelude::Either;

#[test]
fn host_export_preserves_layout_bits_and_completed_values() {
    let values = [-0.0f32, 1.5, -2.0, 3.25, 4.5, 5.0];
    let matrix = MxArray::from_float32(&values, &[2, 3]).unwrap();
    let contiguous = matrix.to_float32().unwrap();
    assert_eq!(contiguous[0].to_bits(), (-0.0f32).to_bits());
    let transposed = matrix.transpose(Some(&[1, 0])).unwrap();
    assert_eq!(
        transposed.to_float32().unwrap().as_ref(),
        &[-0.0, 3.25, 1.5, 4.5, -2.0, 5.0]
    );
    let column = matrix.slice(&[0, 1], &[2, 2]).unwrap();
    assert_eq!(column.to_float32().unwrap().as_ref(), &[1.5, 4.5]);
    let broadcast = MxArray::from_float32(&[2.5], &[1])
        .unwrap()
        .broadcast_to(&[2, 3])
        .unwrap();
    assert_eq!(broadcast.to_float32().unwrap().as_ref(), &[2.5; 6]);
    assert_eq!(broadcast.to_int32().unwrap().as_ref(), &[2; 6]);
    assert_eq!(broadcast.to_uint32().unwrap().as_ref(), &[2; 6]);
    let integers = MxArray::from_uint32(&[u32::MAX, 17, 1 << 31], &[3]).unwrap();
    assert_eq!(
        integers.to_uint32().unwrap().as_ref(),
        &[u32::MAX, 17, 1 << 31]
    );
    let lazy = matrix.mul_scalar(2.0).unwrap();
    MxArray::async_eval_arrays(&[&lazy]);
    assert_eq!(
        lazy.to_float32().unwrap().as_ref(),
        &[-0.0, 3.0, -4.0, 6.5, 9.0, 10.0]
    );
    assert!(
        MxArray::from_float32(&[], &[0])
            .unwrap()
            .to_float32()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn test_basic_array_creation() {
    let data = [1.0f32, 2.0, 3.0, 4.0];
    let arr = MxArray::from_float32(&data, &[2, 2]).unwrap();
    assert_eq!(arr.size().unwrap(), 4);
}

// Helper to compare float arrays with tolerance
fn assert_arrays_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Array lengths differ: {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() < tolerance,
            "Arrays differ at index {}: {} vs {} (diff: {})",
            i,
            a,
            e,
            (a - e).abs()
        );
    }
}

// Helper to convert BigInt64Array to Vec<i64>
fn shape_to_vec(shape: napi::bindgen_prelude::BigInt64Array) -> Vec<i64> {
    shape.as_ref().to_vec()
}

// Helper to convert Int32Array to Vec<i32>
fn int32_to_vec(arr: napi::bindgen_prelude::Int32Array) -> Vec<i32> {
    arr.as_ref().to_vec()
}

// ========================================
// Array Creation Operations
// ========================================

mod creation {
    use super::*;

    #[test]
    fn test_zeros() {
        let x = MxArray::zeros(&[2, 3], None).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![2, 3]);
        let values = x.to_float32().unwrap();
        assert_eq!(values.len(), 6);
        assert!(values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_ones() {
        let x = MxArray::ones(&[2, 3], None).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![2, 3]);
        let values = x.to_float32().unwrap();
        assert_eq!(values.len(), 6);
        assert!(values.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn test_full_scalar() {
        let x = MxArray::full(&[2, 3], Either::A(3.5), None).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![2, 3]);
        let values = x.to_float32().unwrap();
        assert_arrays_close(&values, &[3.5, 3.5, 3.5, 3.5, 3.5, 3.5], 1e-5);
    }

    #[test]
    fn test_full_with_int_dtype() {
        let x = MxArray::full(&[2, 2], Either::A(7.0), Some(DType::Int32)).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![2, 2]);
        let values = int32_to_vec(x.to_int32().unwrap());
        assert_eq!(values, vec![7, 7, 7, 7]);
    }

    #[test]
    fn test_arange() {
        let x = MxArray::arange(0.0, 5.0, None, None).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![5]);
        let values = x.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 1.0, 2.0, 3.0, 4.0], 1e-5);
    }

    #[test]
    fn test_arange_with_step() {
        let x = MxArray::arange(0.0, 10.0, Some(2.0), None).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![5]);
        let values = x.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 2.0, 4.0, 6.0, 8.0], 1e-5);
    }

    #[test]
    fn test_linspace_default() {
        let x = MxArray::linspace(0.0, 1.0, None, None).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![50]);
        let values = x.to_float32().unwrap();
        assert!((values[0] - 0.0).abs() < 1e-5);
        assert!((values[49] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_linspace_custom() {
        let x = MxArray::linspace(-2.0, 2.0, Some(5), Some(DType::Int32)).unwrap();
        assert_eq!(shape_to_vec(x.shape().unwrap()), vec![5]);
        let values = int32_to_vec(x.to_int32().unwrap());
        assert_eq!(values, vec![-2, -1, 0, 1, 2]);
    }

    #[test]
    fn test_eye_identity() {
        let eye = MxArray::eye(3, None, None, None).unwrap();
        assert_eq!(shape_to_vec(eye.shape().unwrap()), vec![3, 3]);
        let values = eye.to_float32().unwrap();
        assert_arrays_close(
            &values,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            1e-5,
        );
    }

    #[test]
    fn test_eye_rectangular_offset() {
        let eye = MxArray::eye(3, Some(4), Some(1), None).unwrap();
        assert_eq!(shape_to_vec(eye.shape().unwrap()), vec![3, 4]);
        let values = eye.to_float32().unwrap();
        let expected = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        assert_arrays_close(&values, &expected, 1e-5);
    }

    #[test]
    fn test_eye_negative_offset() {
        let eye = MxArray::eye(4, Some(3), Some(-1), None).unwrap();
        assert_eq!(shape_to_vec(eye.shape().unwrap()), vec![4, 3]);
        let values = eye.to_float32().unwrap();
        let expected = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_arrays_close(&values, &expected, 1e-5);
    }
}

// ========================================
// Arithmetic Operations
// ========================================

mod arithmetic {
    use super::*;

    #[test]
    fn test_add() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[4.0, 5.0, 6.0], &[3]).unwrap();
        let c = a.add(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[5.0, 7.0, 9.0], 1e-5);
    }

    #[test]
    fn test_add_scalar() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = a.add_scalar(10.0).unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[11.0, 12.0, 13.0], 1e-5);
    }

    #[test]
    fn test_sub() {
        let a = MxArray::from_float32(&[5.0, 6.0, 7.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let c = a.sub(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[4.0, 4.0, 4.0], 1e-5);
    }

    #[test]
    fn test_sub_scalar() {
        let a = MxArray::from_float32(&[5.0, 6.0, 7.0], &[3]).unwrap();
        let b = a.sub_scalar(2.0).unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[3.0, 4.0, 5.0], 1e-5);
    }

    #[test]
    fn test_mul() {
        let a = MxArray::from_float32(&[2.0, 3.0, 4.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[5.0, 6.0, 7.0], &[3]).unwrap();
        let c = a.mul(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[10.0, 18.0, 28.0], 1e-5);
    }

    #[test]
    fn test_mul_scalar() {
        let a = MxArray::from_float32(&[2.0, 3.0, 4.0], &[3]).unwrap();
        let b = a.mul_scalar(3.0).unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[6.0, 9.0, 12.0], 1e-5);
    }

    #[test]
    fn test_div() {
        let a = MxArray::from_float32(&[10.0, 20.0, 30.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[2.0, 4.0, 5.0], &[3]).unwrap();
        let c = a.div(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[5.0, 5.0, 6.0], 1e-5);
    }

    #[test]
    fn test_div_scalar() {
        let a = MxArray::from_float32(&[10.0, 20.0, 30.0], &[3]).unwrap();
        let b = a.div_scalar(10.0).unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn test_negative_numbers() {
        let a = MxArray::from_float32(&[-1.0, -2.0, -3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let c = a.add(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn test_floor_divide() {
        let a = MxArray::from_float32(&[7.0, 8.0, 9.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[2.0, 3.0, 4.0], &[3]).unwrap();
        let c = a.floor_divide(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[3.0, 2.0, 2.0], 1e-5);
    }

    #[test]
    fn test_remainder() {
        let a = MxArray::from_float32(&[7.0, 8.0, 9.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[3.0, 3.0, 4.0], &[3]).unwrap();
        let c = a.remainder(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 1.0], 1e-5);
    }

    #[test]
    fn test_power() {
        let a = MxArray::from_float32(&[2.0, 3.0, 4.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[2.0, 2.0, 2.0], &[3]).unwrap();
        let c = a.power(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[4.0, 9.0, 16.0], 1e-5);
    }
}

// ========================================
// Comparison Operations
// ========================================

mod comparison {
    use super::*;

    #[test]
    fn test_equal() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let c = a.equal(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 1.0, 1.0], 1e-5);
    }

    #[test]
    fn test_not_equal() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 0.0, 3.0], &[3]).unwrap();
        let c = a.not_equal(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 1.0, 0.0], 1e-5);
    }

    #[test]
    fn test_less() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[2.0, 2.0, 2.0], &[3]).unwrap();
        let c = a.less(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn test_greater() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[0.0, 2.0, 4.0], &[3]).unwrap();
        let c = a.greater(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn test_less_equal() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 2.0, 4.0], &[3]).unwrap();
        let c = a.less_equal(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 1.0, 1.0], 1e-5);
    }

    #[test]
    fn test_greater_equal() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[0.0, 2.0, 3.0], &[3]).unwrap();
        let c = a.greater_equal(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 1.0, 1.0], 1e-5);
    }
}

// ========================================
// Reduction Operations
// ========================================

mod reduction {
    use super::*;

    #[test]
    fn test_sum() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let sum = a.sum(None, None).unwrap();
        let values = sum.to_float32().unwrap();
        assert!((values[0] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn test_sum_along_axis() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

        let sum0 = a.sum(Some(&[0]), None).unwrap();
        let values0 = sum0.to_float32().unwrap();
        assert_arrays_close(&values0, &[5.0, 7.0, 9.0], 1e-5);

        let sum1 = a.sum(Some(&[1]), None).unwrap();
        let values1 = sum1.to_float32().unwrap();
        assert_arrays_close(&values1, &[6.0, 15.0], 1e-5);
    }

    #[test]
    fn test_mean() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let mean = a.mean(None, None).unwrap();
        let values = mean.to_float32().unwrap();
        assert!((values[0] - 2.5).abs() < 1e-5);
    }

    #[test]
    fn test_mean_along_axis() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

        let mean0 = a.mean(Some(&[0]), None).unwrap();
        let values0 = mean0.to_float32().unwrap();
        assert_arrays_close(&values0, &[2.5, 3.5, 4.5], 1e-5);

        let mean1 = a.mean(Some(&[1]), None).unwrap();
        let values1 = mean1.to_float32().unwrap();
        assert_arrays_close(&values1, &[2.0, 5.0], 1e-5);
    }

    #[test]
    fn test_prod() {
        let a = MxArray::from_float32(&[2.0, 3.0, 4.0], &[3]).unwrap();
        let prod = a.prod(None, None).unwrap();
        let values = prod.to_float32().unwrap();
        assert!((values[0] - 24.0).abs() < 1e-5);
    }

    #[test]
    fn test_max() {
        let a = MxArray::from_float32(&[1.0, 5.0, 3.0, 2.0], &[4]).unwrap();
        let max_val = a.max(None, None).unwrap();
        let values = max_val.to_float32().unwrap();
        assert!((values[0] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_min() {
        let a = MxArray::from_float32(&[1.0, 5.0, 3.0, 2.0], &[4]).unwrap();
        let min_val = a.min(None, None).unwrap();
        let values = min_val.to_float32().unwrap();
        assert!((values[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_argmax() {
        let a = MxArray::from_float32(&[1.0, 5.0, 3.0, 2.0], &[4]).unwrap();
        let idx = a.argmax(0, None).unwrap();
        let values = int32_to_vec(idx.to_int32().unwrap());
        assert_eq!(values[0], 1);
    }

    #[test]
    fn test_argmin() {
        let a = MxArray::from_float32(&[1.0, 5.0, 3.0, 2.0], &[4]).unwrap();
        let idx = a.argmin(0, None).unwrap();
        let values = int32_to_vec(idx.to_int32().unwrap());
        assert_eq!(values[0], 0);
    }
}

// ========================================
// Shape Operations
// ========================================

mod shape_ops {
    use super::*;

    #[test]
    fn test_reshape() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]).unwrap();
        let b = a.reshape(&[2, 3]).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![2, 3]);
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1e-5);
    }

    #[test]
    fn test_transpose_2d() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = a.transpose(None).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![3, 2]);
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 1e-5);
    }

    #[test]
    fn test_expand_dims() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = a.expand_dims(0).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![1, 3]);
    }

    #[test]
    fn test_squeeze() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[1, 3, 1]).unwrap();
        let b = a.squeeze(None).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![3]);
    }

    #[test]
    fn test_broadcast_to() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let b = a.broadcast_to(&[2, 3]).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![2, 3]);
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn test_slice_assign_axis_inplace_returns_err_on_invalid_update() {
        let mut base = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();

        // Out-of-bounds axis MUST return Err and leave `base` unchanged.
        let ok_patch = MxArray::from_float32(&[9.0, 10.0], &[2, 1]).unwrap();
        let oob_err = base.slice_assign_axis_inplace(5, 0, 1, &ok_patch);
        assert!(
            oob_err.is_err(),
            "slice_assign_axis_inplace with OOB axis must return Err, not Ok(())"
        );
        assert_eq!(
            base.to_float32().unwrap().as_ref(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        // Non-broadcastable update shape MUST return Err and leave `base` unchanged.
        let bad_shape = MxArray::from_float32(&[7.0; 10], &[2, 5]).unwrap();
        let shape_err = base.slice_assign_axis_inplace(1, 0, 2, &bad_shape);
        assert!(
            shape_err.is_err(),
            "slice_assign_axis_inplace with non-broadcastable shape must return Err, not Ok(())"
        );
        assert_eq!(
            base.to_float32().unwrap().as_ref(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        // Valid update returns Ok(()) and writes the target slice.
        let good_patch = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[2, 2]).unwrap();
        base.slice_assign_axis_inplace(1, 0, 2, &good_patch)
            .unwrap();
        assert_eq!(
            base.to_float32().unwrap().as_ref(),
            &[10.0, 20.0, 3.0, 30.0, 40.0, 6.0]
        );
    }
}

// ========================================
// Mathematical Functions
// ========================================

mod math_funcs {
    use super::*;

    #[test]
    fn test_exp() {
        use std::f32::consts::E;
        let a = MxArray::from_float32(&[0.0, 1.0, 2.0], &[3]).unwrap();
        let b = a.exp().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, E, E * E], 1e-4);
    }

    #[test]
    fn test_log() {
        use std::f32::consts::E;
        let a = MxArray::from_float32(&[1.0, E, E * E], &[3]).unwrap();
        let b = a.log().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 1.0, 2.0], 1e-4);
    }

    #[test]
    fn test_sqrt() {
        let a = MxArray::from_float32(&[1.0, 4.0, 9.0, 16.0], &[4]).unwrap();
        let b = a.sqrt().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0, 4.0], 1e-5);
    }

    #[test]
    fn test_square() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let b = a.square().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 4.0, 9.0, 16.0], 1e-5);
    }

    #[test]
    fn test_abs() {
        let a = MxArray::from_float32(&[-1.0, -2.0, 3.0, -4.0], &[4]).unwrap();
        let b = a.abs().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0, 4.0], 1e-5);
    }

    #[test]
    fn test_sin() {
        let a = MxArray::from_float32(&[0.0, std::f32::consts::PI / 2.0], &[2]).unwrap();
        let b = a.sin().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 1.0], 1e-5);
    }

    #[test]
    fn test_cos() {
        let a = MxArray::from_float32(&[0.0, std::f32::consts::PI], &[2]).unwrap();
        let b = a.cos().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, -1.0], 1e-5);
    }

    #[test]
    fn test_floor() {
        let a = MxArray::from_float32(&[1.2, 2.7, 3.5], &[3]).unwrap();
        let b = a.floor().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn test_ceil() {
        let a = MxArray::from_float32(&[1.2, 2.7, 3.5], &[3]).unwrap();
        let b = a.ceil().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[2.0, 3.0, 4.0], 1e-5);
    }

    #[test]
    fn test_round() {
        let a = MxArray::from_float32(&[1.2, 2.7, 3.5], &[3]).unwrap();
        let b = a.round().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 3.0, 4.0], 1e-5);
    }
}

// ========================================
// Logical Operations
// ========================================

mod logical {
    use super::*;

    #[test]
    fn test_logical_and() {
        let a = MxArray::from_float32(&[1.0, 0.0, 1.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 1.0, 0.0], &[3]).unwrap();
        let c = a.logical_and(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    fn test_logical_or() {
        let a = MxArray::from_float32(&[1.0, 0.0, 1.0], &[3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 1.0, 0.0], &[3]).unwrap();
        let c = a.logical_or(&b).unwrap();
        let values = c.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 1.0, 1.0], 1e-5);
    }

    #[test]
    fn test_logical_not() {
        let a = MxArray::from_float32(&[1.0, 0.0, 1.0], &[3]).unwrap();
        let b = a.logical_not().unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[0.0, 1.0, 0.0], 1e-5);
    }
}

// ========================================
// Indexing and Slicing
// ========================================

mod indexing {
    use super::*;

    #[test]
    fn test_slice_basic() {
        let a = MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0, 4.0], &[5]).unwrap();
        let b = a.slice(&[1], &[4]).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![3]);
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0], 1e-5);
    }

    #[test]
    fn test_slice_2d() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = a.slice(&[0, 1], &[2, 3]).unwrap();
        assert_eq!(shape_to_vec(b.shape().unwrap()), vec![2, 2]);
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[2.0, 3.0, 5.0, 6.0], 1e-5);
    }

    #[test]
    fn test_take() {
        let a = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
        let indices = MxArray::from_int32(&[0, 2, 3], &[3]).unwrap();
        let b = a.take(&indices, 0).unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[10.0, 30.0, 40.0], 1e-5);
    }
}

// ========================================
// Linear Algebra
// ========================================

mod linalg {
    use super::*;

    #[test]
    fn test_matmul_2d() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = MxArray::from_float32(&[5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(shape_to_vec(c.shape().unwrap()), vec![2, 2]);
        let values = c.to_float32().unwrap();
        // [[1,2], [3,4]] @ [[5,6], [7,8]] = [[19,22], [43,50]]
        assert_arrays_close(&values, &[19.0, 22.0, 43.0, 50.0], 1e-4);
    }

    #[test]
    fn test_matmul_vector() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(shape_to_vec(c.shape().unwrap()), vec![2]);
        let values = c.to_float32().unwrap();
        // [[1,2,3], [4,5,6]] @ [1,2,3] = [14, 32]
        assert_arrays_close(&values, &[14.0, 32.0], 1e-4);
    }
}

// ========================================
// Ordering Operations
// ========================================

mod ordering {
    use super::*;

    #[test]
    fn test_sort() {
        let a = MxArray::from_float32(&[3.0, 1.0, 4.0, 2.0], &[4]).unwrap();
        let b = a.sort(None).unwrap();
        let values = b.to_float32().unwrap();
        assert_arrays_close(&values, &[1.0, 2.0, 3.0, 4.0], 1e-5);
    }

    #[test]
    fn test_argsort() {
        let a = MxArray::from_float32(&[3.0, 1.0, 4.0, 2.0], &[4]).unwrap();
        let indices = a.argsort(None).unwrap();
        let values = int32_to_vec(indices.to_int32().unwrap());
        assert_eq!(values, vec![1, 3, 0, 2]);
    }
}

// ========================================
// Metadata and Utilities
// ========================================

mod metadata {
    use super::*;

    #[test]
    fn test_shape() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert_eq!(shape_to_vec(a.shape().unwrap()), vec![2, 3]);
    }

    #[test]
    fn test_ndim() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert_eq!(a.ndim().unwrap(), 2);
    }

    #[test]
    fn test_size() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert_eq!(a.size().unwrap(), 6);
    }

    #[test]
    fn test_dtype() {
        let a = MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).unwrap();
        assert_eq!(a.dtype().unwrap(), DType::Float32);

        let b = MxArray::from_int32(&[1, 2, 3], &[3]).unwrap();
        assert_eq!(b.dtype().unwrap(), DType::Int32);
    }

    #[test]
    fn test_astype() {
        let a = MxArray::from_float32(&[1.5, 2.7, 3.2], &[3]).unwrap();
        let b = a.astype(DType::Int32).unwrap();
        assert_eq!(b.dtype().unwrap(), DType::Int32);
        let values = int32_to_vec(b.to_int32().unwrap());
        assert_eq!(values, vec![1, 2, 3]);
    }

    #[test]
    fn test_nbytes_float32() {
        // Float32 = 4 bytes per element
        let arr = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        // 5 elements * 4 bytes = 20 bytes
        assert_eq!(arr.nbytes(), 20);
    }

    #[test]
    fn test_nbytes_int32() {
        // Int32 = 4 bytes per element
        let arr = MxArray::from_int32(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
        // 6 elements * 4 bytes = 24 bytes
        assert_eq!(arr.nbytes(), 24);
    }

    #[test]
    fn test_nbytes_uint32() {
        // Uint32 = 4 bytes per element
        let arr = MxArray::from_uint32(&[1, 2, 3, 4], &[2, 2]).unwrap();
        // 4 elements * 4 bytes = 16 bytes
        assert_eq!(arr.nbytes(), 16);
    }

    #[test]
    fn test_nbytes_2d_array() {
        // Create a 3x4 Float32 array = 12 elements
        let data: Vec<f32> = (1..=12).map(|x| x as f32).collect();
        let arr = MxArray::from_float32(&data, &[3, 4]).unwrap();
        // 12 elements * 4 bytes = 48 bytes
        assert_eq!(arr.nbytes(), 48);
    }

    #[test]
    fn test_nbytes_3d_array() {
        // Create a 2x3x4 Float32 array = 24 elements
        let data = vec![1.0f32; 24];
        let arr = MxArray::from_float32(&data, &[2, 3, 4]).unwrap();
        // 24 elements * 4 bytes = 96 bytes
        assert_eq!(arr.nbytes(), 96);
    }

    #[test]
    fn test_nbytes_zeros() {
        let arr = MxArray::zeros(&[10], Some(DType::Float32)).unwrap();
        // 10 elements * 4 bytes = 40 bytes
        assert_eq!(arr.nbytes(), 40);
    }

    #[test]
    fn test_nbytes_ones() {
        let arr = MxArray::ones(&[5, 5], Some(DType::Float32)).unwrap();
        // 25 elements * 4 bytes = 100 bytes
        assert_eq!(arr.nbytes(), 100);
    }

    #[test]
    fn test_nbytes_scalar() {
        let arr = MxArray::scalar_float(42.5).unwrap();
        // Scalar has at least some bytes allocated
        assert!(arr.nbytes() > 0);
    }

    #[test]
    fn test_nbytes_large_array() {
        // Create a larger array
        let size = 100000;
        let arr = MxArray::zeros(&[size], Some(DType::Float32)).unwrap();
        // 100,000 elements * 4 bytes = 400,000 bytes
        assert_eq!(arr.nbytes(), 400000);
    }
}

/// Edge case tests for functional components
///
/// Tests boundary conditions, extreme values, and error handling
/// to ensure robustness in production use.
mod edge_cases {
    use super::*;

    fn assert_shape_eq(arr: &MxArray, expected: &[i64]) {
        let shape = arr.shape().unwrap();
        let shape_vec: Vec<i64> = shape.to_vec();
        assert_eq!(shape_vec, expected, "Shape mismatch");
    }

    fn assert_all_finite(arr: &MxArray) {
        let data = arr.to_float32().unwrap();
        for (i, &val) in data.iter().enumerate() {
            assert!(
                val.is_finite(),
                "Value at index {} is not finite: {}",
                i,
                val
            );
        }
    }

    // Empty and Single Element Inputs
    #[test]
    fn test_single_token_sequences() {
        let vocab_size = 100i64;
        let hidden_size = 64i64;

        let embedding_weight =
            MxArray::random_normal(&[vocab_size, hidden_size], 0.0, 0.02, None).unwrap();
        let input_ids = MxArray::from_int32(&[42], &[1]).unwrap();

        let embeddings = embedding_weight.take(&input_ids, 0).unwrap();

        assert_shape_eq(&embeddings, &[1, hidden_size]);

        assert_all_finite(&embeddings);
    }

    #[test]
    fn test_single_batch_single_token() {
        let vocab_size = 50i64;
        let hidden_size = 32i64;

        let embedding_weight =
            MxArray::random_normal(&[vocab_size, hidden_size], 0.0, 0.02, None).unwrap();
        let input_ids = MxArray::from_int32(&[0], &[1, 1]).unwrap();

        let embeddings = embedding_weight.take(&input_ids, 0).unwrap();

        assert_shape_eq(&embeddings, &[1, 1, hidden_size]);
    }

    #[test]
    fn test_minimum_model_dimensions() {
        let batch_size = 1i64;
        let seq_len = 1i64;
        let hidden_size = 4i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);
    }

    // Very Long Sequences
    #[test]
    fn test_sequence_length_1024() {
        let batch_size = 1i64;
        let seq_len = 1024i64;
        let hidden_size = 128i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);

        // Check numerical stability
        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val.is_finite());
        assert!(max_val < 100.0, "Value should not explode, got {}", max_val);
    }

    #[test]
    fn test_sequence_length_2048() {
        let batch_size = 1i64;
        let seq_len = 2048i64;
        let hidden_size = 64i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);
    }

    // Large Batch Sizes
    #[test]
    fn test_batch_size_32() {
        let batch_size = 32i64;
        let seq_len = 16i64;
        let hidden_size = 128i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);
    }

    #[test]
    fn test_batch_size_64() {
        let batch_size = 64i64;
        let seq_len = 8i64;
        let hidden_size = 64i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);
    }

    // Extreme Values
    #[test]
    fn test_all_zeros_input() {
        let input = MxArray::zeros(&[2, 5, 64], None).unwrap();
        let weight = MxArray::random_normal(&[64, 64], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        // Output should be zero (or near zero)
        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val < 1e-5);
    }

    #[test]
    fn test_all_ones_input() {
        let input = MxArray::ones(&[2, 5, 64], None).unwrap();
        let weight = MxArray::random_normal(&[64, 64], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        // Output should be sum of weight columns
        assert_shape_eq(&output, &[2, 5, 64]);

        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val.is_finite());
    }

    #[test]
    fn test_negative_values() {
        let input = MxArray::full(&[2, 5, 64], Either::A(-1.0), None).unwrap();
        let weight = MxArray::random_normal(&[64, 64], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[2, 5, 64]);
        assert_all_finite(&output);
    }

    #[test]
    fn test_very_small_values() {
        let input = MxArray::full(&[2, 5, 64], Either::A(1e-8), None).unwrap();
        let weight = MxArray::random_normal(&[64, 64], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        // Output should be very small but finite
        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val.is_finite());
        assert!(max_val < 1e-5);
    }

    #[test]
    fn test_rms_norm_zero_mean() {
        // Input with zero mean but non-zero values
        let input = MxArray::from_float32(&[1.0, -1.0, 2.0, -2.0], &[4]).unwrap();
        let weight = MxArray::ones(&[4], None).unwrap();
        let eps = 1e-6;

        let squared = input.square().unwrap();
        let mean_squared = squared.mean(Some(&[-1]), Some(true)).unwrap();
        let eps_array = MxArray::full(&[], Either::A(eps), None).unwrap();
        let variance = mean_squared.add(&eps_array).unwrap();
        let rms = variance.sqrt().unwrap();
        let normalized = input.div(&rms).unwrap();
        let output = normalized.mul(&weight).unwrap();

        assert_all_finite(&output);
    }

    // Boundary Token IDs
    #[test]
    fn test_token_id_zero() {
        let vocab_size = 100i64;
        let hidden_size = 64i64;

        let embedding_weight =
            MxArray::random_normal(&[vocab_size, hidden_size], 0.0, 0.02, None).unwrap();
        let input_ids = MxArray::from_int32(&[0, 0, 0], &[3]).unwrap();

        let embeddings = embedding_weight.take(&input_ids, 0).unwrap();

        assert_shape_eq(&embeddings, &[3, hidden_size]);

        // All three should be identical (same token)
        let data = embeddings.to_float32().unwrap();
        let first = &data[0..hidden_size as usize];
        let second = &data[hidden_size as usize..2 * hidden_size as usize];

        let max_diff = first
            .iter()
            .zip(second.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(max_diff < 1e-6);
    }

    #[test]
    fn test_maximum_valid_token_id() {
        let vocab_size = 100i64;
        let hidden_size = 64i64;

        let embedding_weight =
            MxArray::random_normal(&[vocab_size, hidden_size], 0.0, 0.02, None).unwrap();
        let input_ids = MxArray::from_int32(&[(vocab_size - 1) as i32], &[1]).unwrap();

        let embeddings = embedding_weight.take(&input_ids, 0).unwrap();

        assert_shape_eq(&embeddings, &[1, hidden_size]);
        assert_all_finite(&embeddings);
    }

    #[test]
    fn test_repeated_tokens() {
        let vocab_size = 50i64;
        let hidden_size = 32i64;

        let embedding_weight =
            MxArray::random_normal(&[vocab_size, hidden_size], 0.0, 0.02, None).unwrap();
        let input_ids = MxArray::from_int32(&[5, 5, 5, 5, 5], &[5]).unwrap();

        let embeddings = embedding_weight.take(&input_ids, 0).unwrap();

        assert_shape_eq(&embeddings, &[5, hidden_size]);

        // All should be identical
        let data = embeddings.to_float32().unwrap();
        for i in 1..5 {
            let current = &data[(i * hidden_size as usize)..((i + 1) * hidden_size as usize)];
            let first = &data[0..hidden_size as usize];
            let max_diff = current
                .iter()
                .zip(first.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6);
        }
    }

    // Dimension Preservation
    #[test]
    fn test_preserve_shapes_through_operations() {
        let batch = 2i64;
        let seq = 5i64;
        let hidden = 64i64;

        let input = MxArray::random_normal(&[batch, seq, hidden], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden, hidden], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        // Should maintain batch and sequence dimensions
        let result_shape = output.shape().unwrap();
        assert_eq!(result_shape[0], batch);
        assert_eq!(result_shape[1], seq);
        assert_eq!(result_shape[2], hidden);
    }

    #[test]
    fn test_asymmetric_weight_matrices() {
        let batch = 2i64;
        let seq = 5i64;
        let in_dim = 64i64;
        let out_dim = 128i64;

        let input = MxArray::random_normal(&[batch, seq, in_dim], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[out_dim, in_dim], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch, seq, out_dim]);
    }

    // Numerical Precision
    #[test]
    fn test_precision_through_multiple_operations() {
        let input = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let identity = MxArray::from_float32(
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            &[4, 4],
        )
        .unwrap();

        // Multiply by identity 10 times
        let mut result = input.reshape(&[1, 4]).unwrap();
        for _ in 0..10 {
            result = result.matmul(&identity).unwrap();
        }

        // Should still be close to original
        let final_result = result.reshape(&[4]).unwrap();
        let diff = final_result.sub(&input).unwrap();
        let max_diff = diff
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_diff < 1e-5);
    }

    #[test]
    fn test_repeated_normalization() {
        let mut input = MxArray::random_normal(&[2, 8], 0.0, 1.0, None).unwrap();
        let weight = MxArray::ones(&[8], None).unwrap();
        let eps = 1e-6;

        // Normalize 5 times
        for _ in 0..5 {
            let squared = input.square().unwrap();
            let mean_squared = squared.mean(Some(&[-1]), Some(true)).unwrap();
            let eps_array = MxArray::full(&[], Either::A(eps), None).unwrap();
            let variance = mean_squared.add(&eps_array).unwrap();
            let rms = variance.sqrt().unwrap();
            input = input.div(&rms).unwrap().mul(&weight).unwrap();
        }

        // RMS should still be close to 1
        let final_squared = input.square().unwrap();
        let final_rms = final_squared
            .mean(Some(&[-1]), Some(false))
            .unwrap()
            .sqrt()
            .unwrap();
        let avg_rms = final_rms.mean(None, None).unwrap().to_float32().unwrap()[0];
        assert!(
            (avg_rms - 1.0).abs() < 0.1,
            "Expected ~1.0, got {}",
            avg_rms
        );
    }

    // Memory and Performance
    #[test]
    fn test_moderate_size_efficiency() {
        let batch_size = 8i64;
        let seq_len = 128i64;
        let hidden_size = 256i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);
    }

    #[test]
    fn test_large_model_dimensions() {
        let batch_size = 4i64;
        let seq_len = 64i64;
        let hidden_size = 1024i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let weight = MxArray::random_normal(&[hidden_size, hidden_size], 0.0, 0.02, None).unwrap();

        let output = input.matmul(&weight.transpose(None).unwrap()).unwrap();

        assert_shape_eq(&output, &[batch_size, seq_len, hidden_size]);

        // Check numerical stability with large dimensions
        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val.is_finite());
        assert!(max_val < 10.0, "Should stay bounded, got {}", max_val);
    }

    // SwiGLU Edge Cases
    #[test]
    fn test_swiglu_zero_gate_values() {
        let batch_size = 2i64;
        let seq_len = 5i64;
        let hidden_size = 32i64;
        let intermediate_size = 128i64;

        let input =
            MxArray::random_normal(&[batch_size, seq_len, hidden_size], 0.0, 0.02, None).unwrap();
        let gate_weight = MxArray::zeros(&[intermediate_size, hidden_size], None).unwrap();
        let up_weight =
            MxArray::random_normal(&[intermediate_size, hidden_size], 0.0, 0.02, None).unwrap();
        let down_weight =
            MxArray::random_normal(&[hidden_size, intermediate_size], 0.0, 0.02, None).unwrap();

        let gate = input.matmul(&gate_weight.transpose(None).unwrap()).unwrap();
        let up = input.matmul(&up_weight.transpose(None).unwrap()).unwrap();

        // SiLU of zero is zero
        let neg_gate = gate.negative().unwrap();
        let exp_neg_gate = neg_gate.exp().unwrap();
        let one = MxArray::full(&[], Either::A(1.0), None).unwrap();
        let one_plus_exp = one.add(&exp_neg_gate).unwrap();
        let sigmoid = one.div(&one_plus_exp).unwrap();
        let gate_act = gate.mul(&sigmoid).unwrap();

        let gated = gate_act.mul(&up).unwrap();
        let output = gated.matmul(&down_weight.transpose(None).unwrap()).unwrap();

        // Output should be near zero
        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val < 1e-4);
    }

    #[test]
    fn test_swiglu_extreme_activation_values() {
        let batch = 2i64;
        let seq = 3i64;
        let hidden = 16i64;
        let intermediate = 64i64;

        let input = MxArray::full(&[batch, seq, hidden], Either::A(10.0), None).unwrap();
        let gate_weight = MxArray::random_normal(&[intermediate, hidden], 0.0, 0.02, None).unwrap();
        let up_weight = MxArray::random_normal(&[intermediate, hidden], 0.0, 0.02, None).unwrap();
        let down_weight = MxArray::random_normal(&[hidden, intermediate], 0.0, 0.02, None).unwrap();

        let gate = input.matmul(&gate_weight.transpose(None).unwrap()).unwrap();
        let up = input.matmul(&up_weight.transpose(None).unwrap()).unwrap();
        let neg_gate = gate.negative().unwrap();
        let exp_neg_gate = neg_gate.exp().unwrap();
        let one = MxArray::full(&[], Either::A(1.0), None).unwrap();
        let one_plus_exp = one.add(&exp_neg_gate).unwrap();
        let sigmoid = one.div(&one_plus_exp).unwrap();
        let gate_act = gate.mul(&sigmoid).unwrap();
        let gated = gate_act.mul(&up).unwrap();
        let output = gated.matmul(&down_weight.transpose(None).unwrap()).unwrap();

        // Should not overflow
        let max_val = output
            .abs()
            .unwrap()
            .max(None, None)
            .unwrap()
            .to_float32()
            .unwrap()[0];
        assert!(max_val.is_finite());
    }
}

// ========================================
// Metal Buffer Extraction Tests
// ========================================

mod metal_buffer {
    use super::*;

    #[test]
    fn test_deep_copy_preserves_slice_values() {
        let source = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]).unwrap();
        let slice = source.slice(&[1], &[5]).unwrap();
        let copied = slice.deep_copy().unwrap();
        MxArray::eval_arrays(&[&source, &slice, &copied]).unwrap();

        assert_eq!(
            slice.to_float32().unwrap().to_vec(),
            copied.to_float32().unwrap().to_vec()
        );
        assert_eq!(copied.shape().unwrap().as_ref(), &[4]);
    }

    // Basic as_raw_ptr tests work on all platforms
    #[test]
    fn test_as_raw_ptr_not_null() {
        let arr = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        arr.eval();
        let ptr = arr.as_raw_ptr();
        assert!(!ptr.is_null(), "Raw pointer should not be null");
    }

    #[test]
    fn test_as_raw_ptr_different_arrays() {
        let arr1 = MxArray::from_float32(&[1.0, 2.0], &[2]).unwrap();
        let arr2 = MxArray::from_float32(&[3.0, 4.0], &[2]).unwrap();
        arr1.eval();
        arr2.eval();

        let ptr1 = arr1.as_raw_ptr();
        let ptr2 = arr2.as_raw_ptr();

        // Different arrays should have different handles
        assert_ne!(ptr1, ptr2, "Different arrays should have different handles");
    }

    #[test]
    fn test_as_raw_ptr_after_eval() {
        let arr = MxArray::random_normal(&[100, 100], 0.0, 1.0, None).unwrap();
        arr.eval();

        let ptr = arr.as_raw_ptr();
        assert!(!ptr.is_null());

        // The array should still be usable after getting ptr
        let data = arr.to_float32().unwrap();
        assert_eq!(data.len(), 10000);
    }

    // Metal-specific tests only run on macOS
    #[cfg(target_os = "macos")]
    mod macos_metal_tests {
        use super::*;

        #[test]
        fn test_metal_buffer_extraction() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};

            let arr = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
            arr.eval();
            synchronize_mlx();

            let ptr = arr.as_raw_ptr();
            let buffer_info = unsafe { MlxMetalBuffer::from_mlx_array(ptr) };

            assert!(
                buffer_info.is_some(),
                "Should extract Metal buffer from evaluated array"
            );

            let info = buffer_info.unwrap();
            assert!(
                !info.buffer_ptr.is_null(),
                "Buffer pointer should not be null"
            );
            assert!(info.data_size > 0, "Data size should be positive");
            assert_eq!(info.itemsize, 4, "Float32 should have itemsize 4");
        }

        #[test]
        fn test_deep_copy_keeps_zero_offset_after_source_owners_drop() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};
            let copied = {
                let source = MxArray::from_float32(&[1., 2., 3., 4., 5., 6., 7., 8.], &[8])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                MxArray::eval_arrays(&[&source]).unwrap();
                source.slice(&[2], &[6]).unwrap().deep_copy().unwrap()
            };
            // No source/view handle survives to prevent buffer donation.
            MxArray::eval_arrays(&[&copied]).unwrap();
            synchronize_mlx();
            let info = unsafe { MlxMetalBuffer::from_mlx_array(copied.as_raw_ptr()) }.unwrap();
            assert_eq!(info.offset, 0);
            assert_eq!(copied.to_float32().unwrap().as_ref(), &[3., 4., 5., 6.]);
        }

        #[test]
        fn test_deep_copy_owns_an_independent_metal_buffer() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};

            let source =
                MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8]).unwrap();
            let slice = source.slice(&[2], &[6]).unwrap();
            let copied = slice.deep_copy().unwrap();
            MxArray::eval_arrays(&[&source, &slice, &copied]).unwrap();
            synchronize_mlx();

            let source_info = unsafe { MlxMetalBuffer::from_mlx_array(source.as_raw_ptr()) }
                .expect("source should have a Metal buffer");
            let slice_info = unsafe { MlxMetalBuffer::from_mlx_array(slice.as_raw_ptr()) }
                .expect("slice should have a Metal buffer");
            let copy_info = unsafe { MlxMetalBuffer::from_mlx_array(copied.as_raw_ptr()) }
                .expect("deep copy should have a Metal buffer");

            assert_ne!(
                copy_info.buffer_ptr, source_info.buffer_ptr,
                "deep copy must not retain the source allocation"
            );
            assert_ne!(
                copy_info.buffer_ptr, slice_info.buffer_ptr,
                "deep copy must not share the slice's parent allocation"
            );
            assert_eq!(
                copy_info.offset, 0,
                "deep copy must begin at its own buffer"
            );
            assert_eq!(
                slice.to_float32().unwrap().to_vec(),
                copied.to_float32().unwrap().to_vec()
            );
        }

        #[test]
        fn test_metal_buffer_offset() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};

            // Create a sliced array to test offset
            let arr = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]).unwrap();
            arr.eval();
            synchronize_mlx();

            let ptr = arr.as_raw_ptr();
            let buffer_info = unsafe { MlxMetalBuffer::from_mlx_array(ptr) };

            assert!(buffer_info.is_some());
            let info = buffer_info.unwrap();

            // Full array should have offset 0
            assert_eq!(info.offset, 0, "Full array should have zero offset");
        }

        #[test]
        fn test_metal_buffer_data_size() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};

            // 8 float32 elements
            let arr =
                MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8]).unwrap();
            arr.eval();
            synchronize_mlx();

            let ptr = arr.as_raw_ptr();
            let buffer_info = unsafe { MlxMetalBuffer::from_mlx_array(ptr) };

            assert!(buffer_info.is_some());
            let info = buffer_info.unwrap();

            // data_size returns number of elements, not bytes
            assert_eq!(info.data_size, 8, "Data size should be 8 elements");
            assert_eq!(info.itemsize, 4, "Float32 itemsize should be 4 bytes");
            assert_eq!(info.data_size_bytes(), 32, "Total size should be 32 bytes");
        }

        #[test]
        fn test_metal_synchronize() {
            use mlx_paged_attn::metal::synchronize_mlx;

            // Create and evaluate a large array to ensure GPU work is queued
            let arr = MxArray::random_normal(&[1000, 1000], 0.0, 1.0, None).unwrap();
            let result = arr.matmul(&arr.transpose(None).unwrap()).unwrap();
            result.eval();

            // Should not panic
            synchronize_mlx();

            // Array should be fully evaluated now
            let data = result.to_float32().unwrap();
            assert_eq!(data.len(), 1000 * 1000);
        }

        #[test]
        fn test_metal_extraction_supported() {
            use mlx_paged_attn::metal::is_metal_extraction_supported;

            // On macOS, Metal extraction is typically supported but may not be
            // available on headless CI, VMs, or systems without Metal GPU.
            // We just verify the function runs and returns a valid boolean.
            let supported = is_metal_extraction_supported();
            eprintln!("Metal extraction supported: {}", supported);
            // Don't assert - headless CI may not have Metal
        }

        #[test]
        fn test_sliced_array_metal_buffer() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};

            // Create array and take a slice
            let full_arr =
                MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8]).unwrap();
            let sliced = full_arr.slice(&[2], &[6]).unwrap();
            sliced.eval();
            synchronize_mlx();

            let ptr = sliced.as_raw_ptr();
            let buffer_info = unsafe { MlxMetalBuffer::from_mlx_array(ptr) };

            assert!(
                buffer_info.is_some(),
                "Should extract buffer from sliced array"
            );
        }

        #[test]
        fn test_2d_array_metal_buffer() {
            use mlx_paged_attn::metal::{MlxMetalBuffer, synchronize_mlx};

            let arr = MxArray::random_normal(&[16, 32], 0.0, 1.0, None).unwrap();
            arr.eval();
            synchronize_mlx();

            let ptr = arr.as_raw_ptr();
            let buffer_info = unsafe { MlxMetalBuffer::from_mlx_array(ptr) };

            assert!(buffer_info.is_some());
            let info = buffer_info.unwrap();

            // 16 * 32 = 512 elements (data_size returns element count, not bytes)
            assert_eq!(info.data_size, 512, "Data size should be 512 elements");
            assert_eq!(info.data_size_bytes(), 2048, "Total bytes should be 2048");
        }
    }

    #[test]
    fn test_to_float32_vec_matches_to_float32() {
        let vals: Vec<f32> = (0..128).map(|i| (i as f32 * 0.17).sin()).collect();
        let arr = MxArray::from_float32(&vals, &[4, 32]).unwrap();
        assert_eq!(
            arr.to_float32_vec().unwrap(),
            arr.to_float32().unwrap().to_vec()
        );
        let bf = arr.astype(DType::BFloat16).unwrap();
        assert_eq!(
            bf.to_float32_vec().unwrap(),
            bf.to_float32().unwrap().to_vec()
        );
    }

    #[test]
    fn test_as_strided_and_rfft_power_matches_rustfft() {
        use rustfft::{FftPlanner, num_complex::Complex32};

        let n_fft = 400usize;
        let hop = 160usize;
        let n_frames = 5usize;
        let total_samples = (n_frames - 1) * hop + n_fft;
        let signal: Vec<f32> = (0..total_samples)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.05 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.02 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
            })
            .collect();
        let hann: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n_fft as f32).cos()))
            .collect();

        // Build strided frames [n_frames, n_fft] via MxArray::as_strided
        let sig_arr = MxArray::from_float32(&signal, &[total_samples as i64]).unwrap();
        let win_arr = MxArray::from_float32(&hann, &[1, n_fft as i64]).unwrap();
        let frames = sig_arr
            .as_strided(&[n_frames as i64, n_fft as i64], &[hop as i64, 1], 0)
            .unwrap();
        let windowed = frames.mul(&win_arr).unwrap();
        let power = windowed.rfft_power(-1).unwrap();
        assert_eq!(power.dtype().unwrap(), DType::Float32);
        assert_eq!(
            power.shape().unwrap().as_ref(),
            &[n_frames as i64, (n_fft / 2 + 1) as i64]
        );
        let got = power.to_float32_vec().unwrap();

        // Reference with rustfft on each Hann-windowed 400-sample frame
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let bins = n_fft / 2 + 1;
        let mut max_diff = 0.0f32;
        let mut max_rel = 0.0f32;
        for f in 0..n_frames {
            let mut buf: Vec<Complex32> = (0..n_fft)
                .map(|j| Complex32::new(signal[f * hop + j] * hann[j], 0.0))
                .collect();
            fft.process(&mut buf);
            for b in 0..bins {
                let expected = buf[b].norm_sqr();
                let actual = got[f * bins + b];
                let diff = (actual - expected).abs();
                max_diff = max_diff.max(diff);
                max_rel = max_rel.max(diff / expected.abs().max(1.0));
            }
        }
        assert!(
            max_diff < 1e-4 && max_rel < 1e-5,
            "rfft_power vs rustfft max_diff={max_diff} max_rel={max_rel}"
        );

        // Bounds checks on as_strided reject out-of-bounds views and mismatched lengths.
        assert!(
            sig_arr
                .as_strided(&[n_frames as i64, n_fft as i64], &[hop as i64], 0)
                .is_err()
        );
        assert!(
            sig_arr
                .as_strided(&[10, n_fft as i64], &[hop as i64, 1], 0)
                .is_err()
        );
        assert!(sig_arr.as_strided(&[-1, 4], &[4, 1], 0).is_err());
    }

    #[test]
    fn test_as_strided_edge_cases() {
        let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let arr = MxArray::from_float32(&data, &[16]).unwrap();

        // Empty views with extreme strides (i64::MIN / i64::MAX) must succeed
        // and evaluate cleanly without triggering signed stride overflow in MLX.
        let empty_a = arr.as_strided(&[0, 4], &[i64::MIN, 1], 0).unwrap();
        assert_eq!(empty_a.shape().unwrap().as_ref(), &[0, 4]);
        assert_eq!(empty_a.dtype().unwrap(), DType::Float32);
        assert!(empty_a.to_float32_vec().unwrap().is_empty());

        let empty_b = arr.as_strided(&[4, 0], &[i64::MAX, i64::MIN], 0).unwrap();
        assert_eq!(empty_b.shape().unwrap().as_ref(), &[4, 0]);
        assert_eq!(empty_b.dtype().unwrap(), DType::Float32);
        assert!(empty_b.to_float32_vec().unwrap().is_empty());

        // Empty view offset == total_elems is permitted; offset > total_elems is rejected.
        let empty_end = arr.as_strided(&[0, 2], &[i64::MIN, i64::MAX], 16).unwrap();
        assert_eq!(empty_end.shape().unwrap().as_ref(), &[0, 2]);
        assert!(empty_end.to_float32_vec().unwrap().is_empty());
        assert!(arr.as_strided(&[0, 2], &[1, 1], 17).is_err());

        // Oversized dimension exceeding ShapeElem (i32::MAX) must be rejected,
        // even when another dimension is 0.
        let over_dim = i64::from(i32::MAX) + 1;
        assert!(arr.as_strided(&[over_dim], &[0], 0).is_err());
        assert!(arr.as_strided(&[over_dim, 0], &[0, 0], 0).is_err());

        // Overflowing positive and negative stride products must be rejected safely.
        assert!(
            arr.as_strided(&[1000, 1000], &[i64::MAX / 2, 1], 0)
                .is_err()
        );
        assert!(arr.as_strided(&[1000, 1000], &[i64::MIN, 1], 10).is_err());
        assert!(arr.as_strided(&[2, 2], &[i64::MIN, 1], 10).is_err());

        // Logical element count overflow with zero strides must be rejected.
        assert!(
            arr.as_strided(
                &[1_000_000_000, 1_000_000_000, 1_000_000_000],
                &[0, 0, 0],
                0
            )
            .is_err()
        );

        // Byte-count overflow with zero strides where logical_elems <= i64::MAX
        // (2^62) but logical_elems * sizeof(f32) > usize::MAX (2^64) must be
        // rejected without allocating.
        let one = MxArray::from_float32(&[1.0], &[1]).unwrap();
        assert!(
            one.as_strided(&[1 << 30, 1 << 30, 4], &[0, 0, 0], 0)
                .is_err()
        );

        // Valid negative stride (reverse slice) and 0-D scalar view.
        let rev = arr.as_strided(&[4], &[-1], 3).unwrap();
        assert_eq!(rev.to_float32_vec().unwrap(), vec![3.0, 2.0, 1.0, 0.0]);
        assert!(arr.as_strided(&[5], &[-1], 3).is_err());

        let scalar = arr.as_strided(&[], &[], 7).unwrap();
        assert!(scalar.shape().unwrap().is_empty());
        assert_eq!(scalar.to_float32_vec().unwrap(), vec![7.0]);
        assert!(arr.as_strided(&[], &[], 16).is_err());
    }

    #[test]
    fn test_as_strided_non_contiguous_rank1_inputs() {
        // 1. Lazy rank-1 broadcast_to view (stride 0, not row-contiguous).
        let bcast = MxArray::from_float32(&[3.5], &[1])
            .unwrap()
            .broadcast_to(&[4])
            .unwrap();
        let bcast_1d = bcast.as_strided(&[4], &[1], 0).unwrap();
        bcast_1d.eval();
        assert_eq!(bcast_1d.to_float32().unwrap().to_vec(), vec![3.5; 4]);

        let bcast_2d = bcast.as_strided(&[2, 3], &[1, 1], 0).unwrap();
        bcast_2d.eval();
        assert_eq!(bcast_2d.shape().unwrap().as_ref(), &[2, 3]);
        assert_eq!(bcast_2d.to_float32().unwrap().to_vec(), vec![3.5; 6]);

        // 2. Lazy reversed rank-1 view (negative stride, NOT eval'd before second as_strided).
        let base = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[4]).unwrap();
        let reversed_lazy = base.as_strided(&[4], &[-1], 3).unwrap();
        let rev_2d = reversed_lazy.as_strided(&[2, 2], &[2, 1], 0).unwrap();
        rev_2d.eval();
        assert_eq!(rev_2d.shape().unwrap().as_ref(), &[2, 2]);
        assert_eq!(
            rev_2d.to_float32().unwrap().to_vec(),
            vec![40.0, 30.0, 20.0, 10.0]
        );

        // 3. Lazy strided 1D views (stride 2): via chained as_strided and via
        //    squeezed column slice.
        let eight = MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[8]).unwrap();
        let evens_lazy = eight.as_strided(&[4], &[2], 0).unwrap();
        let evens_win = evens_lazy.as_strided(&[2, 3], &[1, 1], 0).unwrap();
        evens_win.eval();
        assert_eq!(evens_win.shape().unwrap().as_ref(), &[2, 3]);
        assert_eq!(
            evens_win.to_float32().unwrap().to_vec(),
            vec![0.0, 2.0, 4.0, 2.0, 4.0, 6.0]
        );

        let mat =
            MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[4, 2]).unwrap();
        let odds_1d_strided = mat
            .slice(&[0, 1], &[4, 2])
            .unwrap()
            .squeeze(Some(&[1]))
            .unwrap();
        let odds_win = odds_1d_strided.as_strided(&[2, 3], &[1, 1], 0).unwrap();
        odds_win.eval();
        assert_eq!(odds_win.shape().unwrap().as_ref(), &[2, 3]);
        assert_eq!(
            odds_win.to_float32().unwrap().to_vec(),
            vec![1.0, 3.0, 5.0, 3.0, 5.0, 7.0]
        );
    }

    #[test]
    fn test_qwen3_fused_decode_step_dense_bf16_and_mxfp4_parity() {
        use mlx_sys as sys;
        use std::ptr;

        // Use head_dim=128 so mlx_qk_norm_rope + mlx_fused_add_rmsnorm + mlx_kv_store_rows
        // ALL activate on Metal (and hidden_size=128 divisible by 32 for MXFP4).
        let hidden_size = 128i32;
        let num_heads = 2i32;
        let num_kv_heads = 1i32;
        let head_dim = 128i32;
        let intermediate_size = 256i32;
        let num_layers = 2i32;
        let vocab_size = 64i32;
        let rope_theta = 1_000_000.0f32;
        let norm_eps = 1e-6f32;

        let make_bf16 = |shape: &[i64], seed: f32, scale: f32| {
            let n = shape.iter().product::<i64>() as usize;
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.13 + seed).sin()) * scale)
                .collect();
            MxArray::from_float32(&vals, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let make_norm = |dim: i64, seed: f32| {
            let vals: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 * 0.09 + seed).cos()) * 0.2)
                .collect();
            MxArray::from_float32(&vals, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };

        let emb_dense = make_bf16(&[vocab_size as i64, hidden_size as i64], 0.1, 0.3);
        let final_norm = make_norm(hidden_size as i64, 9.0);
        let mut dense_layers: Vec<Vec<MxArray>> = Vec::new();
        for l in 0..num_layers {
            let s = (l + 1) as f32 * 1.7;
            dense_layers.push(vec![
                make_norm(hidden_size as i64, s + 0.1), // input_norm
                make_norm(hidden_size as i64, s + 0.2), // post_attn_norm
                make_bf16(
                    &[(num_heads * head_dim) as i64, hidden_size as i64],
                    s + 0.3,
                    0.08,
                ), // q
                make_bf16(
                    &[(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    s + 0.4,
                    0.08,
                ), // k
                make_bf16(
                    &[(num_kv_heads * head_dim) as i64, hidden_size as i64],
                    s + 0.5,
                    0.08,
                ), // v
                make_bf16(
                    &[hidden_size as i64, (num_heads * head_dim) as i64],
                    s + 0.6,
                    0.08,
                ), // o
                make_norm(head_dim as i64, s + 0.7),    // q_norm
                make_norm(head_dim as i64, s + 0.8),    // k_norm
                make_bf16(
                    &[intermediate_size as i64, hidden_size as i64],
                    s + 0.9,
                    0.08,
                ), // gate
                make_bf16(
                    &[intermediate_size as i64, hidden_size as i64],
                    s + 1.0,
                    0.08,
                ), // up
                make_bf16(
                    &[hidden_size as i64, intermediate_size as i64],
                    s + 1.1,
                    0.08,
                ), // down
            ]);
        }

        let quantize_mxfp4 = |w: &MxArray| -> (MxArray, MxArray) {
            let mut q = ptr::null_mut();
            let mut s = ptr::null_mut();
            let mut b = ptr::null_mut();
            let ok = unsafe {
                sys::mlx_quantize(
                    w.as_raw_ptr(),
                    32,
                    4,
                    c"mxfp4".as_ptr(),
                    &mut q,
                    &mut s,
                    &mut b,
                )
            };
            assert!(ok && !q.is_null() && !s.is_null() && b.is_null());
            (
                MxArray::from_handle(q, "mxfp4:w").unwrap(),
                MxArray::from_handle(s, "mxfp4:s").unwrap(),
            )
        };

        for quantized in [false, true] {
            let (emb_w, emb_s): (MxArray, Option<MxArray>) = if quantized {
                let (q, s) = quantize_mxfp4(&emb_dense);
                (q, Some(s))
            } else {
                (emb_dense.clone(), None)
            };

            let mut lw_owned: Vec<MxArray> = Vec::new();
            let mut qs_owned: Vec<MxArray> = Vec::new();
            let mut lw_ptrs: Vec<*mut sys::mlx_array> = Vec::new();
            let mut qs_ptrs: Vec<*mut sys::mlx_array> = Vec::new();

            for dl in &dense_layers {
                // [in_norm, post_norm, q, k, v, o, q_norm, k_norm, gate, up, down]
                let mut layer_11: Vec<MxArray> = Vec::with_capacity(11);
                layer_11.push(dl[0].clone());
                layer_11.push(dl[1].clone());
                for idx in [2usize, 3, 4, 5] {
                    if quantized {
                        let (q, s) = quantize_mxfp4(&dl[idx]);
                        layer_11.push(q);
                        qs_owned.push(s);
                    } else {
                        layer_11.push(dl[idx].clone());
                    }
                }
                layer_11.push(dl[6].clone());
                layer_11.push(dl[7].clone());
                for idx in [8usize, 9, 10] {
                    if quantized {
                        let (q, s) = quantize_mxfp4(&dl[idx]);
                        layer_11.push(q);
                        qs_owned.push(s);
                    } else {
                        layer_11.push(dl[idx].clone());
                    }
                }
                lw_owned.extend(layer_11);
            }
            for arr in &lw_owned {
                lw_ptrs.push(arr.as_raw_ptr());
            }
            for arr in &qs_owned {
                qs_ptrs.push(arr.as_raw_ptr());
            }

            let mode_ptr = if quantized {
                c"mxfp4".as_ptr()
            } else {
                ptr::null()
            };
            let (gs, bits) = if quantized { (32, 4) } else { (0, 0) };
            let qs_arg = if quantized {
                qs_ptrs.as_ptr()
            } else {
                ptr::null()
            };
            let emb_s_arg = emb_s.as_ref().map_or(ptr::null_mut(), |a| a.as_raw_ptr());

            let plan = unsafe {
                sys::mlx_qwen3_fused_plan_create(
                    emb_w.as_raw_ptr(),
                    emb_s_arg,
                    ptr::null_mut(),
                    lw_ptrs.as_ptr(),
                    qs_arg,
                    ptr::null(),
                    gs,
                    bits,
                    mode_ptr,
                    num_layers,
                    final_norm.as_raw_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    true,
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    intermediate_size,
                    rope_theta,
                    norm_eps,
                )
            };
            assert!(
                !plan.is_null(),
                "plan create failed (quantized={quantized})"
            );

            // Step 1 (prefill, seq_len=4) + Step 2 & 3 (decode, seq_len=1)
            let steps: [(&[i32], i64); 3] = [(&[1, 7, 13, 29], 4), (&[42], 1), (&[5], 1)];
            let mut ref_k: Vec<Option<MxArray>> = vec![None; num_layers as usize];
            let mut ref_v: Vec<Option<MxArray>> = vec![None; num_layers as usize];
            let mut ref_idx = 0i32;

            let mut fused_k: Vec<Option<MxArray>> = vec![None; num_layers as usize];
            let mut fused_v: Vec<Option<MxArray>> = vec![None; num_layers as usize];
            let mut fused_idx = 0i32;

            for (step_i, (toks, seq_len)) in steps.iter().enumerate() {
                let ids = MxArray::from_int32(toks, &[1, *seq_len]).unwrap();
                let rope_off = MxArray::from_int32(&[ref_idx], &[1]).unwrap();

                // Reference: mlx_qwen3_forward_step
                let ref_k_ptrs: Vec<*mut sys::mlx_array> = ref_k
                    .iter()
                    .map(|x| x.as_ref().map_or(ptr::null_mut(), |a| a.as_raw_ptr()))
                    .collect();
                let ref_v_ptrs: Vec<*mut sys::mlx_array> = ref_v
                    .iter()
                    .map(|x| x.as_ref().map_or(ptr::null_mut(), |a| a.as_raw_ptr()))
                    .collect();
                let mut ref_logits_ptr = ptr::null_mut();
                let mut ref_out_k = vec![ptr::null_mut(); num_layers as usize];
                let mut ref_out_v = vec![ptr::null_mut(); num_layers as usize];
                let mut ref_next_idx = 0i32;
                unsafe {
                    sys::mlx_qwen3_forward_step(
                        ids.as_raw_ptr(),
                        emb_w.as_raw_ptr(),
                        lw_ptrs.as_ptr(),
                        qs_arg,
                        ptr::null(),
                        emb_s_arg,
                        ptr::null_mut(),
                        gs,
                        bits,
                        mode_ptr,
                        num_layers,
                        final_norm.as_raw_ptr(),
                        ptr::null_mut(),
                        true,
                        hidden_size,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        rope_theta,
                        norm_eps,
                        ref_k_ptrs.as_ptr(),
                        ref_v_ptrs.as_ptr(),
                        ref_idx,
                        rope_off.as_raw_ptr(),
                        ptr::null_mut(),
                        &mut ref_logits_ptr,
                        ref_out_k.as_mut_ptr(),
                        ref_out_v.as_mut_ptr(),
                        &mut ref_next_idx,
                    );
                }
                let ref_logits = MxArray::from_handle(ref_logits_ptr, "ref:logits").unwrap();
                for i in 0..num_layers as usize {
                    ref_k[i] = Some(MxArray::from_handle(ref_out_k[i], "ref:k").unwrap());
                    ref_v[i] = Some(MxArray::from_handle(ref_out_v[i], "ref:v").unwrap());
                }
                ref_idx = ref_next_idx;

                // Fused: mlx_qwen3_fused_decode_step (last_token_only = true on prefill, kv_buffers_exclusive = true)
                let fk_ptrs: Vec<*mut sys::mlx_array> = fused_k
                    .iter()
                    .map(|x| x.as_ref().map_or(ptr::null_mut(), |a| a.as_raw_ptr()))
                    .collect();
                let fv_ptrs: Vec<*mut sys::mlx_array> = fused_v
                    .iter()
                    .map(|x| x.as_ref().map_or(ptr::null_mut(), |a| a.as_raw_ptr()))
                    .collect();
                let mut f_hidden_ptr = ptr::null_mut();
                let mut f_logits_ptr = ptr::null_mut();
                let mut f_out_k = vec![ptr::null_mut(); num_layers as usize];
                let mut f_out_v = vec![ptr::null_mut(); num_layers as usize];
                let mut f_next_idx = 0i32;
                let ok = unsafe {
                    sys::mlx_qwen3_fused_decode_step(
                        plan,
                        ids.as_raw_ptr(),
                        ptr::null_mut(),
                        fk_ptrs.as_ptr(),
                        fv_ptrs.as_ptr(),
                        fused_idx,
                        rope_off.as_raw_ptr(),
                        ptr::null_mut(),
                        /*last_token_only=*/ true,
                        /*kv_buffers_exclusive=*/ true,
                        /*min_kv_capacity=*/ 0,
                        &mut f_hidden_ptr,
                        &mut f_logits_ptr,
                        f_out_k.as_mut_ptr(),
                        f_out_v.as_mut_ptr(),
                        &mut f_next_idx,
                    )
                };
                assert!(
                    ok,
                    "fused decode step failed at step {step_i} quantized={quantized}"
                );
                let f_hidden = MxArray::from_handle(f_hidden_ptr, "fused:hidden").unwrap();
                let f_logits = MxArray::from_handle(f_logits_ptr, "fused:logits").unwrap();
                assert_eq!(
                    f_hidden.shape().unwrap().as_ref(),
                    &[1, 1, hidden_size as i64]
                );
                assert_eq!(
                    f_logits.shape().unwrap().as_ref(),
                    &[1, 1, vocab_size as i64]
                );
                for i in 0..num_layers as usize {
                    fused_k[i] = Some(MxArray::from_handle(f_out_k[i], "fused:k").unwrap());
                    fused_v[i] = Some(MxArray::from_handle(f_out_v[i], "fused:v").unwrap());
                }
                fused_idx = f_next_idx;
                assert_eq!(fused_idx, ref_idx);

                let ref_last = ref_logits
                    .slice_axis(1, *seq_len - 1, *seq_len)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let got_last = f_logits.to_float32_vec().unwrap();
                assert_eq!(ref_last.len(), got_last.len());
                let max_diff = ref_last
                    .iter()
                    .zip(&got_last)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = if quantized { 0.06 } else { 0.04 };
                assert!(
                    max_diff <= tol,
                    "qwen3 fused parity failed quantized={quantized} step={step_i}: max_diff={max_diff} > {tol}"
                );
            }

            // Also test input_embeds path (used by TTS Talker) on dense plan.
            if !quantized {
                let ids = MxArray::from_int32(&[1, 7, 13, 29], &[1, 4]).unwrap();
                let embeds = emb_w.take(&ids, 0).unwrap();
                let rope_off = MxArray::from_int32(&[0], &[1]).unwrap();
                let mut h_ptr = ptr::null_mut();
                let mut l_ptr = ptr::null_mut();
                let mut ok_k = vec![ptr::null_mut(); num_layers as usize];
                let mut ok_v = vec![ptr::null_mut(); num_layers as usize];
                let mut next_idx = 0i32;
                let ok = unsafe {
                    sys::mlx_qwen3_fused_decode_step(
                        plan,
                        ptr::null_mut(),
                        embeds.as_raw_ptr(),
                        ptr::null(),
                        ptr::null(),
                        0,
                        rope_off.as_raw_ptr(),
                        ptr::null_mut(),
                        /*last_token_only=*/ false,
                        /*kv_buffers_exclusive=*/ true,
                        /*min_kv_capacity=*/ 0,
                        &mut h_ptr,
                        &mut l_ptr,
                        ok_k.as_mut_ptr(),
                        ok_v.as_mut_ptr(),
                        &mut next_idx,
                    )
                };
                assert!(ok);
                let h = MxArray::from_handle(h_ptr, "embeds:h").unwrap();
                let l = MxArray::from_handle(l_ptr, "embeds:l").unwrap();
                assert_eq!(h.shape().unwrap().as_ref(), &[1, 4, hidden_size as i64]);
                assert_eq!(l.shape().unwrap().as_ref(), &[1, 4, vocab_size as i64]);
                assert_eq!(next_idx, 4);
                for i in 0..num_layers as usize {
                    let _ = MxArray::from_handle(ok_k[i], "embeds:k").unwrap();
                    let _ = MxArray::from_handle(ok_v[i], "embeds:v").unwrap();
                }
            }

            unsafe { sys::mlx_qwen3_fused_plan_destroy(plan) };
        }
    }
}
