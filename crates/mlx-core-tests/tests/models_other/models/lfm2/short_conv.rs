use mlx_core::array::MxArray;
use mlx_core::models::lfm2::short_conv::ShortConv;

mod tests {
    use super::*;

    fn assert_close(actual: &MxArray, expected: &MxArray, label: &str) {
        let actual_shape = actual.shape().unwrap();
        let expected_shape = expected.shape().unwrap();
        assert_eq!(actual_shape.as_ref(), expected_shape.as_ref(), "{label}");
        let actual = actual.to_float32().unwrap();
        let expected = expected.to_float32().unwrap();
        // MLX may select a different floating-point GEMM tile for M=2 than
        // for two M=1 calls. Use a scale-aware bound that is still far below
        // the deliberately distinct state rows, so a row mix-up fails while
        // harmless reduction-order noise does not depend on global test order.
        let max_excess = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs() - (5e-3 + 1e-3 * b.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max_excess <= 0.0,
            "{label} exceeded atol=5e-3, rtol=1e-3 by {max_excess}"
        );
    }

    #[test]
    fn explicit_batched_state_matches_independent_rows() {
        let conv = ShortConv::new(4, 3, false).unwrap();
        let x = MxArray::from_float32(&[0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8], &[2, 1, 4])
            .unwrap();
        let state = MxArray::from_float32(
            &[
                0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, -0.01, -0.02, -0.03, -0.04, -0.05,
                -0.06, -0.07, -0.08,
            ],
            &[2, 2, 4],
        )
        .unwrap();
        let (batched_output, batched_state) = conv.forward_with_state(&x, Some(&state)).unwrap();

        let mut outputs = Vec::new();
        let mut states = Vec::new();
        for row in 0..2 {
            let row_x = x.slice_axis(0, row, row + 1).unwrap();
            let row_state = state.slice_axis(0, row, row + 1).unwrap();
            let (output, next_state) = conv.forward_with_state(&row_x, Some(&row_state)).unwrap();
            outputs.push(output);
            states.push(next_state);
        }
        let serial_output = MxArray::concatenate_many(outputs.iter().collect(), Some(0)).unwrap();
        let serial_state = MxArray::concatenate_many(states.iter().collect(), Some(0)).unwrap();
        assert_close(&batched_output, &serial_output, "output");
        assert_close(&batched_state, &serial_state, "state");
    }
}
