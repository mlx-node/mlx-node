mod tests {
    use mlx_core::array::MxArray;
    use mlx_core::models::muse_glimmer::row_exact::forward_rows_independently;

    #[test]
    fn reconstructs_rows_in_scheduler_order() {
        let input =
            MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[2, 1, 2]).expect("row-exact input");
        let output = forward_rows_independently(&input, |row| row.mul_scalar(2.0))
            .expect("row-exact output");
        assert_eq!(output.shape().expect("shape").as_ref(), [2, 1, 2]);
        assert_eq!(
            output.to_float32().expect("values").as_ref(),
            [2.0, 4.0, 6.0, 8.0]
        );
    }
}
