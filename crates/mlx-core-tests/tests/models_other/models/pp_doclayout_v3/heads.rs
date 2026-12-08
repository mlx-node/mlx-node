use mlx_core::array::MxArray;
use mlx_core::models::pp_doclayout_v3::heads::{GlobalPointer, MLPPredictionHead};

mod tests {
    use super::*;

    #[test]
    fn test_mlp_prediction_head_shapes() {
        // bbox_embed: 256 → 256 → 4 (3 layers)
        let head = MLPPredictionHead::new(256, 256, 4, 3).unwrap();
        let input = MxArray::random_uniform(&[1, 300, 256], -1.0, 1.0, None).unwrap();
        let output = head.forward(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 300, 4]);
    }

    #[test]
    fn test_mlp_prediction_head_mask() {
        // mask_query_head: 256 → 256 → 32 (3 layers)
        let head = MLPPredictionHead::new(256, 256, 32, 3).unwrap();
        let input = MxArray::random_uniform(&[1, 300, 256], -1.0, 1.0, None).unwrap();
        let output = head.forward(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 300, 32]);
    }

    #[test]
    fn test_mlp_prediction_head_2_layers() {
        // query_pos_head: 4 → 512 → 256 (2 layers)
        let head = MLPPredictionHead::new(4, 512, 256, 2).unwrap();
        let input = MxArray::random_uniform(&[1, 300, 4], -1.0, 1.0, None).unwrap();
        let output = head.forward(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 300, 256]);
    }

    #[test]
    fn test_global_pointer_shapes() {
        let gp = GlobalPointer::new(256, 64).unwrap();
        let input = MxArray::random_uniform(&[1, 300, 256], -1.0, 1.0, None).unwrap();
        let output = gp.forward(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 300, 300]);
    }

    #[test]
    fn test_global_pointer_masking() {
        let gp = GlobalPointer::new(8, 4).unwrap();
        // Small example: batch=1, 4 queries, d_model=8
        let input = MxArray::random_uniform(&[1, 4, 8], -1.0, 1.0, None).unwrap();
        let output = gp.forward(&input).unwrap();
        output.eval();

        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4, 4]);

        // Check that lower triangle is masked to -1e4
        let data = output.to_float32().unwrap();
        let data: Vec<f32> = data.to_vec();

        // Lower triangle + diagonal should be -1e4
        // Position (0,0) = -1e4 (diagonal)
        assert!((data[0] - (-1e4)).abs() < 1.0);
        // Position (1,0) = -1e4 (below diagonal)
        assert!((data[4] - (-1e4)).abs() < 1.0);
        // Position (1,1) = -1e4 (diagonal)
        assert!((data[5] - (-1e4)).abs() < 1.0);

        // Position (0,1) should NOT be -1e4 (upper triangle)
        assert!((data[1] - (-1e4)).abs() > 1.0);
    }
}
