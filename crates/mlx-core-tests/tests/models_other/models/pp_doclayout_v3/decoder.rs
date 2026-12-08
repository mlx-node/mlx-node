use mlx_core::array::MxArray;
use mlx_core::models::pp_doclayout_v3::decoder::{
    DecoderLayer, MultiscaleDeformableAttention, SelfAttention, inverse_sigmoid,
    mask_to_box_coordinate,
};
use mlx_core::nn::activations::Activations;

mod tests {
    use super::*;

    #[test]
    fn test_inverse_sigmoid() {
        // inverse_sigmoid(0.5) should be ~0
        let x = MxArray::from_float32(&[0.5], &[1]).unwrap();
        let result = inverse_sigmoid(&x, 1e-5).unwrap();
        result.eval();
        let val = result.to_float32().unwrap();
        assert!((val[0]).abs() < 0.01);

        // inverse_sigmoid(sigmoid(2.0)) should be ~2.0
        let x = MxArray::from_float32(&[2.0], &[1]).unwrap();
        let sig = Activations::sigmoid(&x).unwrap();
        let inv = inverse_sigmoid(&sig, 1e-5).unwrap();
        inv.eval();
        let val = inv.to_float32().unwrap();
        assert!((val[0] - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_self_attention_shapes() {
        let attn = SelfAttention::new(64, 4).unwrap();
        let hidden = MxArray::random_uniform(&[1, 10, 64], -1.0, 1.0, None).unwrap();
        let pos = MxArray::random_uniform(&[1, 10, 64], -1.0, 1.0, None).unwrap();

        let output = attn.forward(&hidden, Some(&pos), None).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 10, 64]);
    }

    #[test]
    fn test_self_attention_no_position() {
        let attn = SelfAttention::new(64, 4).unwrap();
        let hidden = MxArray::random_uniform(&[2, 5, 64], -1.0, 1.0, None).unwrap();

        let output = attn.forward(&hidden, None, None).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![2, 5, 64]);
    }

    #[test]
    fn test_multiscale_deformable_attention_shapes() {
        let msda = MultiscaleDeformableAttention::new(64, 4, 2, 2).unwrap();

        let batch = 1i64;
        let num_queries = 10i64;
        let h1 = 4i64;
        let w1 = 4i64;
        let h2 = 2i64;
        let w2 = 2i64;
        let total_seq = h1 * w1 + h2 * w2;

        let hidden = MxArray::random_uniform(&[batch, num_queries, 64], -1.0, 1.0, None).unwrap();
        let encoder = MxArray::random_uniform(&[batch, total_seq, 64], -1.0, 1.0, None).unwrap();

        // Reference points: [B, Q, 1, 2] normalized
        let ref_points =
            MxArray::random_uniform(&[batch, num_queries, 1, 2], 0.1, 0.9, None).unwrap();

        let spatial_shapes =
            MxArray::from_float32(&[h1 as f32, w1 as f32, h2 as f32, w2 as f32], &[2, 2]).unwrap();
        let spatial_shapes_list = vec![(h1, w1), (h2, w2)];
        let level_start = MxArray::from_float32(&[0.0, (h1 * w1) as f32], &[2]).unwrap();

        let output = msda
            .forward(
                &hidden,
                &encoder,
                None,
                &ref_points,
                &spatial_shapes,
                &spatial_shapes_list,
                &level_start,
            )
            .unwrap();

        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![batch, num_queries, 64]);
    }

    #[test]
    fn test_decoder_layer_shapes() {
        let layer = DecoderLayer::new(64, 128, 4, 2, 2, 1e-5, "relu").unwrap();

        let batch = 1i64;
        let num_queries = 10i64;
        let h1 = 4i64;
        let w1 = 4i64;
        let h2 = 2i64;
        let w2 = 2i64;
        let total_seq = h1 * w1 + h2 * w2;

        let hidden = MxArray::random_uniform(&[batch, num_queries, 64], -1.0, 1.0, None).unwrap();
        let pos = MxArray::random_uniform(&[batch, num_queries, 64], -1.0, 1.0, None).unwrap();
        let encoder = MxArray::random_uniform(&[batch, total_seq, 64], -1.0, 1.0, None).unwrap();
        let ref_points =
            MxArray::random_uniform(&[batch, num_queries, 1, 2], 0.1, 0.9, None).unwrap();
        let spatial_shapes =
            MxArray::from_float32(&[h1 as f32, w1 as f32, h2 as f32, w2 as f32], &[2, 2]).unwrap();
        let spatial_shapes_list = vec![(h1, w1), (h2, w2)];
        let level_start = MxArray::from_float32(&[0.0, (h1 * w1) as f32], &[2]).unwrap();

        let output = layer
            .forward(
                &hidden,
                &pos,
                &encoder,
                &ref_points,
                &spatial_shapes,
                &spatial_shapes_list,
                &level_start,
                None,
            )
            .unwrap();

        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![batch, num_queries, 64]);
    }

    #[test]
    fn test_mask_to_box_coordinate() {
        // Create a simple 4x4 mask with a 2x2 region set to true
        // Region at rows 1-2, cols 1-2
        let mask_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, // row 0
            0.0, 1.0, 1.0, 0.0, // row 1
            0.0, 1.0, 1.0, 0.0, // row 2
            0.0, 0.0, 0.0, 0.0, // row 3
        ];
        let mask = MxArray::from_float32(&mask_data, &[1, 4, 4]).unwrap();

        let bbox = mask_to_box_coordinate(&mask).unwrap();
        bbox.eval();

        let shape: Vec<i64> = bbox.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4]);

        let data = bbox.to_float32().unwrap();
        let data: Vec<f32> = data.to_vec();

        // Expected: x_min=1, y_min=1, x_max=3, y_max=3 (exclusive)
        // Normalized by [4, 4, 4, 4]: [0.25, 0.25, 0.75, 0.75]
        // center_x = (0.25 + 0.75) / 2 = 0.5
        // center_y = (0.25 + 0.75) / 2 = 0.5
        // width = 0.75 - 0.25 = 0.5
        // height = 0.75 - 0.25 = 0.5
        assert!((data[0] - 0.5).abs() < 0.01, "cx: {}", data[0]);
        assert!((data[1] - 0.5).abs() < 0.01, "cy: {}", data[1]);
        assert!((data[2] - 0.5).abs() < 0.01, "w: {}", data[2]);
        assert!((data[3] - 0.5).abs() < 0.01, "h: {}", data[3]);
    }
}
