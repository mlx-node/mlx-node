use mlx_core::array::MxArray;
use mlx_core::models::pp_doclayout_v3::encoder::{
    build_2d_sincos_position_embedding, upsample_bilinear_2x, upsample_nearest_2x,
};
use mlx_core::vision::cnn::{ConvBNAct, FrozenBatchNorm2d, NativeConv2d};

mod tests {
    use super::*;

    #[test]
    fn test_build_2d_sincos_position_embedding() {
        let pos = build_2d_sincos_position_embedding(4, 3, 256, 10000.0).unwrap();
        let shape: Vec<i64> = pos.shape().unwrap().as_ref().to_vec();
        // [1, H*W, embed_dim] = [1, 12, 256]
        assert_eq!(shape, vec![1, 12, 256]);

        // Values should be in [-1, 1] (sin/cos range)
        pos.eval();
        let data = pos.to_float32().unwrap();
        let data: Vec<f32> = data.to_vec();
        for &v in &data {
            assert!(
                (-1.0..=1.0).contains(&v),
                "Position embedding value {v} out of range [-1, 1]"
            );
        }
    }

    #[test]
    fn test_build_2d_sincos_position_embedding_rejects_bad_dim() {
        let result = build_2d_sincos_position_embedding(4, 3, 255, 10000.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_upsample_nearest_2x() {
        // Input: [1, 2, 2, 1]
        let input = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2, 1]).unwrap();

        let output = upsample_nearest_2x(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4, 4, 1]);

        output.eval();
        let data = output.to_float32().unwrap();
        let data: Vec<f32> = data.to_vec();
        // Expected: each pixel repeated in a 2x2 block
        // [1,1,2,2, 1,1,2,2, 3,3,4,4, 3,3,4,4]
        assert_eq!(
            data,
            vec![
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
            ]
        );
    }

    #[test]
    fn test_upsample_nearest_2x_multichannel() {
        // Input: [1, 2, 2, 2]
        let input =
            MxArray::from_float32(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0], &[1, 2, 2, 2])
                .unwrap();

        let output = upsample_nearest_2x(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4, 4, 2]);
    }

    #[test]
    fn test_upsample_bilinear_2x_shape() {
        // Input: [1, 3, 4, 2]
        let input = MxArray::from_float32(&[1.0; 3 * 4 * 2], &[1, 3, 4, 2]).unwrap();

        let output = upsample_bilinear_2x(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 6, 8, 2]);
    }

    #[test]
    fn test_upsample_bilinear_2x_values() {
        // Input: [1, 2, 2, 1] with values [[1, 2], [3, 4]]
        // Test that bilinear interpolation produces smooth output
        let input = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2, 1]).unwrap();

        let output = upsample_bilinear_2x(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4, 4, 1]);

        output.eval();
        let data: Vec<f32> = output.to_float32().unwrap().to_vec();

        // With align_corners=False and scale_factor=2:
        // Output pixel (oy, ox) maps to src = ((oy+0.5)/2 - 0.5, (ox+0.5)/2 - 0.5)
        //
        // oy=0: src_y = -0.25 -> y0=0,y1=0 (both clamped), wy=0.75 (irrelevant, same row)
        // oy=1: src_y =  0.25 -> y0=0,y1=1, wy=0.25
        // oy=2: src_y =  0.75 -> y0=0,y1=1, wy=0.75
        // oy=3: src_y =  1.25 -> y0=1,y1=1 (y1 clamped), wy=0.25 (irrelevant, same row)
        //
        // ox=0: src_x = -0.25 -> x0=0,x1=0, wx=0.75 (irrelevant)
        // ox=1: src_x =  0.25 -> x0=0,x1=1, wx=0.25
        // ox=2: src_x =  0.75 -> x0=0,x1=1, wx=0.75
        // ox=3: src_x =  1.25 -> x0=1,x1=1, wx=0.25 (irrelevant)
        //
        // Row 0 (src_y clamps to 0): input row = [1, 2]
        //   (0,0): 1.0*1.0 = 1.0
        //   (0,1): 0.75*1.0 + 0.25*2.0 = 1.25
        //   (0,2): 0.25*1.0 + 0.75*2.0 = 1.75
        //   (0,3): 1.0*2.0 = 2.0
        //
        // Row 1 (src_y=0.25): interp = 0.75*row0 + 0.25*row1
        //   row0=[1,2], row1=[3,4] -> h_interp = [1.5, 2.5]
        //   (1,0): 1.5
        //   (1,1): 0.75*1.5 + 0.25*2.5 = 1.75
        //   (1,2): 0.25*1.5 + 0.75*2.5 = 2.25
        //   (1,3): 2.5
        //
        // Row 2 (src_y=0.75): interp = 0.25*row0 + 0.75*row1
        //   -> h_interp = [2.5, 3.5]
        //   (2,0): 2.5
        //   (2,1): 0.75*2.5 + 0.25*3.5 = 2.75
        //   (2,2): 0.25*2.5 + 0.75*3.5 = 3.25
        //   (2,3): 3.5
        //
        // Row 3 (src_y clamps to 1): input row = [3, 4]
        //   (3,0): 3.0
        //   (3,1): 0.75*3.0 + 0.25*4.0 = 3.25
        //   (3,2): 0.25*3.0 + 0.75*4.0 = 3.75
        //   (3,3): 4.0
        let expected = vec![
            1.0, 1.25, 1.75, 2.0, 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3.0, 3.25, 3.75, 4.0,
        ];
        for (i, (&got, &exp)) in data.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "Mismatch at index {i}: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn test_upsample_bilinear_2x_uniform() {
        // A uniform input should produce uniform output
        let input = MxArray::from_float32(&[5.0; 3 * 3], &[1, 3, 3, 1]).unwrap();

        let output = upsample_bilinear_2x(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 6, 6, 1]);

        output.eval();
        let data: Vec<f32> = output.to_float32().unwrap().to_vec();
        for (i, &v) in data.iter().enumerate() {
            assert!(
                (v - 5.0).abs() < 1e-5,
                "Uniform input should give uniform output, but index {i} = {v}"
            );
        }
    }

    #[test]
    fn test_upsample_bilinear_2x_multichannel() {
        // Input: [1, 2, 2, 3] — multi-channel should work independently per channel
        let input = MxArray::from_float32(
            &[
                // pixel (0,0): channels [1, 10, 100]
                1.0, 10.0, 100.0, // pixel (0,1): channels [2, 20, 200]
                2.0, 20.0, 200.0, // pixel (1,0): channels [3, 30, 300]
                3.0, 30.0, 300.0, // pixel (1,1): channels [4, 40, 400]
                4.0, 40.0, 400.0,
            ],
            &[1, 2, 2, 3],
        )
        .unwrap();

        let output = upsample_bilinear_2x(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4, 4, 3]);

        output.eval();
        let data: Vec<f32> = output.to_float32().unwrap().to_vec();
        // Channel 1 should be 10x channel 0, channel 2 should be 100x channel 0
        // Check center pixel (1,1) which is a blend: channel 0 should be 1.75
        // (row 1: 0.75*[1,2] + 0.25*[3,4] = [1.5, 2.5], then col 1: 0.75*1.5 + 0.25*2.5 = 1.75)
        let ch0_11 = data[(4 + 1) * 3]; // row=1, col=1, ch=0
        let ch1_11 = data[(4 + 1) * 3 + 1]; // row=1, col=1, ch=1
        let ch2_11 = data[(4 + 1) * 3 + 2]; // row=1, col=1, ch=2
        assert!((ch0_11 - 1.75).abs() < 1e-5, "ch0 at (1,1) = {ch0_11}");
        assert!((ch1_11 - 17.5).abs() < 1e-4, "ch1 at (1,1) = {ch1_11}");
        assert!((ch2_11 - 175.0).abs() < 1e-3, "ch2 at (1,1) = {ch2_11}");
    }

    #[test]
    fn test_conv_norm_layer_shape() {
        // Create a simple 1x1 conv with identity BN
        let channels = 4;
        let weight = MxArray::from_float32(
            &vec![0.1; (channels * channels) as usize],
            &[channels as i64, 1, 1, channels as i64],
        )
        .unwrap();
        let bn_weight = MxArray::ones(&[channels as i64], None).unwrap();
        let bn_bias = MxArray::zeros(&[channels as i64], None).unwrap();
        let bn_mean = MxArray::zeros(&[channels as i64], None).unwrap();
        let bn_var = MxArray::ones(&[channels as i64], None).unwrap();

        let conv = NativeConv2d::new(&weight, None, (1, 1), (0, 0), (1, 1), 1);
        let norm = FrozenBatchNorm2d::new(&bn_weight, &bn_bias, &bn_mean, &bn_var, 1e-5);
        let layer = ConvBNAct::new(conv, norm, "relu", None);

        let input = MxArray::from_float32(
            &vec![1.0; (4 * 4 * channels) as usize],
            &[1, 4, 4, channels as i64],
        )
        .unwrap();

        let output = layer.forward(&input).unwrap();
        let shape: Vec<i64> = output.shape().unwrap().as_ref().to_vec();
        assert_eq!(shape, vec![1, 4, 4, channels as i64]);
    }
}
