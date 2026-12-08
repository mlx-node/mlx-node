mod quantized_mlp_tests {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::gemma4::mlp::Gemma4MLPVariant;
    use mlx_core::models::quantized_linear::{DEFAULT_QUANT_MODE, QuantizedLinear};
    use mlx_core::nn::Activations;

    fn affine_q4(seed: u32) -> QuantizedLinear {
        let packed: Vec<u32> = (0..32 * 4)
            .map(|i| 0x7654_3210u32.rotate_left(((i as u32 + seed) % 8) * 4))
            .collect();
        let scales = vec![half::f16::from_f32(0.0625).to_bits(); 32];
        let biases = vec![half::f16::from_f32(-0.5).to_bits(); 32];
        QuantizedLinear::new(
            MxArray::from_uint32(&packed, &[32, 4]).unwrap(),
            MxArray::from_float16(&scales, &[32, 1]).unwrap(),
            Some(MxArray::from_float16(&biases, &[32, 1]).unwrap()),
            None,
            32,
            4,
            DEFAULT_QUANT_MODE.to_string(),
        )
    }

    fn values(array: &MxArray) -> Vec<f32> {
        array.eval();
        array.to_float32().unwrap().as_ref().to_vec()
    }

    #[test]
    fn separate_q4_projections_preserve_bfloat16() {
        let input_bits: Vec<u16> = (0..64)
            .map(|i| half::bf16::from_f32(((i % 13) as f32 - 6.0) / 8.0).to_bits())
            .collect();
        let input = MxArray::from_bfloat16(&input_bits, &[1, 2, 32]).unwrap();

        let mlp = Gemma4MLPVariant::Quantized {
            gate_proj: affine_q4(2),
            up_proj: affine_q4(7),
            down_proj: affine_q4(11),
        };
        let actual = mlp.forward(&input).unwrap();

        let gate = affine_q4(2).forward(&input).unwrap();
        let up = affine_q4(7).forward(&input).unwrap();
        let gated = Activations::gelu(&gate).unwrap().mul(&up).unwrap();
        let expected = affine_q4(11).forward(&gated).unwrap();

        assert_eq!(actual.dtype().unwrap(), DType::BFloat16);
        assert_eq!(actual.shape().unwrap().to_vec(), vec![1, 2, 32]);
        assert_eq!(values(&actual), values(&expected));
    }
}
