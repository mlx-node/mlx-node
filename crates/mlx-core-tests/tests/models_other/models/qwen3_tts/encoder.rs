use mlx_core::{
    array::{DType, MxArray},
    models::qwen3_tts::encoder::{elu, elu_eager, validate_audio_length},
};

mod tests {
    use super::*;

    #[test]
    fn qwen3_tts_reference_context_uses_resampled_encoder_rows() {
        let limit = 960 * 8000;
        assert!(validate_audio_length(limit, 24000, 24000, 960, 8000).is_ok());
        assert_eq!(
            validate_audio_length(limit + 1, 24000, 24000, 960, 8000)
                .unwrap_err()
                .status,
            napi::Status::InvalidArg
        );
        assert!(validate_audio_length(limit * 2 + 1, 48000, 24000, 960, 8000).is_ok());
        assert!(validate_audio_length(limit * 2 + 2, 48000, 24000, 960, 8000).is_err());
        assert!(validate_audio_length(usize::MAX, 1, u32::MAX, 960, 8000).is_err());
        assert!(validate_audio_length(1, 0, 24000, 960, 8000).is_err());
    }

    #[test]
    fn qwen3_tts_compiled_elu_preserves_dtype_and_matches_eager() {
        let vals = [-8.0f32, -2.0, -0.5, -1e-4, 0.0, 1e-4, 0.5, 2.0, 10.0, 100.0];
        for dtype in [DType::Float32, DType::BFloat16] {
            let x = MxArray::from_float32(&vals, &[1, 2, 5])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let got = elu(&x).unwrap();
            let want = elu_eager(&x).unwrap();
            assert_eq!(got.dtype().unwrap(), dtype, "elu must preserve {dtype:?}");
            assert_eq!(
                got.astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap(),
                want.astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap(),
                "compiled elu mismatch for {dtype:?}"
            );
        }
    }
}
