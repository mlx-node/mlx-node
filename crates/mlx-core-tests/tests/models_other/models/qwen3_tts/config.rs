use mlx_core::models::qwen3_tts::config::*;

mod tests {
    use super::*;
    #[test]
    fn qwen3_tts_configuration_rejects_incompatible_components() {
        // Qwen/Qwen3-TTS-12Hz-0.6B-Base @ 5d83992436eae1d760afd27aff78a71d676296fc.
        let model: ModelConfig = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/qwen3_tts/fixtures/base.json"
        )))
        .unwrap();
        let codec: CodecConfig = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/qwen3_tts/fixtures/codec.json"
        )))
        .unwrap();
        model.validate(&codec).unwrap();
        let mut invalid = codec.clone();
        invalid.encoder_valid_num_quantizers -= 1;
        assert!(model.validate(&invalid).is_err());
        invalid = codec.clone();
        invalid.encode_downsample_rate = 0;
        assert!(model.validate(&invalid).is_err());
        invalid = codec;
        invalid.decoder_config.transformer.sliding_window = Some(0);
        assert!(model.validate(&invalid).is_err());
    }
}
