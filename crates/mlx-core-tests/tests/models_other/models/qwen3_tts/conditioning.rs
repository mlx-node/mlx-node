use mlx_core::models::qwen3_tts::{conditioning::*, config::ModelConfig, model::Options};

mod tests {
    use super::*;
    #[test]
    fn qwen3_tts_instruction_capabilities_fail_closed() {
        let mut config: ModelConfig = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/qwen3_tts/fixtures/base.json"
        )))
        .unwrap();
        for (variant, size, expected) in [
            ("base", "1b7", false),
            ("custom_voice", "0b6", false),
            ("custom_voice", "1b7", true),
            ("voice_design", "1b7", true),
            ("custom_voice", "unknown", false),
        ] {
            config.tts_model_type = variant.into();
            config.tts_model_size = Some(size.into());
            assert_eq!(Profile::resolve(&config).instruct, expected);
        }
        config.tts_model_size = None;
        assert!(!Profile::resolve(&config).instruct);
    }
    #[test]
    fn qwen3_tts_unknown_description_profile_is_not_loadable() {
        assert!(
            Profile {
                voice: VoiceMode::Description,
                instruct: false
            }
            .validate_model()
            .is_err()
        );
        assert!(
            Profile {
                voice: VoiceMode::Preset,
                instruct: false
            }
            .validate_model()
            .is_ok()
        );
        let profile = Profile {
            voice: VoiceMode::Reference,
            instruct: false,
        };
        let mut options = Options {
            prepared_voice_id: Some("owned".into()),
            ..Default::default()
        };
        profile.validate(&options).unwrap();
        options.instruct = Some("Calm.".into());
        assert!(profile.validate(&options).is_err());
        options.instruct = Some("  ".into());
        profile.validate(&options).unwrap();
    }
    #[test]
    fn qwen3_tts_description_survives_style_clear_and_rejects_mixed_voices() {
        let profile = Profile {
            voice: VoiceMode::Description,
            instruct: true,
        };
        let mut options = Options {
            voice_description: Some("A low voice.".into()),
            instruct: Some("Calm.".into()),
            ..Default::default()
        };
        assert_eq!(
            instruction(&options).as_deref(),
            Some("A low voice.\nCalm.")
        );
        profile.validate(&options).unwrap();
        options.instruct = Some("  ".into());
        assert_eq!(instruction(&options).as_deref(), Some("A low voice."));
        options.voice = Some("vivian".into());
        assert!(profile.validate(&options).is_err());
    }
}
