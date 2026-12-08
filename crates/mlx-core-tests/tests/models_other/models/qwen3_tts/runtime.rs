mod cache_limit_tests {
    use mlx_core::models::qwen3_tts::runtime::parse_cache_limit;

    #[test]
    fn accepts_gib_and_zero_without_silently_clamping() {
        assert_eq!(parse_cache_limit(" 0.5 ").unwrap(), Some(1 << 29));
        assert_eq!(parse_cache_limit("1").unwrap(), Some(1 << 30));
        assert_eq!(parse_cache_limit("0").unwrap(), None);
        for invalid in ["", "1GB", "-1", "NaN", "inf", "1e100", "1e-30"] {
            assert!(parse_cache_limit(invalid).is_err(), "{invalid}");
        }
    }
}

mod lifecycle_tests {
    use mlx_core::models::qwen3_tts::check_cancelled;
    use mlx_core::models::qwen3_tts::runtime::{TtsNativeModel, VoiceSnapshot, VoiceSnapshotOwner};
    use std::sync::{Arc, atomic::AtomicBool};

    #[test]
    fn voice_snapshot_is_revoked_when_its_worker_state_unwinds() {
        let voices = VoiceSnapshot::default();
        voices.lock().unwrap().insert("prepared".into());
        let worker_voices = voices.clone();
        let result = std::panic::catch_unwind(move || {
            let _owner = VoiceSnapshotOwner::new_for_test(worker_voices);
            panic!("simulated worker failure");
        });
        assert!(result.is_err());
        assert!(voices.lock().unwrap().is_empty());
    }

    #[test]
    fn reference_preparation_cancellation_reaches_the_worker_flag() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let model = TtsNativeModel::new_with_active_prepare_for_test(cancelled.clone()).unwrap();
        model.cancel_voice_preparation();
        assert!(check_cancelled(&cancelled).is_err());
        assert!(model.is_busy_for_test());
    }

    #[test]
    fn qwen3_tts_model_drop_cancels_reference_preparation() {
        // No model or MLX arrays are needed to exercise the native owner lifecycle.
        let cancelled = Arc::new(AtomicBool::new(false));
        let model = TtsNativeModel::new_with_active_prepare_for_test(cancelled.clone()).unwrap();
        drop(model);
        assert!(check_cancelled(&cancelled).is_err());
    }
}
