use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use napi::bindgen_prelude::{Error, Result, Uint8Array};
use napi::threadsafe_function::ThreadsafeFunctionCallMode;
use serde_json::Value;

use mlx_core::engine::cache::IMAGE_CHANGE_RESTART_PREFIX;
use mlx_core::engine::progress::TurnProgress;
use mlx_core::engine::session::CHAT_SESSION_CANCELLED;
use mlx_core::engine::types::ChatStreamChunk;
use mlx_core::model_thread::stream_channel_with_progress;
use mlx_core::models::qianfan_ocr::config::QianfanOCRConfig;
use mlx_core::models::qianfan_ocr::model::{
    QianfanOCRModel, StreamSender, compute_prefix_match, ensure_qianfan_turn_not_cancelled,
    expand_qianfan_image_placeholders, parse_config_json, plan_qianfan_prefill,
    qianfan_session_state_is_live, qianfan_sync_turn_reply, reject_unsupported_audio,
    reject_unsupported_audio_in_messages, reusable_qianfan_patch_counts,
    send_stream_error_for_test,
};
use mlx_core::tokenizer::ChatMessage;

mod cancellation_tests {
    use super::*;

    #[test]
    fn qianfan_sync_cancel_check_uses_the_shared_exact_sentinel() {
        let live = AtomicBool::new(false);
        ensure_qianfan_turn_not_cancelled(&live).expect("live turn should pass");

        live.store(true, Ordering::Relaxed);
        let error =
            ensure_qianfan_turn_not_cancelled(&live).expect_err("cancelled turn should stop");
        assert_eq!(error.reason, CHAT_SESSION_CANCELLED);

        let error = qianfan_sync_turn_reply(Ok(()), &live)
            .expect_err("post-turn cancellation must discard a successful result");
        assert_eq!(error.reason, CHAT_SESSION_CANCELLED);
    }
}

mod stream_progress_tests {
    use super::*;

    fn chunk(text: &str, done: bool) -> ChatStreamChunk {
        ChatStreamChunk {
            text: text.to_string(),
            done,
            finish_reason: done.then(|| "stop".to_string()),
            tool_calls: None,
            thinking: None,
            thinking_enabled: None,
            num_tokens: None,
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: None,
            prompt_parts: None,
        }
    }

    fn sender() -> (
        Arc<TurnProgress>,
        StreamSender,
        tokio::sync::mpsc::Receiver<Result<ChatStreamChunk>>,
    ) {
        let progress = Arc::new(TurnProgress::new());
        let (tx, rx) = stream_channel_with_progress(8, Arc::clone(&progress));
        (progress, StreamSender(tx), rx)
    }

    #[test]
    fn stream_sender_reaches_decode_on_first_text_then_done_on_terminal() {
        let (progress, sender, _rx) = sender();
        sender.call(
            Ok(chunk("", false)),
            ThreadsafeFunctionCallMode::NonBlocking,
        );
        assert_eq!(progress.snapshot().phase, "queued");
        sender.call(
            Ok(chunk("a", false)),
            ThreadsafeFunctionCallMode::NonBlocking,
        );
        assert_eq!(progress.snapshot().phase, "decode");
        sender.call(
            Ok(chunk("a", true)),
            ThreadsafeFunctionCallMode::NonBlocking,
        );
        assert_eq!(progress.snapshot().phase, "done");
    }

    #[test]
    fn stream_sender_error_finishes_progress() {
        let (progress, sender, _rx) = sender();
        sender.call(
            Err(Error::from_reason("boom")),
            ThreadsafeFunctionCallMode::NonBlocking,
        );
        assert_eq!(progress.snapshot().phase, "done");
    }

    #[test]
    fn guard_stream_error_finishes_progress() {
        let progress = Arc::new(TurnProgress::new());
        let (tx, mut rx) = stream_channel_with_progress(8, Arc::clone(&progress));
        send_stream_error_for_test(&tx, "guard");
        assert_eq!(rx.try_recv().unwrap().err().unwrap().reason, "guard");
        assert_eq!(progress.snapshot().phase, "done");
    }
}

mod tests {
    use super::*;

    #[test]
    fn image_expansion_preserves_template_placement() {
        let expanded =
            expand_qianfan_image_placeholders(&[7, 90, 91, 8], &[90, 91], &[2], 3, 10, 11, 12)
                .unwrap();
        assert_eq!(expanded, vec![7, 10, 11, 11, 11, 11, 11, 11, 12, 8]);
    }

    #[test]
    fn image_expansion_rejects_template_image_count_mismatch() {
        let err =
            expand_qianfan_image_placeholders(&[7, 90, 91, 8], &[90, 91], &[1, 1], 2, 10, 11, 12)
                .expect_err("one marker cannot represent two images");
        assert!(err.reason.contains("emitted 1 image marker"));
    }

    #[test]
    fn image_expansion_preserves_multiple_manual_marker_order() {
        let expanded = expand_qianfan_image_placeholders(
            &[90, 91, 7, 90, 91],
            &[90, 91],
            &[1, 2],
            1,
            10,
            11,
            12,
        )
        .unwrap();
        assert_eq!(expanded, vec![10, 11, 12, 7, 10, 11, 11, 12]);
    }

    #[test]
    fn image_expansion_rejects_more_manual_markers_than_images() {
        let err =
            expand_qianfan_image_placeholders(&[90, 91, 7, 90, 91], &[90, 91], &[1], 2, 10, 11, 12)
                .expect_err("two markers cannot represent one image");
        assert!(
            err.reason
                .contains("more image markers than the 1 supplied image")
        );
    }

    #[test]
    fn session_state_requires_history_and_live_kv() {
        assert!(!qianfan_session_state_is_live(&[], 0, &[]));
        assert!(!qianfan_session_state_is_live(&[1], 0, &[0]));
        assert!(!qianfan_session_state_is_live(&[1], 1, &[]));
        assert!(!qianfan_session_state_is_live(&[1], 1, &[1, 0]));
        assert!(qianfan_session_state_is_live(&[1], 1, &[1, 1]));
    }

    #[test]
    fn patch_counts_reuse_requires_matching_image_identity_and_count() {
        let cached = [2, 4];
        assert_eq!(
            reusable_qianfan_patch_counts(2, Some(7), Some(7), Some(&cached)),
            Some(vec![2, 4])
        );
        assert_eq!(
            reusable_qianfan_patch_counts(2, Some(8), Some(7), Some(&cached)),
            None
        );
        assert_eq!(
            reusable_qianfan_patch_counts(1, Some(7), Some(7), Some(&cached)),
            None
        );
        assert_eq!(
            reusable_qianfan_patch_counts(0, None, Some(7), Some(&cached)),
            Some(Vec::new())
        );
    }

    #[test]
    fn warm_prefix_covering_images_skips_image_work() {
        let tokens = [10, 99, 99, 11, 20, 21];
        let cached = [10, 99, 99, 11, 20];
        let plan = plan_qianfan_prefill(&tokens, &cached, true, true, 99);
        assert_eq!(plan.prefix_len, cached.len());
        assert_eq!(plan.clamped_prefix, cached.len());
        assert!(!plan.suffix_requires_image_features);
    }

    #[test]
    fn image_work_is_required_on_prefix_or_image_identity_miss() {
        let tokens = [10, 99, 99, 11, 20];
        let prefix_before_image = plan_qianfan_prefill(&tokens, &[10], true, true, 99);
        assert_eq!(prefix_before_image.prefix_len, 1);
        assert!(prefix_before_image.suffix_requires_image_features);

        let changed_image = plan_qianfan_prefill(&tokens, &tokens, true, false, 99);
        assert_eq!(changed_image.prefix_len, 0);
        assert!(changed_image.suffix_requires_image_features);
    }

    #[test]
    fn test_config_defaults_work() {
        let config = QianfanOCRConfig::default();
        assert_eq!(config.model_type, "internvl_chat");
        assert_eq!(config.eos_token_id, 151645);
        assert_eq!(config.num_image_token(), 256);
    }

    #[test]
    fn test_model_construction_uninitialized() {
        let config = QianfanOCRConfig::default();
        let model = QianfanOCRModel::new(config);
        assert!(!model.is_initialized());
    }

    #[test]
    fn test_prefix_match_full() {
        let a = vec![1, 2, 3, 4, 5];
        let b = vec![1, 2, 3, 4, 5];
        assert_eq!(compute_prefix_match(&a, &b), 5);
    }

    #[test]
    fn test_prefix_match_partial() {
        let a = vec![1, 2, 3, 4, 5];
        let b = vec![1, 2, 3, 6, 7];
        assert_eq!(compute_prefix_match(&a, &b), 3);
    }

    #[test]
    fn test_prefix_match_none() {
        let a = vec![1, 2, 3];
        let b = vec![4, 5, 6];
        assert_eq!(compute_prefix_match(&a, &b), 0);
    }

    #[test]
    fn test_prefix_match_empty() {
        let a: Vec<u32> = vec![];
        let b: Vec<u32> = vec![1, 2, 3];
        assert_eq!(compute_prefix_match(&a, &b), 0);
        assert_eq!(compute_prefix_match(&b, &a), 0);
    }

    #[test]
    fn test_reject_unsupported_audio_none_is_noop() {
        // `None` audio (the only value the TS delta path ever ships) and an
        // explicitly empty audio vec are both complete no-ops so Qianfan's
        // text + image behaviour stays byte-identical.
        assert!(reject_unsupported_audio(None).is_ok());
        let empty: Vec<Uint8Array> = Vec::new();
        assert!(reject_unsupported_audio(Some(&empty)).is_ok());
    }

    #[test]
    fn test_reject_unsupported_audio_nonempty_rejects_with_prefix() {
        // A non-empty audio argument is rejected at the boundary with the
        // shared no-audio message. The error is prefixed so the TS
        // `ChatSession` layer treats it uniformly with the other families.
        let clips = vec![Uint8Array::new(vec![0u8, 1u8, 2u8])];
        let err = reject_unsupported_audio(Some(&clips)).expect_err("non-empty audio must reject");
        let msg = &err.reason;
        assert!(
            msg.starts_with(IMAGE_CHANGE_RESTART_PREFIX),
            "audio rejection must carry the restart prefix, got: {msg}"
        );
        assert!(
            msg.contains("no audio support"),
            "audio rejection must mention no audio support, got: {msg}"
        );
    }

    /// Build a minimal user `ChatMessage` with the given audio clips for the
    /// start-path guard tests. `audio: None` models the text/image path the
    /// TS layer normally ships.
    fn user_message_with_audio(audio: Option<Vec<Uint8Array>>) -> ChatMessage {
        ChatMessage {
            role: "user".to_string(),
            content: "describe this".to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio,
        }
    }

    #[test]
    fn test_reject_unsupported_audio_in_messages_none_is_noop() {
        // Messages with no audio and messages whose audio vec is empty are
        // both complete no-ops so Qianfan's text + image start path stays
        // byte-identical.
        let no_audio = vec![user_message_with_audio(None)];
        assert!(reject_unsupported_audio_in_messages(&no_audio).is_ok());

        let empty_audio = vec![user_message_with_audio(Some(Vec::new()))];
        assert!(reject_unsupported_audio_in_messages(&empty_audio).is_ok());

        assert!(reject_unsupported_audio_in_messages(&[]).is_ok());
    }

    #[test]
    fn test_reject_unsupported_audio_in_messages_nonempty_rejects_with_prefix() {
        // A message carrying a non-empty audio clip is rejected at the start
        // boundary with the shared no-audio message, prefixed so the TS
        // `ChatSession` layer treats it uniformly with the other families.
        let clips = vec![Uint8Array::new(vec![0u8, 1u8, 2u8])];
        let messages = vec![
            user_message_with_audio(None),
            user_message_with_audio(Some(clips)),
        ];
        let err = reject_unsupported_audio_in_messages(&messages)
            .expect_err("a message with non-empty audio must reject");
        let msg = &err.reason;
        assert!(
            msg.starts_with(IMAGE_CHANGE_RESTART_PREFIX),
            "audio rejection must carry the restart prefix, got: {msg}"
        );
        assert!(
            msg.contains("no audio support"),
            "audio rejection must mention no audio support, got: {msg}"
        );
    }

    #[test]
    fn test_parse_config_json_defaults() {
        let raw: Value = serde_json::from_str("{}").unwrap();
        let config = parse_config_json(&raw);
        assert_eq!(config.model_type, "internvl_chat");
        assert_eq!(config.vision_config.hidden_size, 1024);
        assert_eq!(config.llm_config.hidden_size, 2560);
        assert_eq!(config.eos_token_id, 151645);
    }

    #[test]
    fn test_parse_config_json_custom_values() {
        let json = r#"{
            "model_type": "test_model",
            "eos_token_id": 12345,
            "downsample_ratio": 0.25,
            "vision_config": {
                "hidden_size": 512,
                "num_hidden_layers": 12
            },
            "llm_config": {
                "hidden_size": 1024,
                "num_hidden_layers": 16,
                "vocab_size": 50000
            }
        }"#;
        let raw: Value = serde_json::from_str(json).unwrap();
        let config = parse_config_json(&raw);
        assert_eq!(config.model_type, "test_model");
        assert_eq!(config.eos_token_id, 12345);
        assert_eq!(config.downsample_ratio, 0.25);
        assert_eq!(config.vision_config.hidden_size, 512);
        assert_eq!(config.vision_config.num_hidden_layers, 12);
        assert_eq!(config.llm_config.hidden_size, 1024);
        assert_eq!(config.llm_config.num_hidden_layers, 16);
        assert_eq!(config.llm_config.vocab_size, 50000);
    }
}
