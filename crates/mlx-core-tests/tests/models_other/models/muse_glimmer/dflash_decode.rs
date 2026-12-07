mod tests {
    #[cfg(target_os = "macos")]
    use mlx_core::engine::backend::{ChatBackend, ResetScope, WholeTurnArgs};
    #[cfg(target_os = "macos")]
    use mlx_core::engine::plan::{
        DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
    };
    #[cfg(target_os = "macos")]
    use mlx_core::engine::types::ChatConfig;
    #[cfg(target_os = "macos")]
    use mlx_core::models::muse_glimmer::dflash_decode::PREFILL_CANCELLED_FOR_TEST as PREFILL_CANCELLED;
    use mlx_core::models::muse_glimmer::dflash_decode::reusable_dflash_prefix;
    #[cfg(target_os = "macos")]
    use mlx_core::stream::Stream;

    #[test]
    fn continuation_reuses_only_a_matching_retained_dflash_context() {
        assert_eq!(reusable_dflash_prefix(true, 14, 10, 0, Some(10)), 10);
        assert_eq!(reusable_dflash_prefix(true, 14, 10, 0, None), 0);
        assert_eq!(reusable_dflash_prefix(true, 14, 10, 0, Some(9)), 0);
        assert_eq!(reusable_dflash_prefix(false, 14, 0, 10, Some(10)), 10);
        assert_eq!(reusable_dflash_prefix(false, 14, 0, 10, Some(9)), 0);
    }

    /// A cancel raised before the prefill keeps the live session: no reset
    /// and no prefill chunk.
    #[cfg(target_os = "macos")]
    #[test]
    fn cancel_before_prefill_keeps_the_session_and_runs_no_chunk() {
        let Some(mut inner) =
            mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner(
                0xD1F5_0001,
            )
        else {
            return;
        };
        ChatBackend::reset_caches(&mut inner, ResetScope::PrefixMiss).expect("flat caches");
        ChatBackend::set_turn_cancel_flag(
            &mut inner,
            Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                true,
            ))),
        );

        let err = inner
            .dflash_prefill_for_test(&[1, 2, 3], 0, Stream::generation())
            .expect_err("a cancelled prefill must not run its first chunk");
        assert_eq!(err.reason, PREFILL_CANCELLED);
        assert!(inner.caches.iter().all(|cache| cache.get_offset() == 0));

        inner.cached_token_history = vec![9, 9, 9];
        let tokenizer = mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer();
        let config = ChatConfig {
            temperature: Some(0.0),
            max_new_tokens: Some(1),
            ..ChatConfig::default()
        };
        let params = ChatBackend::resolve_params(&inner, &config);
        let thinking = ChatBackend::thinking_setup(&inner, &config);
        let mut args = WholeTurnArgs {
            tokens: &[1, 2, 3],
            tokenizer: &tokenizer,
            eos_id: u32::MAX,
            config: &config,
            params: &params,
            thinking,
            plan: TurnPlan {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                use_paged_attention: false,
                decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
            },
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let err = match inner.dflash_chat_turn_for_test(&mut args) {
            Ok(_) => panic!("a turn cancelled before its prefill must not complete"),
            Err(e) => e,
        };
        assert_eq!(err.reason, PREFILL_CANCELLED);
        assert_eq!(inner.cached_token_history, [9, 9, 9], "no reset");
        assert!(inner.caches.iter().all(|cache| cache.get_offset() == 0));
    }
}
