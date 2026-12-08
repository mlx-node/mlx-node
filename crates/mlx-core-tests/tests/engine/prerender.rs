mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mlx_core::engine::backend::REASONING_CLOSE_TAG_DEFAULT;
    use mlx_core::engine::prerender::{
        PromptDialect, PromptPrerenderer, prerender_sync, turn_history_generation_for_test,
    };
    use mlx_core::engine::session::{SESSION_PRESERVE_THINKING, TurnKind};
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};

    fn test_tokenizer_with_template(template: &str) -> (Arc<Qwen3Tokenizer>, std::path::PathBuf) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mlx_prerender_tok_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");
        let vocab_tokens = [
            "<unk>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "user",
            "assistant",
            "system",
            "hello",
            "world",
            "reply",
            "next",
            "thought",
            "\n",
        ];
        let vocab = vocab_tokens
            .iter()
            .enumerate()
            .map(|(i, tok)| format!("{}: {i}", serde_json::to_string(tok).unwrap()))
            .collect::<Vec<_>>()
            .join(", ");
        let tok_json = format!(
            r#"{{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {{ "type": "Whitespace" }},
                "post_processor": null,
                "decoder": null,
                "model": {{
                    "type": "WordLevel",
                    "vocab": {{ {vocab} }},
                    "unk_token": "<unk>"
                }}
            }}"#
        );
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, tok_json).expect("write tokenizer.json");
        let cfg_json = serde_json::json!({
            "chat_template": template,
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&cfg_json).unwrap(),
        )
        .expect("write tokenizer_config.json");
        let tok = Arc::new(Qwen3Tokenizer::from_file(&tok_path).expect("load test tokenizer"));
        (tok, dir)
    }

    const SIMPLE_TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }
    }

    #[test]
    fn prerender_matches_inline_across_jinja_dialects_and_bumps_history_gen() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let messages = vec![msg("user", "hello world")];
        let config = ChatConfig::default();

        for dialect in [
            PromptDialect::JinjaBasic,
            PromptDialect::JinjaCounted,
            PromptDialect::JinjaBreakpointsCounted,
            PromptDialect::Gemma4,
            PromptDialect::K2Horizon,
        ] {
            let prerenderer = PromptPrerenderer::new(
                Arc::clone(&tok),
                dialect,
                true,
                REASONING_CLOSE_TAG_DEFAULT,
            );
            let pre = prerender_sync(&prerenderer, &messages, &config, TurnKind::Start)
                .expect("prerender dialect");
            assert!(
                !Qwen3Tokenizer::has_stashed_prompt_hash_for_test(),
                "prerender_sync must clear thread-local stashed prompt hash before returning"
            );
            let inline = tok
                .apply_chat_template_with_config(
                    &messages,
                    true,
                    &config,
                    SESSION_PRESERVE_THINKING,
                )
                .expect("inline render");
            assert_eq!(
                pre.full_tokens_for_test(),
                inline.as_slice(),
                "dialect {dialect:?} mismatch"
            );
            assert_eq!(
                pre.turn_history_gen_for_test(),
                turn_history_generation_for_test(&tok)
            );
        }

        // Clearing or mutating TurnTokenHistory bumps generation so stale
        // prerenders automatically fall back to inline rendering on admission.
        let gen_before = turn_history_generation_for_test(&tok);
        tok.clear_turn_token_history();
        assert_ne!(turn_history_generation_for_test(&tok), gen_before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prerender_continuation_precomputes_comparison_strings_and_boundaries() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let messages = vec![
            msg("user", "hello"),
            msg("assistant", "reply"),
            msg("user", "next"),
        ];
        let config = ChatConfig::default();
        let prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::JinjaBasic,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );
        let pre = prerender_sync(&prerenderer, &messages, &config, TurnKind::Continue)
            .expect("prerender continue");
        let (full_text, completed_comparison_text, full_comparison_text) = pre
            .continuation_texts_for_test()
            .expect("continuation prework should be populated");
        assert!(full_comparison_text.starts_with(completed_comparison_text));
        assert!(full_text.contains("next"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
