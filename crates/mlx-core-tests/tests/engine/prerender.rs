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
            "<|end_of_text|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_image|>",
            "<|content_model_end_sampling|>",
            "<|content_thinking|>",
            "<|end_message|>",
            "<|content_tool_error|>",
            "<|content_xml|>",
            "<|begin_of_text|>",
            "<|content_invoke_tool_json|>",
            "<|unused_200054|>",
            "<|content_invoke_tool_text|>",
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
            PromptDialect::JinjaCountedOnPerfMetrics,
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
    fn counted_prompt_parts_are_opt_in_for_the_qwen4_dialect() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let messages = vec![msg("user", "hello world")];
        let prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::JinjaCountedOnPerfMetrics,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );
        let off = prerender_sync(
            &prerenderer,
            &messages,
            &ChatConfig::default(),
            TurnKind::Start,
        )
        .expect("prerender with perf metrics off");
        assert!(
            !off.has_prompt_parts_for_test(),
            "the Qwen4 dialect must not pay for prompt parts without /perf-metrics"
        );
        let on_config = ChatConfig {
            perf_metrics: Some(true),
            ..ChatConfig::default()
        };
        let on = prerender_sync(&prerenderer, &messages, &on_config, TurnKind::Start)
            .expect("prerender with perf metrics on");
        assert!(
            on.has_prompt_parts_for_test(),
            "the Qwen4 dialect must count prompt parts when /perf-metrics is on"
        );
        assert_eq!(off.full_tokens_for_test(), on.full_tokens_for_test());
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

    #[test]
    fn scoped_turn_history_freshness_isolates_unrelated_concurrent_sessions() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::JinjaBasic,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );

        let salt_a_cfg = ChatConfig {
            cache_salt: Some("lane-a".to_string()),
            ..ChatConfig::default()
        };
        let salt_b_cfg = ChatConfig {
            cache_salt: Some("lane-b".to_string()),
            ..ChatConfig::default()
        };
        let salt_a = mlx_core::engine::params::cache_salt(salt_a_cfg.cache_salt.as_deref());
        let salt_b = mlx_core::engine::params::cache_salt(salt_b_cfg.cache_salt.as_deref());
        assert_ne!(salt_a, salt_b);

        // 1. Different cache_salt: lane B finishing must NOT invalidate lane A's prerender.
        let msgs_a1 = vec![msg("user", "hello world")];
        let pre_a1 = prerender_sync(&prerenderer, &msgs_a1, &salt_a_cfg, TurnKind::Start)
            .expect("prerender lane A");
        let msgs_b1 = vec![msg("user", "next world")];
        let prompt_b1 = tok
            .apply_chat_template_with_config(&msgs_b1, true, &salt_b_cfg, SESSION_PRESERVE_THINKING)
            .expect("render lane B");
        let reply_tokens = tok.encode_sync("reply", Some(false)).expect("encode reply");
        let gen_before = turn_history_generation_for_test(&tok);
        tok.record_turn_token_history(salt_b, &prompt_b1, &reply_tokens, "stop", 2, &[], false);
        assert_ne!(
            turn_history_generation_for_test(&tok),
            gen_before,
            "recording lane B advances global history_gen"
        );
        assert!(
            pre_a1.is_fresh_for_test(&tok, salt_a),
            "lane B recording on a different cache_salt must NOT invalidate lane A's prerender"
        );
        assert!(
            !pre_a1.is_fresh_for_test(&tok, salt_b),
            "mismatched cache_salt must be rejected"
        );

        // 2. Same cache_salt (default 0) with shared system prompt, different user messages:
        //    lane B finishing must NOT invalidate lane A's prerender.
        let shared_cfg = ChatConfig::default();
        let shared_salt = mlx_core::engine::params::cache_salt(shared_cfg.cache_salt.as_deref());
        let shared_sys = || {
            msg(
                "system",
                "hello world hello world hello world hello world hello world hello world",
            )
        };
        let shared_a_t1 = vec![shared_sys(), msg("user", "hello")];
        let shared_a_t2 = vec![
            shared_sys(),
            msg("user", "hello"),
            msg("assistant", "reply"),
            msg("user", "next"),
        ];
        let shared_b_t1 = vec![shared_sys(), msg("user", "world")];

        let pre_shared_a2 =
            prerender_sync(&prerenderer, &shared_a_t2, &shared_cfg, TurnKind::Start)
                .expect("prerender shared lane A turn 2");
        let prompt_shared_b1 = tok
            .apply_chat_template_with_config(
                &shared_b_t1,
                true,
                &shared_cfg,
                SESSION_PRESERVE_THINKING,
            )
            .expect("render shared lane B turn 1");
        tok.record_turn_token_history(
            shared_salt,
            &prompt_shared_b1,
            &reply_tokens,
            "stop",
            2,
            &[],
            false,
        );
        assert!(
            pre_shared_a2.is_fresh_for_test(&tok, shared_salt),
            "unrelated conversation on same cache_salt must NOT invalidate lane A's prerender"
        );

        // 3. Matching session on same cache_salt: lane A turn 1 completing MUST
        //    invalidate lane A turn 2's prerender so turn 2 re-renders and splices turn 1.
        let prompt_shared_a1 = tok
            .apply_chat_template_with_config(
                &shared_a_t1,
                true,
                &shared_cfg,
                SESSION_PRESERVE_THINKING,
            )
            .expect("render shared lane A turn 1");
        tok.record_turn_token_history(
            shared_salt,
            &prompt_shared_a1,
            &reply_tokens,
            "stop",
            2,
            &[],
            false,
        );
        assert!(
            !pre_shared_a2.is_fresh_for_test(&tok, shared_salt),
            "matching conversation completing on same cache_salt MUST invalidate stale prerender"
        );

        // 4. Clearing TurnTokenHistory invalidates all prerenders regardless of salt.
        assert!(pre_a1.is_fresh_for_test(&tok, salt_a));
        tok.clear_turn_token_history();
        assert!(
            !pre_a1.is_fresh_for_test(&tok, salt_a),
            "clear_turn_token_history must invalidate every prerender"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test (Round 3 Finding 3): when salt A's insertion evicts salt B's
    /// history entry under the shared `TurnTokenHistory` byte budget, salt B's
    /// eviction generation MUST advance so any prerender taken for salt B before
    /// the eviction is marked NOT fresh (while unaffected salt C remains fresh).
    #[test]
    fn cross_salt_history_eviction_invalidates_evicted_salt_prerender() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::JinjaBasic,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );

        let salt_a_cfg = ChatConfig {
            cache_salt: Some("evict-salt-a".to_string()),
            ..ChatConfig::default()
        };
        let salt_b_cfg = ChatConfig {
            cache_salt: Some("evict-salt-b".to_string()),
            ..ChatConfig::default()
        };
        let salt_c_cfg = ChatConfig {
            cache_salt: Some("evict-salt-c".to_string()),
            ..ChatConfig::default()
        };
        let salt_a = mlx_core::engine::params::cache_salt(salt_a_cfg.cache_salt.as_deref());
        let salt_b = mlx_core::engine::params::cache_salt(salt_b_cfg.cache_salt.as_deref());
        let salt_c = mlx_core::engine::params::cache_salt(salt_c_cfg.cache_salt.as_deref());
        assert_ne!(salt_a, salt_b);
        assert_ne!(salt_b, salt_c);
        assert_ne!(salt_a, salt_c);

        let reply_tokens = tok.encode_sync("reply", Some(false)).expect("encode reply");

        // 1. Record turn 1 for salt B so salt B holds a live JinjaTurnEntry.
        let msgs_b1 = vec![msg("user", "hello world hello world")];
        let prompt_b1 = tok
            .apply_chat_template_with_config(&msgs_b1, true, &salt_b_cfg, SESSION_PRESERVE_THINKING)
            .expect("render salt B turn 1");
        tok.record_turn_token_history(salt_b, &prompt_b1, &reply_tokens, "stop", 2, &[], false);
        assert_eq!(tok.jinja_entries_len_for_test(), 1);

        // 2. Prerender turn 2 for salt B (which sees salt B's turn-1 entry) and
        //    turn 1 for salt C (which has no stored entry to be evicted).
        let msgs_b2 = vec![
            msg("user", "hello world hello world"),
            msg("assistant", "reply"),
            msg("user", "next"),
        ];
        let pre_b2 = prerender_sync(&prerenderer, &msgs_b2, &salt_b_cfg, TurnKind::Start)
            .expect("prerender salt B turn 2");
        let msgs_c1 = vec![msg("user", "world")];
        let pre_c1 = prerender_sync(&prerenderer, &msgs_c1, &salt_c_cfg, TurnKind::Start)
            .expect("prerender salt C turn 1");
        assert!(pre_b2.is_fresh_for_test(&tok, salt_b));
        assert!(pre_c1.is_fresh_for_test(&tok, salt_c));

        // 3. Force a tight shared history byte budget large enough for ONE entry
        //    (salt A's entry) so recording salt A evicts salt B's entry.
        let msgs_a1 = vec![msg("user", "next world next world")];
        let prompt_a1 = tok
            .apply_chat_template_with_config(&msgs_a1, true, &salt_a_cfg, SESSION_PRESERVE_THINKING)
            .expect("render salt A turn 1");
        // Estimate single-entry size (~text + tokens*4 + offsets*8 + clean_split),
        // keeping budget above one entry (~300 bytes) but well below two entries.
        let one_entry_budget = prompt_a1.len() * 14 + 256;
        tok.set_max_history_bytes_for_test(Some(one_entry_budget));
        tok.record_turn_token_history(salt_a, &prompt_a1, &reply_tokens, "stop", 2, &[], false);
        assert_eq!(
            tok.jinja_entries_len_for_test(),
            1,
            "tight shared budget must have evicted salt B's entry when inserting salt A"
        );

        // 4. Salt B's prerender MUST now be invalidated (NOT fresh), while
        //    unaffected salt C remains fresh!
        assert!(
            !pre_b2.is_fresh_for_test(&tok, salt_b),
            "cross-salt eviction of salt B's entry MUST invalidate salt B's prerender"
        );
        assert!(
            pre_c1.is_fresh_for_test(&tok, salt_c),
            "unrelated salt C without evicted entries must remain fresh"
        );

        // 5. Also verify cross-salt Inkling2 eviction invalidates an Inkling2 prerender.
        tok.clear_turn_token_history();
        tok.set_max_history_bytes_for_test(None);
        let inkling_prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::Inkling2,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );
        let ink_b1 = tok
            .encode_sync("hello world hello world", Some(false))
            .expect("encode inkling B");
        tok.record_turn_token_history(salt_b, &ink_b1, &reply_tokens, "stop", 2, &[], true);
        let pre_ink_b2 =
            prerender_sync(&inkling_prerenderer, &msgs_b2, &salt_b_cfg, TurnKind::Start)
                .expect("prerender inkling salt B");
        assert!(pre_ink_b2.is_fresh_for_test(&tok, salt_b));

        // Re-apply a tight budget equal to salt A's Inkling2 entry size so
        // inserting salt A evicts salt B's Inkling2 entry under the shared budget.
        let ink_a1 = tok
            .encode_sync("next world next world next world next world", Some(false))
            .expect("encode inkling A");
        let ink_a_bytes = (ink_a1.len() + reply_tokens.len()) * std::mem::size_of::<u32>();
        tok.set_max_history_bytes_for_test(Some(ink_a_bytes));
        tok.record_turn_token_history(salt_a, &ink_a1, &reply_tokens, "stop", 2, &[], true);
        assert!(
            !pre_ink_b2.is_fresh_for_test(&tok, salt_b),
            "cross-salt eviction of salt B's Inkling2 entry MUST invalidate salt B's Inkling2 prerender"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prerender_invalidated_when_jinja_dedup_changes_first_gen_byte() {
        // Use a Fuse decoder so `decode(prompt) + decode(reply)` is invariant
        // to where `combined` is split, matching real BPE/ByteLevel tokenizers.
        let dir =
            std::env::temp_dir().join(format!("mlx_prerender_fuse_dedup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": { "type": "Fuse" },
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "user": 3,
                    "assistant": 4,
                    "hello": 5,
                    "world": 6,
                    "reply": 7,
                    "next": 8
                },
                "unk_token": "<unk>"
            }
        }"#;
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, tok_json).expect("write tokenizer.json");
        let cfg_json = serde_json::json!({ "chat_template": SIMPLE_TEMPLATE });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&cfg_json).unwrap(),
        )
        .expect("write tokenizer_config.json");
        let tok = Arc::new(Qwen3Tokenizer::from_file(&tok_path).expect("load fuse tokenizer"));
        let prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::JinjaBasic,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );
        let cfg = ChatConfig {
            cache_salt: Some("dedup-first-gen".to_string()),
            ..ChatConfig::default()
        };
        let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());

        // Construct two turns with identical concatenated (prompt + reply)
        // text and tokens, but different `first_gen_byte` boundaries.
        let full_prompt = tok
            .apply_chat_template_with_config(
                &[msg("user", "hello world reply")],
                true,
                &cfg,
                SESSION_PRESERVE_THINKING,
            )
            .expect("render full prompt");
        let reply_tail = tok.encode_sync("reply", Some(false)).expect("reply");
        let mut combined = full_prompt;
        combined.extend_from_slice(&reply_tail);
        assert!(combined.len() >= 6);
        // Split A right after "hello", Split B two tokens later (after "world").
        let split_a = 3;
        let split_b = 5;
        let (prompt_a_tokens, reply_a_tokens) = combined.split_at(split_a);
        let (prompt_b_tokens, reply_b_tokens) = combined.split_at(split_b);

        // 1. Insert entry A (smaller first_gen_byte).
        tok.record_turn_token_history(salt, prompt_a_tokens, reply_a_tokens, "stop", 2, &[], false);
        assert_eq!(tok.jinja_entries_len_for_test(), 1);

        // 2. Prerender a prompt whose common prefix with the stored entry ends
        //    between `split_a` and `split_b`.
        let msgs = vec![msg("user", "hello next")];
        let pre = prerender_sync(&prerenderer, &msgs, &cfg, TurnKind::Start)
            .expect("prerender between boundaries");
        assert!(pre.is_fresh_for_test(&tok, salt));

        // 3. Deduplicate-replace entry A with entry B (same salt/text/tokens,
        //    larger first_gen_byte). Entry A is gone so `pre` MUST be invalidated.
        tok.record_turn_token_history(salt, prompt_b_tokens, reply_b_tokens, "stop", 2, &[], false);
        assert_eq!(
            tok.jinja_entries_len_for_test(),
            1,
            "dedup must replace entry A in-place rather than inserting a second entry"
        );
        assert!(
            !pre.is_fresh_for_test(&tok, salt),
            "replacing a Jinja entry with a different first_gen_byte MUST invalidate queued prerenders"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
