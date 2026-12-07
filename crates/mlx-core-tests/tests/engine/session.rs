mod continuation_comparison_tests {
    use mlx_core::engine::backend::REASONING_CLOSE_TAG_DEFAULT as THINK_END;
    use mlx_core::engine::session::{
        StructuredReasoningBoundary, cached_structured_reasoning_matches,
        locate_structured_reasoning_boundaries, normalize_reasoning_boundaries,
        supports_secondary_gpu_streams_for_test,
    };

    /// Gemma4 closes its reasoning channel with this instead of `</think>`.
    const CHANNEL_END: &str = "<channel|>";

    #[test]
    fn reasoning_boundary_normalization_maps_back_to_the_exact_suffix() {
        let cached = "a</think>\n</think>\n\nbody for";
        let full = "a\n</think>\n\n</think>\n\nbody for the<|im_end|>\n";
        let (cached_normalized, _) = normalize_reasoning_boundaries(cached, &[0], true, THINK_END)
            .expect("cached boundary exists");
        let (full_normalized, full_boundaries) =
            normalize_reasoning_boundaries(full, &[0], true, THINK_END)
                .expect("full boundary exists");

        assert!(full_normalized.starts_with(&cached_normalized));
        let suffix_start = full_boundaries[cached_normalized.len()];
        assert_eq!(&full[suffix_start..], " the<|im_end|>\n");
    }

    #[test]
    fn reasoning_boundary_normalization_preserves_ordinary_whitespace() {
        let (single_space, _) = normalize_reasoning_boundaries("hello world", &[], true, THINK_END)
            .expect("no boundaries required");
        let (double_space, _) =
            normalize_reasoning_boundaries("hello  world", &[], true, THINK_END)
                .expect("no boundaries required");
        assert_ne!(single_space, double_space);
    }

    #[test]
    fn reasoning_boundary_normalization_preserves_literal_tags() {
        let text = "user: a </think> b\nassistant: thought \n</think>\n\nanswer";
        let (normalized, _) = normalize_reasoning_boundaries(text, &[1], true, THINK_END)
            .expect("assistant boundary exists");

        assert!(
            normalized.starts_with("user: a </think> b\n"),
            "the unselected literal user tag and its whitespace must remain exact"
        );
        assert!(normalized.ends_with("assistant: thought</think>answer"));
    }

    #[test]
    fn cached_prefix_may_end_before_a_proven_reasoning_boundary() {
        assert_eq!(
            normalize_reasoning_boundaries("assistant: partial thought", &[0], false, THINK_END)
                .map(|(text, _)| text),
            Some("assistant: partial thought".to_string())
        );
        assert!(
            normalize_reasoning_boundaries("assistant: partial thought", &[0], true, THINK_END)
                .is_none(),
            "a complete template render must contain every proven boundary"
        );
    }

    #[test]
    fn structured_reasoning_locator_rejects_unexplained_render_changes() {
        let replacements = vec![(
            "__SENTINEL__".to_string(),
            "private".to_string(),
            "answer".to_string(),
        )];
        assert_eq!(
            locate_structured_reasoning_boundaries(
                "user literal </think>\nassistant private\n</think>\nanswer",
                "user literal </think>\nassistant __SENTINEL__\n</think>\nanswer",
                &replacements,
                THINK_END,
            ),
            Some(vec![40])
        );
        assert_eq!(
            locate_structured_reasoning_boundaries(
                "user edited </think>\nassistant private\n</think>\nanswer",
                "user literal </think>\nassistant __SENTINEL__\n</think>\nanswer",
                &replacements,
                THINK_END,
            ),
            None,
            "any difference outside the structured reasoning substitution fails closed"
        );
    }

    #[test]
    fn cached_reasoning_identity_rejects_message_owned_boundary_whitespace_edits() {
        let cached = "assistant thought</think>\nanswer";
        let exact = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "thought".to_string(),
            content: "answer continues beyond the cached prefix".to_string(),
        };
        assert!(cached_structured_reasoning_matches(
            cached,
            &[exact],
            THINK_END
        ));

        let edited_reasoning = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "thought ".to_string(),
            content: "answer".to_string(),
        };
        assert!(!cached_structured_reasoning_matches(
            cached,
            &[edited_reasoning],
            THINK_END
        ));

        let edited_content = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "thought".to_string(),
            content: " answer".to_string(),
        };
        assert!(!cached_structured_reasoning_matches(
            cached,
            &[edited_content],
            THINK_END
        ));
    }

    /// Gemma4 commits `…is Paris.<channel|>Paris` while its template re-renders
    /// `…is Paris.\n<channel|>Paris`. A `</think>`-only normalizer cannot see
    /// that boundary, so the splice never forms and every reasoning turn ends
    /// the live session. The whole mechanism must therefore key on the family's
    /// own close tag.
    #[test]
    fn gemma4_channel_close_tag_normalizes_its_own_boundary() {
        let cached = "model\n<|channel>thought\nA thought.<channel|>Paris";
        let full = "model\n<|channel>thought\nA thought.\n<channel|>Paris<turn|>\nnext";

        assert!(
            normalize_reasoning_boundaries(cached, &[0], true, THINK_END).is_none(),
            "the `</think>` tag is absent from a Gemma4 render, so a proven boundary cannot resolve"
        );

        let (cached_normalized, _) =
            normalize_reasoning_boundaries(cached, &[0], true, CHANNEL_END)
                .expect("cached channel boundary exists");
        let (full_normalized, full_boundaries) =
            normalize_reasoning_boundaries(full, &[0], true, CHANNEL_END)
                .expect("full channel boundary exists");
        assert!(
            full_normalized.starts_with(&cached_normalized),
            "the template's extra newline before <channel|> must normalize away\n\
             cached: {cached_normalized:?}\nfull:   {full_normalized:?}",
        );
        let suffix_start = full_boundaries[cached_normalized.len()];
        assert_eq!(&full[suffix_start..], "<turn|>\nnext");
    }

    /// The provenance proof and the cached-identity check have to move to the
    /// family tag together: proving the boundary under one tag and normalizing
    /// under another would authorize a splice nothing verified.
    #[test]
    fn gemma4_channel_close_tag_proves_boundary_provenance() {
        let replacements = vec![(
            "__SENTINEL__".to_string(),
            "A thought.".to_string(),
            "Paris".to_string(),
        )];
        let original = "model\n<|channel>thought\nA thought.\n<channel|>Paris";
        let shadow = "model\n<|channel>thought\n__SENTINEL__\n<channel|>Paris";
        assert_eq!(
            locate_structured_reasoning_boundaries(original, shadow, &replacements, THINK_END),
            None,
            "no `</think>` exists in a Gemma4 render",
        );
        assert_eq!(
            locate_structured_reasoning_boundaries(original, shadow, &replacements, CHANNEL_END),
            Some(vec![
                original.find("<channel|>").expect("close tag present")
            ]),
        );

        let boundary = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "A thought.".to_string(),
            content: "Paris".to_string(),
        };
        assert!(cached_structured_reasoning_matches(
            "model\n<|channel>thought\nA thought.<channel|>Paris",
            &[boundary],
            CHANNEL_END
        ));
    }

    #[test]
    fn flat_session_open_token_honoring_reports_public_thinking_enabled_and_arms_zero_budget_tracker()
     {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use mlx_core::array::MxArray;
        use mlx_core::engine::backend::{
            ChatBackend, ChunkSink, DecodeStep, DefaultStreamEmitter, FinalizeArgs, ResetScope,
            SaveStateArgs, StreamEmitter, ThinkEndResolution, TurnSetup,
        };
        use mlx_core::engine::params::ThinkingPolicy;
        use mlx_core::engine::session::{session_start, session_start_stream};
        use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
        use mlx_core::stream::Stream;
        use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
        use napi::bindgen_prelude::Result;

        const VOCAB: usize = 16;
        const OPEN: u32 = 8;
        const CLOSE: u32 = 9;
        const ANSWER: u32 = 10;
        const EOS: u32 = 15;

        fn tiny_tokenizer() -> Arc<Qwen3Tokenizer> {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let json = r#"{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "t0": 0, "t1": 1, "t2": 2, "t3": 3,
                        "t4": 4, "t5": 5, "t6": 6, "t7": 7,
                        "<open>": 8, "<close>": 9, "ok": 10, "t11": 11,
                        "t12": 12, "t13": 13, "t14": 14, "<eos>": 15
                    },
                    "unk_token": "t0"
                }
            }"#;
            let dir = std::env::temp_dir().join(format!(
                "mlx-node-flat-session-think-tok-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed),
            ));
            std::fs::create_dir_all(&dir).expect("fixture dir");
            let path = dir.join("tokenizer.json");
            std::fs::write(&path, json).expect("fixture write");
            let tok = Qwen3Tokenizer::from_file(&path).expect("fixture tokenizer");
            let _ = std::fs::remove_dir_all(&dir);
            Arc::new(tok)
        }

        fn ranked_1d(first: u32, second: u32) -> MxArray {
            let mut v = vec![-100.0f32; VOCAB];
            v[first as usize] = 100.0;
            v[second as usize] = 50.0;
            MxArray::from_float32(&v, &[VOCAB as i64]).unwrap()
        }

        struct Sink {
            chunks: Mutex<Vec<ChatStreamChunk>>,
        }
        impl ChunkSink for Sink {
            fn send(&self, item: Result<ChatStreamChunk>) {
                if let Ok(chunk) = item {
                    self.chunks.lock().unwrap().push(chunk);
                }
            }
        }

        struct ScriptDecode {
            tokens: Vec<(u32, u32)>,
            cursor: usize,
            supports_pipeline: bool,
            lazy_forward_calls: Arc<AtomicUsize>,
        }
        impl DecodeStep for ScriptDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                let (first, second) = self
                    .tokens
                    .get(self.cursor)
                    .copied()
                    .unwrap_or((EOS, ANSWER));
                self.cursor += 1;
                Ok((ranked_1d(first, second), false))
            }
            fn supports_token_pipeline(&self) -> bool {
                self.supports_pipeline
            }
            fn forward_with_lazy_token(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.lazy_forward_calls.fetch_add(1, Ordering::Relaxed);
                self.forward(input_ids)
            }
            fn commit_lazy_token(&mut self, _token_id: u32) -> Result<()> {
                Ok(())
            }
            fn rollback_lazy_step(&mut self) -> Result<()> {
                Ok(())
            }
        }

        struct MockOpenTokenFlatArBackend {
            tok: Arc<Qwen3Tokenizer>,
            first_pair: (u32, u32),
            decode_pairs: Vec<(u32, u32)>,
            supports_pipeline: bool,
            lazy_forward_calls: Arc<AtomicUsize>,
            captured_generated: Arc<Mutex<Vec<u32>>>,
        }

        impl ChatBackend for MockOpenTokenFlatArBackend {
            type Decode<'a>
                = ScriptDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tok.clone())
            }
            fn family_name(&self) -> &'static str {
                "inkling2_flat_ar_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::OpenTokenHonoring
            }
            fn think_end_for_turn(
                &self,
                _config: &ChatConfig,
                _tok: &Qwen3Tokenizer,
            ) -> ThinkEndResolution {
                ThinkEndResolution::with_open_token(OPEN, Arc::from([CLOSE]))
            }
            fn render_prompt(
                &self,
                _tok: &Qwen3Tokenizer,
                _messages: &[ChatMessage],
                _config: &ChatConfig,
                _preserve_thinking: bool,
            ) -> Result<Vec<u32>> {
                Ok(vec![1, 2])
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                Ok(ranked_1d(self.first_pair.0, self.first_pair.1))
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(ScriptDecode {
                    tokens: self.decode_pairs.clone(),
                    cursor: 0,
                    supports_pipeline: self.supports_pipeline,
                    lazy_forward_calls: self.lazy_forward_calls.clone(),
                })
            }
            fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
                Box::new(DefaultStreamEmitter)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                *self.captured_generated.lock().unwrap() = args.generated_tokens.to_vec();
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                })
            }
        }

        let tok = tiny_tokenizer();
        let make_msg = || {
            vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }]
        };

        for (effort, expected_public, expect_zero_budget) in [
            (Some("none"), false, true),
            (Some("0"), false, true),
            (Some("0.0"), false, true),
            (Some("-0.0"), false, true),
            (Some("low"), true, false),
            (None, true, false),
        ] {
            for supports_pipeline in [false, true] {
                let cfg = ChatConfig {
                    max_new_tokens: Some(4),
                    temperature: Some(0.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                    max_consecutive_tokens: Some(0),
                    max_ngram_repeats: Some(0),
                    reasoning_effort: effort.map(str::to_string),
                    ..ChatConfig::default()
                };
                let lazy_forward_calls = Arc::new(AtomicUsize::new(0));
                let captured_generated = Arc::new(Mutex::new(Vec::new()));
                let mut backend = MockOpenTokenFlatArBackend {
                    tok: tok.clone(),
                    first_pair: if expect_zero_budget {
                        (OPEN, ANSWER)
                    } else {
                        (ANSWER, OPEN)
                    },
                    decode_pairs: if expect_zero_budget {
                        vec![(OPEN, ANSWER), (OPEN, EOS)]
                    } else {
                        vec![(ANSWER, OPEN), (EOS, OPEN)]
                    },
                    supports_pipeline,
                    lazy_forward_calls: lazy_forward_calls.clone(),
                    captured_generated: captured_generated.clone(),
                };
                let cancel = Arc::new(AtomicBool::new(false));

                // Sync flat AR session turn
                let res = session_start(&mut backend, make_msg(), cfg.clone(), &cancel)
                    .expect("flat AR sync turn");
                assert_eq!(
                    res.thinking_enabled, expected_public,
                    "flat AR sync thinking_enabled mismatch for effort={effort:?}"
                );
                let sync_generated = captured_generated.lock().unwrap().clone();
                assert_eq!(
                    sync_generated,
                    vec![ANSWER, ANSWER, EOS],
                    "flat AR sync tokens mismatch for effort={effort:?}, supports_pipeline={supports_pipeline}"
                );
                if expect_zero_budget {
                    assert!(!sync_generated.contains(&OPEN));
                    assert!(!sync_generated.contains(&CLOSE));
                    assert_eq!(res.reasoning_tokens, 0);
                    assert_eq!(res.reasoning_close.as_deref(), None);
                    assert_eq!(res.reasoning_cut_at, None);
                    assert_eq!(
                        lazy_forward_calls.load(Ordering::Relaxed),
                        0,
                        "zero-budget open-token suppression must disable lazy lookahead"
                    );
                }

                // Streaming flat AR session turn
                lazy_forward_calls.store(0, Ordering::Relaxed);
                let sink = Sink {
                    chunks: Mutex::new(Vec::new()),
                };
                session_start_stream(&mut backend, make_msg(), cfg, &sink, &cancel);
                let chunks = sink.chunks.lock().unwrap();
                let done = chunks.iter().find(|c| c.done).expect("terminal chunk");
                assert_eq!(
                    done.thinking_enabled,
                    Some(expected_public),
                    "flat AR streaming terminal thinking_enabled mismatch for effort={effort:?}"
                );
                let stream_generated = captured_generated.lock().unwrap().clone();
                assert_eq!(
                    stream_generated,
                    vec![ANSWER, ANSWER, EOS],
                    "flat AR stream tokens mismatch for effort={effort:?}, supports_pipeline={supports_pipeline}"
                );
                if expect_zero_budget {
                    assert!(!stream_generated.contains(&OPEN));
                    assert!(!stream_generated.contains(&CLOSE));
                    assert_eq!(done.reasoning_close.as_deref(), None);
                    assert_eq!(done.reasoning_cut_at, None);
                    assert_eq!(lazy_forward_calls.load(Ordering::Relaxed), 0);
                }
            }
        }

        // Explicit thinking_token_budget = Some(0) with default reasoning_effort:
        // opener ranked #1 on both prefill and decode must be masked on both
        // serial and pipelined steppers.
        for supports_pipeline in [false, true] {
            let cfg = ChatConfig {
                max_new_tokens: Some(4),
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
                max_consecutive_tokens: Some(0),
                max_ngram_repeats: Some(0),
                thinking_token_budget: Some(0),
                ..ChatConfig::default()
            };
            let lazy_forward_calls = Arc::new(AtomicUsize::new(0));
            let captured_generated = Arc::new(Mutex::new(Vec::new()));
            let mut backend = MockOpenTokenFlatArBackend {
                tok: tok.clone(),
                first_pair: (OPEN, ANSWER),
                decode_pairs: vec![(OPEN, ANSWER), (OPEN, EOS)],
                supports_pipeline,
                lazy_forward_calls: lazy_forward_calls.clone(),
                captured_generated: captured_generated.clone(),
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let res = session_start(&mut backend, make_msg(), cfg, &cancel)
                .expect("flat AR budget=0 sync turn");
            let generated = captured_generated.lock().unwrap().clone();
            assert_eq!(generated, vec![ANSWER, ANSWER, EOS]);
            assert!(!generated.contains(&OPEN));
            assert!(!generated.contains(&CLOSE));
            assert!(!res.thinking_enabled);
            assert_eq!(res.reasoning_tokens, 0);
            assert_eq!(res.reasoning_close, None);
            assert_eq!(res.reasoning_cut_at, None);
            assert_eq!(lazy_forward_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn chat_turn_core_samples_on_generation_stream_and_fails_closed_on_sync_error() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use mlx_core::array::MxArray;
        use mlx_core::engine::backend::{
            ChatBackend, DecodeStep, DefaultStreamEmitter, FinalizeArgs, ResetScope, SaveStateArgs,
            StreamEmitter, TurnSetup,
        };
        use mlx_core::engine::params::ThinkingPolicy;
        use mlx_core::engine::session::session_start;
        use mlx_core::engine::types::{ChatConfig, ChatResult};
        use mlx_core::stream::{Stream, StreamContext};
        use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
        use napi::bindgen_prelude::Result;

        const VOCAB: usize = 8;
        const EOS: u32 = 7;

        let stream_id = |s: Stream| (s.inner.index, s.inner.device_type);

        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "t0": 0, "t1": 1, "t2": 2, "t3": 3,
                    "t4": 4, "t5": 5, "t6": 6, "<eos>": 7
                },
                "unk_token": "t0"
            }
        }"#;
        let dir = std::env::temp_dir().join(format!(
            "mlx-node-flat-session-stream-tok-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).expect("fixture dir");
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json).expect("fixture write");
        let tok = Arc::new(Qwen3Tokenizer::from_file(&path).expect("fixture tokenizer"));
        let _ = std::fs::remove_dir_all(&dir);

        struct NoopDecode;
        impl DecodeStep for NoopDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                let mut v = vec![0.0f32; VOCAB];
                v[EOS as usize] = 10.0;
                Ok((MxArray::from_float32(&v, &[1, 1, VOCAB as i64])?, true))
            }
            fn eval_step(&mut self, next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {
                MxArray::async_eval_arrays(&[next_token]);
            }
        }

        struct StreamCheckBackend {
            tok: Arc<Qwen3Tokenizer>,
            prefill_observed: Arc<Mutex<Option<((i32, i32), (i32, i32))>>>,
            eval_caches_observed: Arc<Mutex<Option<(i32, i32)>>>,
            committed_tokens: Arc<Mutex<Vec<u32>>>,
            error_resets: Arc<Mutex<usize>>,
        }

        impl ChatBackend for StreamCheckBackend {
            type Decode<'a>
                = NoopDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tok.clone())
            }
            fn family_name(&self) -> &'static str {
                "stream_check_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::None
            }
            fn render_prompt(
                &self,
                _tok: &Qwen3Tokenizer,
                _messages: &[ChatMessage],
                _config: &ChatConfig,
                _preserve_thinking: bool,
            ) -> Result<Vec<u32>> {
                Ok(vec![1, 2])
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
                if scope == ResetScope::Command {
                    *self.error_resets.lock().unwrap() += 1;
                }
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                let dev = Stream::generation().device();
                let current = Stream::default(dev);
                *self.eval_caches_observed.lock().unwrap() =
                    Some((current.inner.index, current.inner.device_type));
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], stream: Stream) -> Result<MxArray> {
                let current = Stream::default(stream.device());
                *self.prefill_observed.lock().unwrap() = Some((
                    (current.inner.index, current.inner.device_type),
                    (stream.inner.index, stream.inner.device_type),
                ));
                let _ctx = StreamContext::new(stream);
                let mut v = vec![0.0f32; VOCAB];
                v[EOS as usize] = 10.0;
                MxArray::from_float32(&v, &[VOCAB as i64])?.add_scalar(1.0)
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(NoopDecode)
            }
            fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
                Box::new(DefaultStreamEmitter)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                *self.committed_tokens.lock().unwrap() = args.generated_tokens.to_vec();
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                })
            }
        }

        let generation_stream = Stream::generation();
        let before = stream_id(Stream::default(generation_stream.device()));
        if supports_secondary_gpu_streams_for_test() {
            assert_ne!(
                before,
                stream_id(generation_stream),
                "expected a distinct generation stream on secondary-stream backends"
            );
        }

        let prefill_observed = Arc::new(Mutex::new(None));
        let eval_caches_observed = Arc::new(Mutex::new(None));
        let committed_tokens = Arc::new(Mutex::new(Vec::new()));
        let error_resets = Arc::new(Mutex::new(0usize));
        let mut backend = StreamCheckBackend {
            tok,
            prefill_observed: prefill_observed.clone(),
            eval_caches_observed: eval_caches_observed.clone(),
            committed_tokens: committed_tokens.clone(),
            error_resets: error_resets.clone(),
        };
        let cfg = ChatConfig {
            max_new_tokens: Some(1),
            temperature: Some(0.0),
            ..ChatConfig::default()
        };
        let make_msg = || {
            vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }]
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let _ =
            session_start(&mut backend, make_msg(), cfg.clone(), &cancel).expect("session_start");

        let (seen_default, passed_stream) = prefill_observed
            .lock()
            .unwrap()
            .expect("prefill must have been invoked");
        assert_eq!(
            seen_default, before,
            "chat_turn_core must preserve the caller default stream when invoking backend.prefill"
        );
        assert_eq!(
            passed_stream,
            stream_id(generation_stream),
            "chat_turn_core must pass generation_stream to backend.prefill"
        );
        assert_eq!(
            eval_caches_observed.lock().unwrap().expect("eval_caches"),
            before,
            "chat_turn_core must restore default stream before backend.eval_caches"
        );
        assert_eq!(
            stream_id(Stream::default(generation_stream.device())),
            before,
            "chat_turn_core must restore default stream on return"
        );
        assert_eq!(
            *committed_tokens.lock().unwrap(),
            vec![EOS],
            "first-token sample on generation_stream must commit the argmax token (not 0)"
        );
        assert_eq!(*error_resets.lock().unwrap(), 0);

        // Fault-injection: simulate an already-signaled Metal command failure
        // that `array::wait()` missed and that surfaces at the checked
        // generation-stream sync. Must fail closed (Err + ResetScope::Command)
        // and still restore the default stream.
        let _guard = mlx_core::array::fail_native_call_at(
            "chat_turn_core: prefill first-token sync",
            "[METAL] Command buffer execution failed: injected",
        );
        let err = session_start(&mut backend, make_msg(), cfg, &cancel)
            .expect_err("failed first-token sync must fail closed");
        assert!(
            err.to_string().contains("prefill first-token sync"),
            "unexpected error: {err}"
        );
        assert_eq!(
            *error_resets.lock().unwrap(),
            1,
            "failed first-token sync must trigger ResetScope::Command"
        );
        assert_eq!(
            stream_id(Stream::default(generation_stream.device())),
            before,
            "chat_turn_core must restore default stream after error"
        );
    }
}
