mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use mlx_core::array::{DType, MxArray, synchronize_and_clear_cache};
    use mlx_core::engine::backend::{ThinkEndResolution, ThinkingSetup};
    use mlx_core::engine::penalties::{ReasoningClose, ReasoningTracker};
    use mlx_core::engine::scheduler::{Scheduler, SchedulerAction, TurnState};
    use mlx_core::models::qwen3::Qwen3Config;
    use mlx_core::models::qwen3::model::{
        Qwen3Inner, QwenScheduledTurn, QwenSchedulerState, QwenStepExecutor,
        check_repetition_cutoff_for_test as check_repetition_cutoff,
        release_scheduler_cache_owner_for_test, scheduled_turn_failure_for_test,
        scheduled_turn_finish_reason_for_test, scheduled_turn_set_stream_response_for_test,
        scheduled_turn_vacated_stop_for_test, verify_cache_prefix_pure,
    };
    use mlx_core::transformer::paged_kv_cache_adapter::SeqId;
    use napi::bindgen_prelude::{Error, Result};

    #[test]
    fn test_repetition_cutoff_disabled() {
        // When all thresholds are 0, should never trigger
        assert_eq!(check_repetition_cutoff(&[1, 1, 1, 1, 1], 0, 0, 0), None);
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 1, 2, 1, 2], 0, 0, 0),
            None
        );
    }

    #[test]
    fn test_repetition_cutoff_consecutive_triggers() {
        // 5 consecutive tokens with max=5 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 1, 1, 1, 1], 5, 3, 64),
            Some("repetition")
        );

        // 6 consecutive tokens with max=5 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 1, 1, 1, 1, 1], 5, 3, 64),
            Some("repetition")
        );
    }

    #[test]
    fn test_repetition_cutoff_consecutive_no_trigger() {
        // 4 consecutive tokens with max=5 → no trigger
        assert_eq!(check_repetition_cutoff(&[1, 1, 1, 1], 5, 3, 64), None);

        // Varied tokens → no trigger
        assert_eq!(check_repetition_cutoff(&[1, 2, 3, 4, 5], 5, 3, 64), None);

        // Pattern broken at end → no trigger
        assert_eq!(check_repetition_cutoff(&[1, 1, 1, 1, 2], 5, 3, 64), None);
    }

    #[test]
    fn test_repetition_cutoff_ngram_triggers() {
        // 4 repetitions of 2-gram [1, 2] with max=4 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 1, 2, 1, 2], 16, 4, 64),
            Some("repetition")
        );

        // 3 repetitions of 3-gram [1, 2, 3] with max=3 → triggers
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 3, 1, 2, 3, 1, 2, 3], 16, 3, 64),
            Some("repetition")
        );
    }

    #[test]
    fn test_repetition_cutoff_ngram_no_trigger() {
        // Only 3 repetitions of 2-gram with max=4 → no trigger
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 1, 2], 16, 4, 64),
            None
        );

        // Pattern broken → no trigger
        assert_eq!(
            check_repetition_cutoff(&[1, 2, 1, 2, 3, 2, 1, 2], 16, 4, 64),
            None
        );
    }

    #[test]
    fn test_repetition_cutoff_short_sequences() {
        // Very short sequences should not trigger
        assert_eq!(check_repetition_cutoff(&[], 5, 4, 64), None);
        assert_eq!(check_repetition_cutoff(&[1], 5, 4, 64), None);
        assert_eq!(check_repetition_cutoff(&[1, 1], 5, 4, 64), None);
    }

    #[test]
    fn test_repetition_cutoff_default_thresholds() {
        // Test with new defaults (16 consecutive, 3 n-gram repeats, 64 max pattern size)

        // 16 consecutive → triggers
        let tokens: Vec<u32> = vec![1; 16];
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // 15 consecutive → now triggers via range detection (2-gram [1,1] repeats 7x >= 3)
        let tokens: Vec<u32> = vec![1; 15];
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // 5 non-repeating tokens → no trigger
        let tokens: Vec<u32> = vec![1, 2, 3, 4, 5];
        assert_eq!(check_repetition_cutoff(&tokens, 16, 3, 64), None);

        // 3 repetitions of 3-gram → triggers (with max_pattern_size=64)
        let tokens: Vec<u32> = (0..9).map(|i| (i % 3) as u32 + 1).collect(); // [1,2,3,1,2,3,1,2,3]
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );
    }

    #[test]
    fn test_repetition_cutoff_long_pattern() {
        // Simulate a long phrase-level repetition (50-token pattern repeated 3 times)
        let pattern: Vec<u32> = (0..50).map(|i| i as u32 + 100).collect();
        let mut tokens = Vec::new();
        for _ in 0..3 {
            tokens.extend_from_slice(&pattern);
        }
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // Only 2 repetitions with min_count=3 → no trigger
        let mut tokens2 = Vec::new();
        for _ in 0..2 {
            tokens2.extend_from_slice(&pattern);
        }
        assert_eq!(check_repetition_cutoff(&tokens2, 16, 3, 64), None);
    }

    // -------------------------------------------------------------
    // verify_cache_prefix invariant tests
    //
    // The prefix-match MUST return either `0` or the full cached
    // length — never an intermediate value. This invariant is what
    // keeps the reset-on-miss refactor safe: a non-zero return
    // always means "the new prompt strictly extends the cached
    // history" so caches can be reused as-is without any
    // mid-sequence rewind (Qwen3 Dense has no GDN state today, but
    // the same invariant future-proofs any recurrent sibling).
    // -------------------------------------------------------------

    #[test]
    fn test_verify_cache_prefix_disabled() {
        let cached = vec![1u32, 2, 3];
        // reuse_cache=false short-circuits to 0 regardless of input.
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 3, 4], &cached, true, false),
            0
        );
    }

    #[test]
    fn test_verify_cache_prefix_empty_cache() {
        // Empty cached history — cold start, must return 0 so caller
        // proceeds with a fresh prefill.
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &[], false, true), 0);
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &[], true, true), 0);
    }

    #[test]
    fn test_verify_cache_prefix_append_hit() {
        let cached = vec![1u32, 2, 3];
        // Append: new prompt strictly extends cached history.
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 3, 4, 5], &cached, true, true),
            3
        );
        // Exact-match (zero delta): still a "hit" — returns full
        // cached length. Caller is responsible for deciding whether
        // to re-run the last token for logits.
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &cached, true, true), 3);
    }

    #[test]
    fn test_verify_cache_prefix_divergence_miss() {
        let cached = vec![1u32, 2, 3];
        // Byte-divergent at position 2 — never return an
        // intermediate value (i.e., NOT 2), must return 0.
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 9, 4], &cached, true, true),
            0
        );
        // Completely different — 0.
        assert_eq!(verify_cache_prefix_pure(&[9, 9, 9], &cached, true, true), 0);
    }

    #[test]
    fn test_verify_cache_prefix_shorter_prompt() {
        let cached = vec![1u32, 2, 3, 4, 5];
        // Prompt shorter than cached history — impossible to be a
        // strict extension. Return 0.
        assert_eq!(verify_cache_prefix_pure(&[1, 2, 3], &cached, true, true), 0);
    }

    #[test]
    fn test_verify_cache_prefix_no_kv_caches() {
        let cached = vec![1u32, 2, 3];
        // `cached_token_history` set but KV handle vectors empty —
        // defensive guard. Must return 0 so caller falls into the
        // miss branch (reset + full prefill).
        assert_eq!(
            verify_cache_prefix_pure(&[1, 2, 3, 4], &cached, false, true),
            0
        );
    }

    #[test]
    fn test_verify_cache_prefix_never_intermediate() {
        // Exhaustive invariant: for every possible prompt up to some
        // length the return value is either 0 or cached.len() — never
        // anything else.
        let cached = vec![1u32, 2, 3, 4];
        let cached_len = cached.len();
        // Try many prompts: random prefixes, random extensions,
        // random divergences.
        let test_prompts: Vec<Vec<u32>> = vec![
            vec![],
            vec![1],
            vec![1, 2],
            vec![1, 2, 3],
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 4, 5],
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            vec![9, 2, 3, 4],    // diverges at 0
            vec![1, 9, 3, 4],    // diverges at 1
            vec![1, 2, 9, 4],    // diverges at 2
            vec![1, 2, 3, 9],    // diverges at 3
            vec![1, 2, 3, 9, 5], // diverges at 3 then extended
        ];
        for prompt in test_prompts {
            let result = verify_cache_prefix_pure(&prompt, &cached, true, true);
            assert!(
                result == 0 || result == cached_len,
                "verify_cache_prefix returned intermediate value {result} for prompt {prompt:?}"
            );
        }
    }

    #[test]
    fn test_repetition_cutoff_range_detection() {
        // Range detection: a 5-token pattern repeated 3 times should be caught
        // even when max_pattern_size is much larger
        let tokens = vec![10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        assert_eq!(
            check_repetition_cutoff(&tokens, 16, 3, 64),
            Some("repetition")
        );

        // Same pattern but only 2 repeats → no trigger
        let tokens2 = vec![10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        assert_eq!(check_repetition_cutoff(&tokens2, 16, 3, 64), None);
    }

    /// `use_block_paged_cache` MUST default to `None` (treated as false) when
    /// the JSON config does not set it — otherwise loading any pre-existing
    /// Qwen3 checkpoint would silently switch the storage backend.
    ///
    /// Pure-CPU; no MLX runtime needed.
    #[test]
    fn test_use_block_paged_cache_defaults_to_none_via_serde() {
        // Round-trip a Qwen3Config JSON that omits the new field. Serde
        // `#[serde(default)]` should populate it as `None`.
        let json = serde_json::json!({
            "vocab_size": 0,
            "hidden_size": 0,
            "num_layers": 1,
            "num_heads": 1,
            "num_kv_heads": 1,
            "intermediate_size": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
            "head_dim": 128,
            "use_qk_norm": true,
            "tie_word_embeddings": false,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "bos_token_id": 2,
        });
        let cfg: Qwen3Config = serde_json::from_value(json).expect("deserialize Qwen3Config");
        assert_eq!(
            cfg.use_block_paged_cache, None,
            "use_block_paged_cache must default to None on JSON without the key"
        );
        // After the default flip (parity-verified Qwen3 paged path):
        // unwrap_or(true) yields true when the JSON omits the key.
        // Explicit Some(false) still opts out.
        assert!(
            cfg.use_block_paged_cache.unwrap_or(true),
            "default unwrap_or(true) must yield true (paged on by default)"
        );
    }

    /// Tiny config compatible with the block-paged adapter's
    /// `PagedAttentionConfig::validate` constraints (head_size in the
    /// allowed set, etc.). Mirrors the `tiny_config` helpers in
    /// `utils/functional.rs` but with `head_dim = 32` so the LayerKVPool
    /// constructor accepts it.
    ///
    /// `use_block_paged` is `Option<bool>` so tests can distinguish the
    /// three states the production code now cares about:
    /// * `Some(true)`  — explicit opt-in, paged adapter must allocate.
    /// * `Some(false)` — explicit opt-out, paged adapter must NOT allocate.
    /// * `None`        — default-on under the new policy (`unwrap_or(true)`),
    ///   paged adapter must allocate on Metal hosts.
    fn paged_tiny_config(use_block_paged: Option<bool>) -> Qwen3Config {
        Qwen3Config {
            vocab_size: 100,
            hidden_size: 64, // 2 heads * 32 head_dim
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 128,
            head_dim: 32,
            use_qk_norm: true,
            tie_word_embeddings: false,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 0,
            paged_cache_memory_mb: Some(256), // smallest valid budget
            paged_block_size: Some(16),
            // The flag under test.
            use_block_paged_cache: use_block_paged,
            persist_paged_cache: None,
            attention_bias: None,
            rope_scaling: None,
            rope_parameters: None,
        }
    }

    fn cast_paged_inner_to_bf16(inner: &mut Qwen3Inner) {
        inner
            .cast_dense_weights_bf16_for_test()
            .expect("cast dense weights to BFloat16");
    }

    fn prime_paged_request(inner: &mut Qwen3Inner, seq_id: SeqId, prompt: &[u32]) -> Result<()> {
        {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("paged adapter missing"))?;
            adapter.begin_request(seq_id).map_err(Error::from_reason)?;
            let prefix = adapter
                .find_cached_prefix(prompt, &[], 0, false)
                .map_err(Error::from_reason)?;
            if prefix.cached_token_count != 0 {
                return Err(Error::from_reason(format!(
                    "synthetic request {seq_id} unexpectedly hit {} cached tokens",
                    prefix.cached_token_count
                )));
            }
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + 2)
                .map_err(Error::from_reason)?;
        }
        let positions = MxArray::from_int32(&[0], &[1])?;
        let _ = inner.run_paged_prefill_chunk(prompt, 0, inner.num_layers(), &positions)?;
        Ok(())
    }

    fn scheduled_thinking_budget_turn(
        inner: &mut Qwen3Inner,
        seq: u32,
        budget: Option<i32>,
        enabled: bool,
        max_new: i32,
    ) -> TurnState<QwenScheduledTurn> {
        let tokenizer = mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer();
        inner
            .make_scheduled_thinking_budget_turn_for_test(seq, budget, enabled, max_new, tokenizer)
            .expect("construct scheduled thinking budget turn")
    }

    fn assert_scheduled_thinking_budgets(ragged_step: bool) {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            assert!(!mlx_core::test_support::metal_required());
            return;
        }
        let mut inner = match Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if mlx_core::test_support::metal_device_absent(&error.reason) => return,
            Err(error) => panic!("construct scheduled thinking fixture: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        // Every unforced greedy sample is token 0. Token 1 can only come from
        // reasoning enforcement, so no random early close can hide an overshoot.
        inner
            .lm_head
            .as_dense_mut()
            .unwrap()
            .set_weight(&MxArray::zeros(&[100, 64], Some(DType::BFloat16)).unwrap())
            .unwrap();
        let cases = [
            (Some(0), true),
            (Some(1), true),
            (Some(2), true),
            (None, true),
            (Some(0), false),
        ];
        let mut scheduler = Scheduler::<_, (), ()>::new(cases.len(), 12).unwrap();
        for (index, &(budget, enabled)) in cases.iter().enumerate() {
            let turn =
                scheduled_thinking_budget_turn(&mut inner, index as u32 + 10, budget, enabled, 5);
            scheduler.enqueue_turn(turn).unwrap();
        }
        let mut completed = 0;
        for _ in 0..100 {
            let action = scheduler
                .drive_once(&mut QwenStepExecutor {
                    inner: &mut inner,
                    ragged_step,
                })
                .unwrap();
            if let SchedulerAction::Stepped {
                completed: turns, ..
            } = action
            {
                for turn in turns {
                    assert!(
                        scheduled_turn_failure_for_test(&turn).is_none(),
                        "{:?}",
                        scheduled_turn_failure_for_test(&turn)
                    );
                    let (budget, enabled) = cases[(turn.seq_id - 10) as usize];
                    // The end is [3, 1]; token 3 is never sampled either.
                    let mut expected = vec![0; 5];
                    if enabled && let Some(budget) = budget {
                        expected[budget as usize] = 3;
                        expected[budget as usize + 1] = 1;
                    }
                    assert_eq!(
                        turn.payload.generated_tokens, expected,
                        "ragged={ragged_step}, budget={budget:?}, thinking={enabled}"
                    );
                    assert_eq!(
                        turn.payload.reasoning_tracker.outcome().tokens,
                        if enabled {
                            budget.map_or(5, |budget| budget as u32 + 1)
                        } else {
                            0
                        }
                    );
                    let mut cached = turn.payload.prompt_tokens;
                    cached.extend_from_slice(&expected[..4]);
                    assert_eq!(
                        inner
                            .paged_adapter
                            .as_ref()
                            .unwrap()
                            .request_tokens_for(turn.seq_id)
                            .unwrap(),
                        cached,
                        "cache must contain the emitted close and exclude the final sample"
                    );
                    completed += 1;
                }
            }
            if completed == cases.len() {
                break;
            }
        }
        assert_eq!(completed, cases.len());
        assert!(
            scheduler.stats().max_batch_occupancy > 1,
            "requests must share scheduler steps"
        );
    }

    /// Two lanes of one batch think in a loop (every unforced greedy sample is
    /// token 0) after 509 thinking tokens of the same loop; one has the cycle
    /// guard. The guarded lane hits at 512 thinking tokens and ends thinking
    /// with `[3, 1]` 64 tokens later; the other lane's tokens are its solo run.
    #[test]
    fn a_scheduled_cycle_cut_leaves_the_other_lane_alone() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            assert!(!mlx_core::test_support::metal_required());
            return;
        }
        let mut inner = match Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if mlx_core::test_support::metal_device_absent(&error.reason) => return,
            Err(error) => panic!("construct scheduled cycle fixture: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        inner
            .lm_head
            .as_dense_mut()
            .unwrap()
            .set_weight(&MxArray::zeros(&[100, 64], Some(DType::BFloat16)).unwrap())
            .unwrap();
        const MAX_NEW: i32 = 72;
        let turn = |inner: &mut Qwen3Inner, seq: u32, guard: bool| {
            let mut turn = scheduled_thinking_budget_turn(inner, seq, None, true, MAX_NEW);
            let mut tracker = ReasoningTracker::from_setup(
                &ThinkingSetup {
                    enabled: true,
                    budget: None,
                    cycle_guard: guard,
                },
                &ThinkEndResolution {
                    think_end_id: Some(1),
                    think_end_str: None,
                    thinking_end: Arc::from([3u32, 1u32].as_slice()),
                    think_end_extra_ids: Vec::new(),
                    think_open_id: None,
                },
            );
            for _ in 0..509 {
                tracker.observe_token(0);
            }
            turn.payload.reasoning_tracker = tracker;
            turn
        };
        let run = |inner: &mut Qwen3Inner, turns: Vec<TurnState<QwenScheduledTurn>>| {
            let count = turns.len();
            let mut scheduler = Scheduler::<_, (), ()>::new(count, 12).unwrap();
            for turn in turns {
                scheduler.enqueue_turn(turn).unwrap();
            }
            let mut done = Vec::new();
            for _ in 0..400 {
                if let SchedulerAction::Stepped { completed, .. } = scheduler
                    .drive_once(&mut QwenStepExecutor {
                        inner: &mut *inner,
                        ragged_step: false,
                    })
                    .unwrap()
                {
                    done.extend(completed);
                }
                if done.len() == count {
                    break;
                }
            }
            assert_eq!(done.len(), count);
            done.sort_by_key(|turn| turn.seq_id);
            (done, scheduler.stats().max_batch_occupancy)
        };
        let guarded = turn(&mut inner, 20, true);
        let open = turn(&mut inner, 21, false);
        let (batch, occupancy) = run(&mut inner, vec![guarded, open]);
        assert!(occupancy > 1, "the two lanes must share steps");
        let solo = turn(&mut inner, 22, false);
        let (solo, _) = run(&mut inner, vec![solo]);

        for turn in batch.iter().chain(&solo) {
            assert!(
                scheduled_turn_failure_for_test(turn).is_none(),
                "{:?}",
                scheduled_turn_failure_for_test(turn)
            );
        }
        let mut expected = vec![0; MAX_NEW as usize];
        expected[67] = 3;
        expected[68] = 1;
        assert_eq!(batch[0].payload.generated_tokens, expected);
        let outcome = batch[0].payload.reasoning_tracker.outcome();
        assert_eq!(outcome.close, Some(ReasoningClose::Cycle));
        assert_eq!((outcome.cut_at, outcome.cycle_period), (Some(576), Some(1)));
        assert_eq!(
            batch[1].payload.generated_tokens,
            solo[0].payload.generated_tokens
        );
        assert_eq!(
            batch[1].payload.reasoning_tracker.outcome().close,
            Some(ReasoningClose::Open)
        );
    }

    #[test]
    fn scheduled_thinking_budgets_apply_before_prefill_and_decode_tokens() {
        assert_scheduled_thinking_budgets(false);
    }

    #[test]
    fn ragged_scheduled_thinking_budgets_apply_before_prefill_and_decode_tokens() {
        assert_scheduled_thinking_budgets(true);
    }

    /// Splash `Engine::stop` on a lane that is not decoding: a stop that
    /// reaches a ragged prefill row of a turn that already generated tokens
    /// (a replay after preemption) ends it as a completion, not as the
    /// cancelled error.
    ///
    /// Mutation: the ragged prefill row ignores the stop; the turn fails.
    #[test]
    fn a_stop_on_a_ragged_prefill_row_ends_as_a_completion() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            assert!(!mlx_core::test_support::metal_required());
            return;
        }
        let mut inner = match Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if mlx_core::test_support::metal_device_absent(&error.reason) => return,
            Err(error) => panic!("construct scheduled stop fixture: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        let (plumbing, _rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
        let mut turn = scheduled_thinking_budget_turn(&mut inner, 10, None, false, 5);
        scheduled_turn_set_stream_response_for_test(&mut turn, plumbing.stream_tx.clone());
        turn.payload.generated_tokens = vec![0, 0];
        turn.cancelled = Some(plumbing.cancelled.clone());
        let mut scheduler = Scheduler::<_, (), ()>::new(1, 12).unwrap();
        scheduler.enqueue_turn(turn).unwrap();
        let mut executor = QwenStepExecutor {
            inner: &mut inner,
            ragged_step: true,
        };
        let first = scheduler.drive_once(&mut executor).unwrap();
        assert!(matches!(
            first,
            SchedulerAction::Stepped { ref completed, .. } if completed.is_empty()
        ));
        plumbing.handle.stop();
        let SchedulerAction::Stepped { completed, .. } =
            scheduler.drive_once(&mut executor).unwrap()
        else {
            panic!("the stopped prefill row did not step");
        };
        let turn = completed
            .into_iter()
            .next()
            .expect("the stopped turn did not end");
        assert!(
            scheduled_turn_failure_for_test(&turn).is_none(),
            "{:?}",
            scheduled_turn_failure_for_test(&turn)
        );
        assert!(scheduled_turn_vacated_stop_for_test(&turn));
        assert_eq!(scheduled_turn_finish_reason_for_test(&turn), "cancelled");
    }

    /// Explicit opt-out (`Some(false)`) must NOT allocate the block-paged
    /// adapter. Pure path that only relies on the existing MLX runtime
    /// (matches the rest of the `models::qwen3` test suite).
    ///
    /// The previous "None means no adapter" assertion was removed when the
    /// default flipped from `unwrap_or(false)` to `unwrap_or(true)`. The
    /// opt-out path is the new "no adapter" guarantee.
    #[test]
    fn test_qwen3_inner_no_paged_adapter_when_flag_is_explicit_false() {
        let cfg = paged_tiny_config(Some(false));
        let inner = Qwen3Inner::new(cfg).expect("Qwen3Inner::new without paged adapter");
        assert!(
            inner.paged_adapter.is_none(),
            "paged_adapter must be None when use_block_paged_cache is Some(false)"
        );
    }

    #[test]
    fn scheduler_cache_owner_release_drops_sequence_and_history() {
        let inner = Qwen3Inner::new(paged_tiny_config(Some(false)))
            .expect("construct scheduler inner without paged allocation");
        let mut state = QwenSchedulerState::new(inner).expect("construct scheduler state");
        state.owner_sequences.insert("stateless-owner".into(), 41);
        state
            .owner_states
            .insert("stateless-owner".into(), vec![1, 2, 3]);

        release_scheduler_cache_owner_for_test(&mut state, "stateless-owner")
            .expect("release owner");

        assert!(!state.owner_sequences.contains_key("stateless-owner"));
        assert!(!state.owner_states.contains_key("stateless-owner"));
        // Idempotent disposal is required by ChatSession.dispose().
        release_scheduler_cache_owner_for_test(&mut state, "stateless-owner")
            .expect("release absent owner");
    }

    #[test]
    fn scheduler_cache_owner_release_frees_paged_row_but_preserves_prefix() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping owner-release paged test (paged backend unavailable)");
            return;
        }
        let mut inner = match Qwen3Inner::new(paged_tiny_config(Some(true))) {
            Ok(inner) => inner,
            Err(error) if error.reason.contains("No Metal device found") => {
                eprintln!("skipping owner-release paged test (no Metal device)");
                return;
            }
            Err(error) => panic!("construct paged scheduler inner: {error}"),
        };
        cast_paged_inner_to_bf16(&mut inner);
        let prompt = (2..=33).collect::<Vec<u32>>();
        prime_paged_request(&mut inner, 41, &prompt).expect("prime owner row");
        inner
            .paged_adapter
            .as_mut()
            .expect("paged adapter")
            .finalize_turn_keep_live(&[], 0)
            .expect("publish owner prefix");

        let mut state = QwenSchedulerState::new(inner).expect("construct scheduler state");
        state.owner_sequences.insert("stateless-owner".into(), 41);
        state
            .owner_states
            .insert("stateless-owner".into(), prompt.clone());
        assert!(
            state
                .inner
                .paged_adapter
                .as_ref()
                .expect("paged adapter")
                .block_table_for(41)
                .is_some()
        );

        release_scheduler_cache_owner_for_test(&mut state, "stateless-owner")
            .expect("release paged owner");
        let adapter = state.inner.paged_adapter.as_mut().expect("paged adapter");
        assert!(adapter.block_table_for(41).is_none());
        adapter.begin_request(42).expect("begin prefix probe");
        let hit = adapter
            .find_cached_prefix(&prompt, &[], 0, false)
            .expect("probe released prefix");
        assert_eq!(
            hit.cached_token_count, 32,
            "owner-private row must be freed without purging content-addressed prefix blocks"
        );
        adapter
            .release_request_for(42)
            .expect("release prefix probe");
    }

    /// Default-flag construction (`None`) must allocate the block-paged
    /// adapter under the new default-on policy (`unwrap_or(true)`).
    /// Allocates a `LayerKVPool`, so requires Metal — gracefully skips on
    /// no-Metal sandboxes by matching on the LayerKVPool error string.
    #[test]
    fn test_qwen3_inner_paged_adapter_when_flag_is_none_default_on_macos() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(None);
        match Qwen3Inner::new(cfg) {
            Ok(inner) => {
                assert!(
                    inner.paged_adapter.is_some(),
                    "paged_adapter must be Some when use_block_paged_cache is None \
                     (new default-on policy: unwrap_or(true))"
                );
            }
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping (no Metal device): {msg}");
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        }
    }

    /// Construction with `use_block_paged_cache: Some(true)` must populate
    /// `paged_adapter`. Allocates a `LayerKVPool`, so requires Metal — gracefully
    /// skips on no-Metal sandboxes by matching on the LayerKVPool error string
    /// (mirrors the pattern used in the `paged_kv_cache_adapter` test module).
    #[test]
    fn test_qwen3_inner_constructs_paged_adapter_when_flag_is_true() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        match Qwen3Inner::new(cfg) {
            Ok(inner) => {
                assert!(
                    inner.paged_adapter.is_some(),
                    "paged_adapter must be Some when use_block_paged_cache = Some(true)"
                );
            }
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping (no Metal device): {msg}");
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        }
    }

    /// When `paged_cache_memory_mb` is `None`, `Qwen3Inner::new` must defer
    /// `paged_adapter` construction until `size_paged_pool_after_weight_load`
    /// so dense checkpoint loading does not allocate a throwaway 2 GiB pool
    /// before weights materialize. An explicit `Some(256)` cap still builds
    /// the adapter immediately.
    #[test]
    fn test_qwen3_inner_defers_paged_adapter_when_memory_mb_is_none() {
        let mut deferred_cfg = paged_tiny_config(Some(true));
        deferred_cfg.paged_cache_memory_mb = None;
        let deferred = Qwen3Inner::new(deferred_cfg)
            .expect("Qwen3Inner::new must defer paged_adapter when paged_cache_memory_mb is None");
        assert!(
            deferred.paged_adapter.is_none(),
            "paged_adapter must be None when paged_cache_memory_mb is None"
        );

        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let explicit_cfg = paged_tiny_config(Some(true));
        assert_eq!(explicit_cfg.paged_cache_memory_mb, Some(256));
        match Qwen3Inner::new(explicit_cfg) {
            Ok(inner) => {
                assert!(
                    inner.paged_adapter.is_some(),
                    "paged_adapter must be Some when paged_cache_memory_mb is Some(256)"
                );
            }
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping explicit-cap check (no Metal device): {msg}");
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        }
    }

    /// Even when `paged_cache_memory_mb` is `None` (deferring pool allocation
    /// to `size_paged_pool_after_weight_load`), `Qwen3Inner::new` must still
    /// validate paged block geometry up front so invalid `paged_block_size`
    /// values (such as `0`) return an `Err` immediately instead of passing
    /// construction or panicking later in `div_ceil(0)`.
    #[test]
    fn test_qwen3_inner_rejects_invalid_paged_block_size_when_deferred() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        for bad_block_size in [0, 64] {
            let mut cfg = paged_tiny_config(Some(true));
            cfg.paged_cache_memory_mb = None;
            cfg.paged_block_size = Some(bad_block_size);
            let err = match Qwen3Inner::new(cfg) {
                Ok(_) => panic!(
                    "Qwen3Inner::new must reject paged_block_size={bad_block_size} even when deferred"
                ),
                Err(err) => err,
            };
            assert!(
                err.reason.contains("block_size"),
                "expected block_size error for paged_block_size={bad_block_size}, got: {}",
                err.reason
            );
        }
    }

    /// **Smoke test for `paged_turn_sync_core`**. Without real weights /
    /// tokenizer we cannot drive the full chat path, but we CAN drive the
    /// underlying `run_paged_prefill_chunk` + `run_paged_decode_step`
    /// helpers that the chat path delegates to. This validates the
    /// adapter lifecycle (reset → find_cached_prefix → allocate_suffix →
    /// record_tokens → forward_paged_adapter), the prefill SDPA path
    /// (no-cache branch), and the decode-loop control flow against a
    /// freshly-constructed Qwen3Inner with random-init weights.
    ///
    /// What we assert:
    /// * Prefill on a 4-token "prompt" produces logits with shape
    ///   `[vocab]` and finite values.
    /// * Two decode steps produce non-empty u32 token ids.
    /// * Adapter's `current_token_count()` matches the cumulative
    ///   prefill + decode tokens.
    /// * No panics during the lifecycle.
    ///
    /// What we do NOT assert: numerical equivalence to the flat path.
    /// Weights are random, so output values are arbitrary. Numerical
    /// validation is covered by an end-to-end test with loaded weights
    /// (gated on tokenizer + checkpoint loading).
    ///
    /// Skips on no-Metal hosts via the `Qwen3Inner::new` Metal-availability
    /// check (existing pattern from
    /// `test_qwen3_inner_constructs_paged_adapter_when_flag_is_true`).
    #[test]
    fn test_paged_turn_sync_core_smoke_via_helpers() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_paged_turn_sync_core_smoke_via_helpers (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        assert!(
            inner.paged_adapter.is_some(),
            "paged_tiny_config(Some(true)) must construct paged_adapter"
        );

        // The default `Embedding::new` / `Linear::new` random-init produces
        // Float32 weights. The block-paged adapter's pool was constructed
        // BFloat16 (Qwen3 production dtype), so the K/V the layers compute
        // would be Float32 and `update_keys_values` would (correctly) reject
        // them. Cast every weight to BFloat16 to match the production
        // configuration the chat path will see at inference time.
        cast_paged_inner_to_bf16(&mut inner);

        // Drive the adapter lifecycle the same way `paged_turn_sync_core`
        // does. seq_id is arbitrary (per-request scoping).
        let prompt: Vec<u32> = vec![10, 20, 30, 40];
        let max_decode: u32 = 2;

        {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .expect("paged_adapter constructed above");
            adapter
                .reset_for_new_request(0)
                .expect("reset_for_new_request");
            // First-turn cache miss → cached_prefix_len = 0.
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + max_decode)
                .expect("allocate_suffix_blocks");
        }

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();

        // Prefill the suffix == full prompt (cached_prefix_len = 0).
        let logits = match inner.run_paged_prefill_chunk(&prompt, 0, num_layers, &positions) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_paged_turn_sync_core_smoke_via_helpers: {msg}");
                    return;
                }
                panic!("unexpected run_paged_prefill_chunk failure: {msg}");
            }
        };
        // Logits shape: [vocab].
        assert_eq!(
            logits.ndim().expect("ndim"),
            1,
            "prefill logits must be 1-D"
        );
        assert_eq!(
            logits.shape_at(0).expect("shape_at(0)"),
            cfg.vocab_size as i64,
            "prefill logits must be [vocab]"
        );
        // Spot-check a few values are finite. `item_at_float32` reads after
        // an `eval`; the BF16 logits round-trip through cast on read.
        let logits_f32 = logits
            .astype(mlx_core::array::DType::Float32)
            .expect("astype f32");
        logits_f32.eval();
        let v0 = logits_f32.item_at_float32(0).expect("item_at_float32(0)");
        assert!(v0.is_finite(), "prefill logits[0] must be finite, got {v0}");

        // Adapter cursor should now equal prompt length.
        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(adapter.current_token_count(), prompt.len() as u32);
        }

        // Two decode steps with arbitrary token values (the random-weight
        // model would normally pick its own; we just verify the path works
        // for the supplied token ids).
        for (i, tok) in [50u32, 60u32].iter().enumerate() {
            let next_logits = match inner.run_paged_decode_step(*tok, num_layers, &positions) {
                Ok(l) => l,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!("skipping test_paged_turn_sync_core_smoke_via_helpers: {msg}");
                        return;
                    }
                    panic!("unexpected run_paged_decode_step failure on step {i}: {msg}");
                }
            };
            // Decode logits shape: [1, 1, vocab].
            assert_eq!(next_logits.ndim().expect("ndim"), 3);
            assert_eq!(
                next_logits.shape_at(2).expect("shape_at(2)"),
                cfg.vocab_size as i64
            );
            let next_f32 = next_logits
                .astype(mlx_core::array::DType::Float32)
                .expect("astype f32");
            next_f32.eval();
            let v = next_f32.item_at_float32(0).expect("item_at_float32(0)");
            assert!(
                v.is_finite(),
                "decode logits[0] step {i} must be finite, got {v}"
            );
        }

        // Cursor advanced by 2 decode tokens.
        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(
                adapter.current_token_count(),
                prompt.len() as u32 + 2,
                "adapter cursor must reflect 4 prefill + 2 decode tokens"
            );
        }

        // Cleanup mirrors the paged_turn_sync_core success path.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    #[test]
    fn uniform_batched_decode_matches_two_serial_request_rows() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let config = paged_tiny_config(Some(true));
        let mut batched = match Qwen3Inner::new(config.clone()) {
            Ok(inner) => inner,
            Err(error) if error.to_string().contains("No Metal device") => {
                eprintln!("skipping (no Metal device): {error}");
                return;
            }
            Err(error) => panic!("batched inner construction failed: {error}"),
        };
        cast_paged_inner_to_bf16(&mut batched);

        let mut serial = Qwen3Inner::new(config.clone()).expect("serial inner");
        serial
            .clone_dense_weights_from_for_test(&batched)
            .expect("clone dense weights");

        let requests = [
            (11, vec![10, 20, 30, 40]),
            (22, vec![7, 8, 9, 10, 11, 12, 13]),
        ];
        for (seq_id, prompt) in &requests {
            if let Err(error) = prime_paged_request(&mut batched, *seq_id, prompt) {
                let message = error.to_string();
                if message.contains("Metal GPU not available")
                    || message.contains("No Metal device")
                {
                    eprintln!("skipping uniform batched decode: {message}");
                    return;
                }
                panic!("batched request {seq_id} prime failed: {message}");
            }
            prime_paged_request(&mut serial, *seq_id, prompt)
                .unwrap_or_else(|error| panic!("serial request {seq_id} prime failed: {error}"));
        }

        let before = [
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(11),
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(22),
        ];
        assert!(
            batched
                .run_paged_decode_step_batched(&[(11, 50), (11, 60)])
                .is_err(),
            "duplicate rows must fail before advancing either request"
        );
        assert_eq!(
            [
                batched
                    .paged_adapter
                    .as_ref()
                    .expect("batched adapter")
                    .current_token_count_for(11),
                batched
                    .paged_adapter
                    .as_ref()
                    .expect("batched adapter")
                    .current_token_count_for(22),
            ],
            before
        );

        let batch_logits = batched
            .run_paged_decode_step_batched(&[(11, 50), (22, 60)])
            .expect("batched decode");
        assert_eq!(
            batch_logits.shape().expect("batch shape").as_ref(),
            [2, 1, config.vocab_size as i64]
        );

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let mut serial_rows = Vec::new();
        for (seq_id, token) in [(11, 50), (22, 60)] {
            serial
                .paged_adapter
                .as_mut()
                .expect("serial adapter")
                .activate_request(seq_id)
                .expect("activate serial row");
            serial_rows.push(
                serial
                    .run_paged_decode_step(token, serial.num_layers(), &positions)
                    .expect("serial decode row"),
            );
        }
        let serial_logits = MxArray::concatenate_many(serial_rows.iter().collect(), Some(0))
            .expect("concatenate serial logits");
        let batch_tokens = batch_logits
            .argmax(-1, Some(false))
            .expect("batch argmax")
            .to_uint32()
            .expect("batch tokens")
            .to_vec();
        let serial_tokens = serial_logits
            .argmax(-1, Some(false))
            .expect("serial argmax")
            .to_uint32()
            .expect("serial tokens")
            .to_vec();
        assert_eq!(batch_tokens, serial_tokens, "batched token rows diverged");
        assert_eq!(
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(11),
            Some(5)
        );
        assert_eq!(
            batched
                .paged_adapter
                .as_ref()
                .expect("batched adapter")
                .current_token_count_for(22),
            Some(8)
        );

        batched
            .paged_adapter
            .as_mut()
            .expect("batched adapter")
            .release_all_requests()
            .expect("release batched rows");
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .release_all_requests()
            .expect("release serial rows");
    }

    fn assert_mixed_step_logits_parity(label: &str, reference: &MxArray, candidate: &MxArray) {
        let shape = reference.shape().expect("serial logits shape");
        assert_eq!(
            candidate.shape().expect("ragged logits shape").as_ref(),
            shape.as_ref()
        );
        let vocab_size = shape[2] as usize;
        let reference =
            logits_to_f32_vec(&reference.reshape(&[-1]).expect("flatten serial logits"));
        let candidate =
            logits_to_f32_vec(&candidate.reshape(&[-1]).expect("flatten ragged logits"));
        for (row, (reference, candidate)) in reference
            .chunks_exact(vocab_size)
            .zip(candidate.chunks_exact(vocab_size))
            .enumerate()
        {
            let label = format!("{label} row {row}");
            assert_logits_parity(&label, reference, candidate);

            // Keep the pinned fixture clear of near-ties: its exact token
            // checks must survive any rounding allowed by the logit budget.
            let scale = mlx_core::test_support::max_abs(reference);
            let tolerance = mlx_core::test_support::bf16_scaled_tolerance(scale, 3.0, 5e-3);
            let (_, first, second) = top_two(reference);
            assert!(
                first - second > 2.0 * tolerance,
                "{label}: pinned fixture has an ambiguous argmax: gap={} <= {}",
                first - second,
                2.0 * tolerance
            );
        }
    }

    #[test]
    fn ragged_mixed_prefill_and_decode_matches_serial_row_tokens() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // Unseeded BF16 weights can put the leading logits within one grid
        // step, so the ragged attention and serial SDPA paths can legitimately
        // pick different tokens. Pin a fixture with well-separated winners;
        // assert_mixed_step_logits_parity checks every logit and that margin.
        unsafe { mlx_sys::mlx_seed(0) };
        let config = paged_tiny_config(Some(true));
        let mut ragged = match Qwen3Inner::new(config.clone()) {
            Ok(inner) => inner,
            Err(error) if error.to_string().contains("No Metal device") => {
                eprintln!("skipping (no Metal device): {error}");
                return;
            }
            Err(error) => panic!("ragged inner construction failed: {error}"),
        };
        cast_paged_inner_to_bf16(&mut ragged);
        let mut serial = Qwen3Inner::new(config.clone()).expect("serial inner");
        serial
            .clone_dense_weights_from_for_test(&ragged)
            .expect("clone dense weights");

        let decode_prompt = vec![10, 20, 30, 40];
        for inner in [&mut ragged, &mut serial] {
            if let Err(error) = prime_paged_request(inner, 11, &decode_prompt) {
                let message = error.to_string();
                if message.contains("Metal GPU not available")
                    || message.contains("No Metal device")
                {
                    eprintln!("skipping ragged mixed step: {message}");
                    return;
                }
                panic!("decode request prime failed: {message}");
            }
            let adapter = inner.paged_adapter.as_mut().expect("paged adapter");
            adapter.begin_request(22).expect("begin prefill row");
            adapter
                .allocate_suffix_blocks_for(22, 3)
                .expect("allocate prefill row");
        }

        let ragged_started = Instant::now();
        let ragged_logits = ragged
            .run_paged_ragged_step(&[(11, vec![50]), (22, vec![7, 8, 9])], true)
            .expect("one mixed ragged forward");
        ragged_logits.eval();
        let ragged_elapsed = ragged_started.elapsed();
        assert_eq!(
            ragged_logits.shape().expect("ragged shape").as_ref(),
            [2, 1, config.vocab_size as i64]
        );

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let serial_started = Instant::now();
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(11)
            .expect("activate serial decode");
        let serial_decode = serial
            .run_paged_decode_step(50, serial.num_layers(), &positions)
            .expect("serial decode");
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(22)
            .expect("activate serial prefill");
        let serial_prefill_hidden = serial
            .run_paged_prefill_one_chunk(&[7, 8, 9], 0, serial.num_layers(), &positions)
            .expect("serial prefill");
        let serial_prefill = serial
            .project_last_token_logits(&serial_prefill_hidden)
            .expect("serial prefill logits")
            .reshape(&[1, 1, config.vocab_size as i64])
            .expect("prefill logits row");
        let serial_logits = MxArray::concatenate(&serial_decode, &serial_prefill, 0)
            .expect("concatenate serial rows");
        serial_logits.eval();
        let serial_elapsed = serial_started.elapsed();
        assert_mixed_step_logits_parity("cold mixed step", &serial_logits, &ragged_logits);
        eprintln!(
            "mixed-step cold wall: ragged_one_forward={:.2}ms serial_two_forwards={:.2}ms speedup={:.2}x",
            ragged_elapsed.as_secs_f64() * 1_000.0,
            serial_elapsed.as_secs_f64() * 1_000.0,
            serial_elapsed.as_secs_f64() / ragged_elapsed.as_secs_f64()
        );
        let ragged_tokens = ragged_logits
            .argmax(-1, Some(false))
            .expect("ragged argmax")
            .to_uint32()
            .expect("ragged tokens")
            .to_vec();
        let serial_tokens = serial_logits
            .argmax(-1, Some(false))
            .expect("serial argmax")
            .to_uint32()
            .expect("serial tokens")
            .to_vec();
        assert_eq!(
            ragged_tokens, serial_tokens,
            "mixed ragged logits selected the wrong request boundary"
        );
        assert_eq!(
            ragged
                .paged_adapter
                .as_ref()
                .expect("ragged adapter")
                .current_token_count_for(11),
            Some(5)
        );
        assert_eq!(
            ragged
                .paged_adapter
                .as_ref()
                .expect("ragged adapter")
                .current_token_count_for(22),
            Some(3)
        );

        // The first call above includes one-time Metal graph/kernel setup.
        // Time a second equivalent mixed step after both routes are warm so
        // the log compares executor shape rather than compilation order.
        let ragged_steady_started = Instant::now();
        let ragged_steady = ragged
            .run_paged_ragged_step(&[(11, vec![51]), (22, vec![10, 11, 12])], true)
            .expect("warm ragged mixed forward");
        ragged_steady.eval();
        let ragged_steady_elapsed = ragged_steady_started.elapsed();

        let serial_steady_started = Instant::now();
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(11)
            .expect("activate steady serial decode");
        let serial_steady_decode = serial
            .run_paged_decode_step(51, serial.num_layers(), &positions)
            .expect("steady serial decode");
        serial
            .paged_adapter
            .as_mut()
            .expect("serial adapter")
            .activate_request(22)
            .expect("activate steady serial prefill");
        let serial_steady_prefill_hidden = serial
            .run_paged_prefill_one_chunk(&[10, 11, 12], 3, serial.num_layers(), &positions)
            .expect("steady serial prefill");
        let serial_steady_prefill = serial
            .project_last_token_logits(&serial_steady_prefill_hidden)
            .expect("steady serial prefill logits")
            .reshape(&[1, 1, config.vocab_size as i64])
            .expect("steady prefill logits row");
        let serial_steady = MxArray::concatenate(&serial_steady_decode, &serial_steady_prefill, 0)
            .expect("concatenate steady serial rows");
        serial_steady.eval();
        let serial_steady_elapsed = serial_steady_started.elapsed();
        assert_mixed_step_logits_parity("warm mixed step", &serial_steady, &ragged_steady);
        assert_eq!(
            ragged_steady
                .argmax(-1, Some(false))
                .expect("steady ragged argmax")
                .to_uint32()
                .expect("steady ragged tokens")
                .to_vec(),
            serial_steady
                .argmax(-1, Some(false))
                .expect("steady serial argmax")
                .to_uint32()
                .expect("steady serial tokens")
                .to_vec(),
            "warm mixed ragged step diverged from serial rows"
        );
        eprintln!(
            "mixed-step warm wall: ragged_one_forward={:.2}ms serial_two_forwards={:.2}ms speedup={:.2}x",
            ragged_steady_elapsed.as_secs_f64() * 1_000.0,
            serial_steady_elapsed.as_secs_f64() * 1_000.0,
            serial_steady_elapsed.as_secs_f64() / ragged_steady_elapsed.as_secs_f64()
        );
    }

    /// `use_block_paged_cache: true` round-trips correctly through serde —
    /// regression guard against a future rename / serde annotation drift.
    #[test]
    fn test_use_block_paged_cache_round_trips_true() {
        let json = serde_json::json!({
            "vocab_size": 0,
            "hidden_size": 0,
            "num_layers": 1,
            "num_heads": 1,
            "num_kv_heads": 1,
            "intermediate_size": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
            "head_dim": 128,
            "use_qk_norm": true,
            "tie_word_embeddings": false,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "bos_token_id": 2,
            "use_block_paged_cache": true,
        });
        let cfg: Qwen3Config = serde_json::from_value(json).expect("deserialize Qwen3Config");
        assert_eq!(cfg.use_block_paged_cache, Some(true));
    }

    /// **Streaming smoke test for the paged path**, structurally analogous
    /// to [`test_paged_turn_sync_core_smoke_via_helpers`]. Drives the
    /// same `run_paged_prefill_chunk` + `run_paged_decode_step` helpers
    /// the streaming variant delegates to (the streaming entry just adds
    /// per-token emit + cancellation), so the helper-level coverage
    /// transitively validates the streaming control flow.
    ///
    /// What we assert:
    /// * Prefill on a 4-token "prompt" produces logits with shape
    ///   `[vocab]` and finite values.
    /// * Two decode steps via `run_paged_decode_step` succeed and produce
    ///   3-D logits.
    /// * Adapter cursor advances correctly across prefill + decode.
    ///
    /// Skips on no-Metal hosts.
    #[test]
    fn test_paged_turn_stream_core_smoke_via_helpers() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_paged_turn_stream_core_smoke_via_helpers (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        assert!(
            inner.paged_adapter.is_some(),
            "paged_tiny_config(Some(true)) must construct paged_adapter"
        );

        // Cast all model weights to BFloat16 (paged pool dtype). Same
        // rationale as `test_paged_turn_sync_core_smoke_via_helpers`.
        cast_paged_inner_to_bf16(&mut inner);

        // Drive the adapter lifecycle the same way
        // `paged_turn_stream_core` does.
        let prompt: Vec<u32> = vec![10, 20, 30, 40];
        let max_decode: u32 = 2;
        {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .expect("paged_adapter constructed above");
            adapter
                .reset_for_new_request(0)
                .expect("reset_for_new_request");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + max_decode)
                .expect("allocate_suffix_blocks");
        }

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();

        // Prefill chunk (suffix = full prompt, cached_prefix_len = 0).
        let logits = match inner.run_paged_prefill_chunk(&prompt, 0, num_layers, &positions) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_paged_turn_stream_core_smoke_via_helpers: {msg}");
                    return;
                }
                panic!("unexpected run_paged_prefill_chunk failure: {msg}");
            }
        };
        assert_eq!(logits.ndim().expect("ndim"), 1);
        assert_eq!(
            logits.shape_at(0).expect("shape_at(0)"),
            cfg.vocab_size as i64
        );

        let logits_f32 = logits
            .astype(mlx_core::array::DType::Float32)
            .expect("astype f32");
        logits_f32.eval();
        let v0 = logits_f32.item_at_float32(0).expect("item_at_float32(0)");
        assert!(
            v0.is_finite(),
            "stream-paged prefill logits[0] must be finite, got {v0}"
        );

        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(adapter.current_token_count(), prompt.len() as u32);
        }

        // Two decode steps (matches the streaming inner loop's per-step
        // dispatch — the only difference vs. the non-streaming variant
        // is the per-token streaming emit, which doesn't change the
        // forward path under test).
        for (i, tok) in [50u32, 60u32].iter().enumerate() {
            let next_logits = match inner.run_paged_decode_step(*tok, num_layers, &positions) {
                Ok(l) => l,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!("skipping test_paged_turn_stream_core_smoke_via_helpers: {msg}");
                        return;
                    }
                    panic!("unexpected run_paged_decode_step failure on step {i}: {msg}");
                }
            };
            assert_eq!(next_logits.ndim().expect("ndim"), 3);
            assert_eq!(
                next_logits.shape_at(2).expect("shape_at(2)"),
                cfg.vocab_size as i64
            );
            let next_f32 = next_logits
                .astype(mlx_core::array::DType::Float32)
                .expect("astype f32");
            next_f32.eval();
            let v = next_f32.item_at_float32(0).expect("item_at_float32(0)");
            assert!(
                v.is_finite(),
                "stream-paged decode logits[0] step {i} must be finite, got {v}"
            );
        }

        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(
                adapter.current_token_count(),
                prompt.len() as u32 + 2,
                "adapter cursor must reflect 4 prefill + 2 decode tokens"
            );
        }

        // Cleanup mirrors the paged_turn_stream_core success path.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    #[test]
    fn real_uniform_batched_decode_matches_serial_rows_in_same_request_table() {
        let Some(model_path) = std::env::var_os("QWEN3_STAGE1_MODEL_PATH") else {
            eprintln!("skipping (set QWEN3_STAGE1_MODEL_PATH for the real Qwen3 B3 oracle)");
            return;
        };
        let model_path = std::path::PathBuf::from(model_path);
        let mut inner = mlx_core::models::qwen3::persistence::load_inner_for_test(&model_path)
            .unwrap_or_else(|error| panic!("failed to load {}: {error}", model_path.display()));
        let rows = [
            (101, vec![9707, 11, 279, 3650]),
            (202, vec![9707, 374, 264, 1296, 13]),
        ];
        for (seq_id, prompt) in &rows {
            prime_paged_request(&mut inner, *seq_id, prompt)
                .unwrap_or_else(|error| panic!("request {seq_id} prime failed: {error}"));
        }

        let decode_rows = [(101, 198), (202, 220)];
        let batched_logits = inner
            .run_paged_decode_step_batched(&decode_rows)
            .expect("real batched decode");
        let batched_tokens = batched_logits
            .argmax(-1, Some(false))
            .expect("batched argmax")
            .to_uint32()
            .expect("batched tokens")
            .to_vec();

        for &(seq_id, _) in decode_rows.iter().rev() {
            let adapter = inner.paged_adapter.as_mut().expect("paged adapter");
            adapter
                .activate_request(seq_id)
                .expect("activate rollback row");
            adapter
                .rollback_last_tokens(1)
                .expect("rollback batched token");
        }

        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let mut serial_rows = Vec::with_capacity(decode_rows.len());
        for (seq_id, token) in decode_rows {
            inner
                .paged_adapter
                .as_mut()
                .expect("paged adapter")
                .activate_request(seq_id)
                .expect("activate serial row");
            serial_rows.push(
                inner
                    .run_paged_decode_step(token, inner.num_layers(), &positions)
                    .expect("serial decode"),
            );
        }
        let serial_logits = MxArray::concatenate_many(serial_rows.iter().collect(), Some(0))
            .expect("serial concatenate");
        let serial_tokens = serial_logits
            .argmax(-1, Some(false))
            .expect("serial argmax")
            .to_uint32()
            .expect("serial tokens")
            .to_vec();
        assert_eq!(
            batched_tokens, serial_tokens,
            "real batched rows diverged from scalar replay over the same request table"
        );
        for (seq_id, prompt) in &rows {
            assert_eq!(
                inner
                    .paged_adapter
                    .as_ref()
                    .expect("paged adapter")
                    .current_token_count_for(*seq_id),
                Some(prompt.len() as u32 + 1),
                "request {seq_id} cursor"
            );
            inner
                .paged_adapter
                .as_mut()
                .expect("paged adapter")
                .release_request_for(*seq_id)
                .expect("release row");
        }
    }

    /// Helper used by the chunked-prefill tests below: cast every weight in
    /// `inner` to BFloat16 so the K/V the layers compute matches the
    /// paged-pool dtype (mirrors the `test_paged_turn_sync_core_smoke_via_helpers`
    /// pattern). Without this `update_keys_values` rejects the F32 K/V the
    /// random-init weights would otherwise produce.
    fn cast_qwen3_inner_weights_bf16(inner: &mut Qwen3Inner) {
        cast_paged_inner_to_bf16(inner);
    }

    /// Read the full contents of a 1-D `[vocab]` `MxArray` to a host
    /// `Vec<f32>`. Goes via `astype(F32)` + per-element `item_at_float32` so
    /// it works on bf16 logits as well.
    fn logits_to_f32_vec(logits: &MxArray) -> Vec<f32> {
        let f32_arr = logits
            .astype(mlx_core::array::DType::Float32)
            .expect("astype f32");
        f32_arr.eval();
        let n = f32_arr.shape_at(0).expect("shape_at(0)") as usize;
        (0..n)
            .map(|i| f32_arr.item_at_float32(i).expect("item_at_float32"))
            .collect()
    }

    /// `(index of largest, largest, second largest)` of `values`.
    fn top_two(values: &[f32]) -> (usize, f32, f32) {
        let mut best_idx = 0usize;
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for (i, &v) in values.iter().enumerate() {
            if v > best {
                second = best;
                best = v;
                best_idx = i;
            } else if v > second {
                second = v;
            }
        }
        (best_idx, best, second)
    }

    /// Assert that two `[vocab]` logit vectors, produced by two execution
    /// paths from the same tokens and the same weights, agree.
    ///
    /// Both vectors are bf16 values read back as f32. The paths reduce the
    /// same dot products in a different order — the chunked driver's 1-token
    /// tail chunk dispatches an M=1 GEMV where the single-shot rows go
    /// through a GEMM, and per-chunk context lengths change the score/out
    /// matmul shapes — so an element can land one bf16 grid step away
    /// whenever the exact result sits near a rounding boundary. The budget
    /// is 3 bf16 grid steps of the reference vector's own scale, floored at
    /// 5e-3; `test_support::bf16_scaled_tolerance` documents why the anchor
    /// is the vector scale and not the element's own magnitude.
    ///
    /// **That element-wise budget is the only detector here, and its floor is
    /// worth stating plainly**: a single-element divergence goes unnoticed
    /// until it exceeds `3/128` = 2.34% of the largest reference logit (or
    /// 5e-3 absolute, while every logit sits under ~0.21). The real
    /// off-by-one this guards against — `cached_prefix_len` short by one —
    /// lands at 3.0-3.4% of scale (`abs_diff` 0.078 at scale 2.3125, 0.086 at
    /// 2.90625), i.e. only 1.26-1.44x over the floor. A milder structural
    /// divergence would pass.
    ///
    /// An argmax cross-check cannot raise that floor, which is why there is
    /// not one. Once the loop above has accepted every element, `|ref[i] -
    /// cand[i]| <= tol` holds everywhere, so for any reference top-2 gap
    /// wider than `2 * tol` the candidate's argmax is *forced* to match:
    /// `cand[top] >= ref_top1 - tol > ref_top2 + tol >= cand[j]`. An argmax
    /// assertion guarded on that gap is a restatement of the loop, not a
    /// second detector. Narrowing the guard does not help either — these
    /// three fixtures' reference gaps measure 11.1, 19.9 and 66.1 grid steps
    /// against a 3-step budget, so no in-budget perturbation reorders them at
    /// any guard width. The gap is printed below so its slack stays visible.
    fn assert_logits_parity(label: &str, reference: &[f32], candidate: &[f32]) {
        assert_eq!(
            reference.len(),
            candidate.len(),
            "{label}: logit vector length mismatch"
        );
        let scale = mlx_core::test_support::max_abs(reference);
        let tol = mlx_core::test_support::bf16_scaled_tolerance(scale, 3.0, 5e-3);
        let mut max_abs_diff = 0.0f32;
        for (i, (a, b)) in reference.iter().zip(candidate.iter()).enumerate() {
            assert!(b.is_finite(), "{label} logits[{i}] not finite: {b}");
            let abs_diff = (a - b).abs();
            if abs_diff > max_abs_diff {
                max_abs_diff = abs_diff;
            }
            assert!(
                abs_diff <= tol,
                "{label} logits diverge at index {i}: reference={a}, candidate={b}, \
                 abs_diff={abs_diff} > tol={tol} (3 bf16 grid steps of the \
                 reference scale {scale})"
            );
        }
        let steps = |v: f32| if scale > 0.0 { v * 128.0 / scale } else { 0.0 };
        let (ref_top_idx, ref_top1, ref_top2) = top_two(reference);
        eprintln!(
            "{label} parity max_abs_diff={max_abs_diff} ({} bf16 grid steps of \
             scale={scale}), tol={tol} over {} elements; reference argmax \
             {ref_top_idx} leads by {} grid steps",
            steps(max_abs_diff),
            reference.len(),
            steps(ref_top1 - ref_top2)
        );
    }

    /// Chunked-prefill parity test: chunked prefill with the same weights and
    /// the same suffix tokens MUST produce the same final logits as the
    /// single-shot prefill, modulo small bf16 rounding noise.
    ///
    /// Both runs share a single `Qwen3Inner` (so weights are byte-equal)
    /// and the paged-state is reset between them. The same prompt is fed
    /// through `run_paged_prefill_chunk_with_size(..., 0)` (single-shot)
    /// and then `run_paged_prefill_chunk_with_size(..., 16)` (chunked, ~6
    /// chunks for a 96-token prompt). The post-prefill `[vocab]` logits
    /// vectors are compared element-wise.
    ///
    /// Comparison is `assert_logits_parity` — 3 bf16 grid steps of the
    /// reference vector's scale, which is the whole detector; see its doc
    /// for the resulting detection floor. Weights come from a pinned MLX
    /// seed so the draw — and therefore whether any logit lands on a
    /// different bf16 grid point — is the same on every run.
    ///
    /// Skips on no-Metal hosts.
    #[test]
    fn test_chunked_prefill_matches_single_shot_logits() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // `Qwen3Inner::new` draws every weight from MLX's default PRNG, whose
        // key is seeded once from wall-clock milliseconds and never reset, so
        // an unseeded run builds different weights in every process. Which
        // logits (if any) land on a different bf16 grid point across the
        // GEMM-vs-GEMV split below is a function of those weights, so leaving
        // the draw free turns this assertion into a per-process lottery.
        unsafe { mlx_sys::mlx_seed(0x9E37_0001) };
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_matches_single_shot_logits (no Metal): \
                         {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // 96-token prompt — must be > paged_tiny_config max_position_embeddings/2
        // so a chunk_size of 16 produces 6 chunks (the multi-chunk path is
        // what we actually want to exercise). Tokens are arbitrary modulo
        // vocab_size = 100.
        let prompt: Vec<u32> = (0u32..96).map(|i| (i * 7 + 3) % 100).collect();
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();

        // ---- Run 1: single-shot path ----
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_single = match inner.run_paged_prefill_chunk_with_size(
            &prompt, /* first_logical_position */ 0, num_layers, &positions,
            /* chunk_size */ 0, // single-shot
        ) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_chunked_prefill_matches_single_shot_logits: {msg}");
                    return;
                }
                panic!("unexpected single-shot prefill failure: {msg}");
            }
        };
        let single_vec = logits_to_f32_vec(&logits_single);
        assert_eq!(single_vec.len(), cfg.vocab_size as usize);
        for (i, v) in single_vec.iter().enumerate() {
            assert!(v.is_finite(), "single-shot logits[{i}] not finite: {v}");
        }

        // Reset adapter so the second run starts fresh (no prefix-reuse —
        // we want to compare apples to apples).
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(
                prefix.cached_token_count, 0,
                "second run must not see registered blocks from first run"
            );
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }

        // ---- Run 2: chunked path (chunk_size = 16, so 96/16 = 6 chunks) ----
        let logits_chunked = inner
            .run_paged_prefill_chunk_with_size(
                &prompt, /* first_logical_position */ 0, num_layers, &positions,
                /* chunk_size */ 16,
            )
            .expect("chunked prefill");
        let chunked_vec = logits_to_f32_vec(&logits_chunked);
        assert_eq!(chunked_vec.len(), cfg.vocab_size as usize);

        assert_logits_parity("chunked-prefill", &single_vec, &chunked_vec);

        // Cleanup.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    /// Per-chunk progression test: drive the chunked
    /// prefill chunk-by-chunk through `run_paged_prefill_one_chunk` and
    /// assert the adapter's bookkeeping advances correctly **after every
    /// chunk**, not just at the end.
    ///
    /// Why this matters: a previous version of this test fed the entire
    /// 64-token prompt through `run_paged_prefill_chunk_with_size` once
    /// and only checked final state. That assertion would still pass if
    /// the implementation silently recorded the whole suffix in one shot
    /// (no real chunking) or never grew `block_table` at chunk
    /// boundaries — exactly the regressions the test is supposed to catch.
    ///
    /// What this test asserts after EACH of the 4 chunks (16 tokens each,
    /// `block_size=16`):
    /// * `adapter.current_token_count()` equals the cumulative tokens fed
    ///   so far (16, 32, 48, 64).
    /// * `adapter.request_tokens().len()` matches that same cumulative
    ///   count (the slice itself byte-equals `prompt[..cumulative]`).
    /// * `adapter.block_table().num_blocks()` is at least
    ///   `ceil(cumulative / block_size)` — i.e. lazy growth never lags
    ///   behind the cursor. With `block_size=16` and 16-token chunks this
    ///   tightens to exactly `cumulative / 16` per chunk (1, 2, 3, 4),
    ///   but the assertion uses `>=` so we don't pin block-table growth
    ///   policy harder than the contract requires.
    ///
    /// Drives `run_paged_prefill_one_chunk` directly (it lives in the
    /// same crate's `pub(crate)` impl block, and this test module sits
    /// inside it). That bypasses the chunked driver loop while exercising
    /// the same per-chunk state-advancement code paths the driver runs.
    #[test]
    fn test_chunked_prefill_advances_adapter_state() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_advances_adapter_state (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // 64 tokens, chunk_size 16 → 4 chunks at block_size=16. After
        // chunk N the block table must have ≥ ceil(N*16 / 16) = N blocks.
        let prompt: Vec<u32> = (0u32..64).map(|i| (i * 11 + 5) % 100).collect();
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();
        let block_size = cfg
            .paged_block_size
            .expect("block_size in paged_tiny_config");

        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }

        // Pre-flight: nothing fed yet → cursor at 0, no recorded tokens.
        // (block_table may already hold preallocated suffix blocks from
        // `allocate_suffix_blocks` above; we don't pin its starting size
        // here, only verify it grows as cumulative tokens cross block
        // boundaries below.)
        {
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(adapter.current_token_count(), 0, "pre-flight cursor");
            assert_eq!(
                adapter.request_tokens().len(),
                0,
                "pre-flight request_tokens"
            );
        }

        // Drive chunk-by-chunk. For each chunk we:
        //   1. Call `run_paged_prefill_one_chunk(chunk, chunk_first_pos, ...)`,
        //      which is the same per-chunk inner the chunked driver loops
        //      over.
        //   2. Materialize the residual stream (matches the driver's
        //      `hidden.eval()` between chunks so the lazy graph doesn't
        //      pile up).
        //   3. Assert cursor / request_tokens / block_table reflect the
        //      cumulative chunks processed so far.
        let chunk_size_usize: usize = 16;
        let mut cumulative: usize = 0;
        for (chunk_idx, chunk) in prompt.chunks(chunk_size_usize).enumerate() {
            let chunk_first_position = cumulative as u32;
            let hidden = match inner.run_paged_prefill_one_chunk(
                chunk,
                chunk_first_position,
                num_layers,
                &positions,
            ) {
                Ok(h) => h,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!("skipping test_chunked_prefill_advances_adapter_state: {msg}");
                        return;
                    }
                    panic!("unexpected per-chunk prefill failure on chunk {chunk_idx}: {msg}");
                }
            };
            // Mirror the driver loop: eval to release upstream graph
            // nodes before starting the next chunk's forward.
            hidden.eval();
            synchronize_and_clear_cache();

            cumulative += chunk.len();

            // Per-chunk assertions on adapter state.
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(
                adapter.current_token_count() as usize,
                cumulative,
                "after chunk {chunk_idx}: cursor must equal cumulative tokens fed \
                 ({cumulative}), got {}",
                adapter.current_token_count()
            );
            assert_eq!(
                adapter.request_tokens().len(),
                cumulative,
                "after chunk {chunk_idx}: request_tokens len must equal cumulative \
                 tokens fed ({cumulative}), got {}",
                adapter.request_tokens().len()
            );
            assert_eq!(
                adapter.request_tokens(),
                &prompt[..cumulative],
                "after chunk {chunk_idx}: request_tokens must byte-equal the cumulative \
                 prefix of the prompt"
            );
            // Lazy growth lower bound: enough blocks to cover every
            // cumulative token. ceil(cumulative / block_size).
            let block_table = adapter.block_table().expect("block_table");
            let required_blocks = (cumulative as u32).div_ceil(block_size) as usize;
            assert!(
                block_table.num_blocks() >= required_blocks,
                "after chunk {chunk_idx}: block_table.num_blocks() ({}) must be ≥ \
                 ceil({cumulative} / {block_size}) = {required_blocks}",
                block_table.num_blocks()
            );
        }

        assert_eq!(
            cumulative,
            prompt.len(),
            "loop must consume every prompt token"
        );

        // Cleanup.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    /// Uneven-tail parity test: prove the chunked path handles
    /// a final partial chunk correctly. 97 tokens at chunk_size=16 produces
    /// 6 full chunks of 16 tokens + 1 trailing chunk of 1 token. This is
    /// the worst case for off-by-one bugs at chunk boundaries (the trailing
    /// 1-token chunk's `chunk_first_position` is 96, not aligned to a block
    /// boundary; the explicit causal mask in `forward_paged_adapter` must
    /// be built with `num_tokens=1, offset=96` rather than rounding either
    /// up or down).
    ///
    /// Compares the post-prefill `[vocab]` logits between chunked
    /// (chunk_size=16) and single-shot (chunk_size=0) runs over the same
    /// 97-token prompt, through `assert_logits_parity` and from a pinned
    /// MLX seed.
    ///
    /// Skips on no-Metal hosts, and on hosts whose half-precision GEMM
    /// fails the `test_support::half_gemm_untrustworthy` canary: this
    /// config's matmuls (K=64 projections, K=32 fallback-SDPA scores) sit
    /// inside the vendored-MLX NAX unaligned-K broken regime on gen>=17
    /// GPUs, and the 1-token tail chunk dispatches M=1 GEMV (correct)
    /// where the single-shot rows go through the broken GEMM — so the two
    /// paths deterministically diverge O(1) with no chunking bug present
    /// (chunk-offset/mask/pool bookkeeping was verified independently:
    /// the same comparison is byte-equal for 96/16 and 98/16 geometries,
    /// and a patterned adapter write/read round-trip is exact for every
    /// chunk geometry).
    #[test]
    fn test_chunked_prefill_uneven_tail_matches_single_shot() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        if mlx_core::test_support::half_gemm_untrustworthy() {
            eprintln!(
                "skipping test_chunked_prefill_uneven_tail_matches_single_shot: \
                 half-precision GEMM fails the K=64/N=64 canary on this host \
                 (vendored-MLX NAX unaligned-K bug); tiny-config chunked-vs-\
                 single-shot parity is not meaningful here"
            );
            return;
        }
        // Pin the weight draw — see the seed comment in
        // `test_chunked_prefill_matches_single_shot_logits`.
        unsafe { mlx_sys::mlx_seed(0x9E37_0002) };
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_uneven_tail_matches_single_shot \
                         (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // 97 tokens — 96 = 6*16 full chunks + 1 leftover token. Need
        // max_position_embeddings >= 97; paged_tiny_config gives 128.
        let prompt: Vec<u32> = (0u32..97).map(|i| (i * 13 + 7) % 100).collect();
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();

        // ---- Run 1: single-shot ----
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_single = match inner.run_paged_prefill_chunk_with_size(
            &prompt, /* first_logical_position */ 0, num_layers, &positions,
            /* chunk_size */ 0,
        ) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_chunked_prefill_uneven_tail_matches_single_shot: {msg}"
                    );
                    return;
                }
                panic!("unexpected single-shot prefill failure: {msg}");
            }
        };
        let single_vec = logits_to_f32_vec(&logits_single);
        assert_eq!(single_vec.len(), cfg.vocab_size as usize);

        // Reset adapter for the second run.
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(
                prefix.cached_token_count, 0,
                "second run must not see registered blocks from first run \
                 (no register_full_blocks call between runs)"
            );
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }

        // ---- Run 2: chunked, 7 chunks (6 of size 16 + 1 of size 1) ----
        let logits_chunked = inner
            .run_paged_prefill_chunk_with_size(
                &prompt, /* first_logical_position */ 0, num_layers, &positions,
                /* chunk_size */ 16,
            )
            .expect("uneven-tail chunked prefill");
        let chunked_vec = logits_to_f32_vec(&logits_chunked);
        assert_eq!(chunked_vec.len(), cfg.vocab_size as usize);

        // Confirm we actually exercised a 1-token trailing chunk: cursor
        // must equal 97 after the run.
        {
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(
                adapter.current_token_count(),
                97,
                "uneven-tail chunked prefill must record all 97 tokens \
                 (including the trailing 1-token chunk)"
            );
        }

        assert_logits_parity("uneven-tail chunked-prefill", &single_vec, &chunked_vec);

        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }

    /// Cached-prefix parity test: exercise the
    /// `cached_prefix_len > 0` (Q < K) branch of `forward_paged_adapter`
    /// that the chunked path relies on for chunks N>0 — but with a
    /// genuinely non-zero cached prefix at the START of the prefill
    /// (rather than only synthesized by the chunked driver itself).
    ///
    /// Setup: turn 1 prefills the
    /// first 32 tokens, registers full blocks, releases. Turn 2 then
    /// prefills the full 96-token prompt (whose first 32 tokens are
    /// identical to turn 1's). On turn 2, `find_cached_prefix` returns
    /// `cached_token_count = 32`, so the prefill that follows runs over
    /// a 64-token suffix while the adapter already holds 32 cached
    /// tokens — exactly the state the chunked path's middle chunks see.
    ///
    /// We then run turn 2 twice on a freshly-reset prefix-cache state:
    /// once chunked (chunk_size=16, 4 chunks of 16 tokens each over the
    /// 64-token suffix) and once single-shot (chunk_size=0). Both must
    /// produce the same final-token logits.
    ///
    /// Same `assert_logits_parity` budget and pinned MLX seed as the other
    /// two parity tests.
    #[test]
    fn test_chunked_prefill_with_cached_prefix_matches_single_shot() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // Pin the weight draw — see the seed comment in
        // `test_chunked_prefill_matches_single_shot_logits`.
        unsafe { mlx_sys::mlx_seed(0x9E37_0003) };
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_chunked_prefill_with_cached_prefix_matches_single_shot \
                         (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // Full prompt: 96 tokens. The first 32 are what turn 1 will
        // prefill + register; the remaining 64 are turn 2's "suffix
        // beyond the cached prefix". 96 = 6*16 so chunk_size=16 → 4
        // chunks of 16 over the 64-token suffix on turn 2.
        let full_prompt: Vec<u32> = (0u32..96).map(|i| (i * 7 + 3) % 100).collect();
        let prefix_len: usize = 32; // == 2 * block_size (16)
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();

        // ---- Turn 1: prefill the 32-token prefix and register its full
        // blocks so subsequent `find_cached_prefix` calls see it. ----
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix_lookup = adapter
                .find_cached_prefix(&full_prompt[..prefix_len], &[], 0, false)
                .expect("find_cached_prefix turn 1");
            assert_eq!(
                prefix_lookup.cached_token_count, 0,
                "turn 1 must start with a cold prefix cache"
            );
            adapter
                .allocate_suffix_blocks(prefix_len as u32)
                .expect("allocate_suffix_blocks turn 1");
        }
        match inner.run_paged_prefill_chunk_with_size(
            &full_prompt[..prefix_len],
            /* first_logical_position */ 0,
            num_layers,
            &positions,
            /* chunk_size */ 0, // single-shot is fine for the seeding turn
        ) {
            Ok(_logits) => {}
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_chunked_prefill_with_cached_prefix_matches_single_shot \
                         (turn 1): {msg}"
                    );
                    return;
                }
                panic!("unexpected turn-1 prefill failure: {msg}");
            }
        };
        // Register turn 1's full blocks so the BlockAllocator publishes
        // them for prefix lookup. With prefix_len=32 and block_size=16
        // we expect exactly 2 full blocks to register.
        let registered = {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            let n = adapter
                .register_full_blocks_for_reuse(&[], 0)
                .expect("register_full_blocks_for_reuse turn 1");
            adapter.release_request().expect("release_request turn 1");
            n
        };
        assert_eq!(
            registered, 2,
            "turn 1 must register exactly 2 full blocks for a 32-token prefix at block_size=16"
        );

        // ---- Turn 2 (run A): single-shot prefill of the full 96-token
        // prompt. `find_cached_prefix` should re-find the 32-token prefix
        // turn 1 just registered. ----
        let cached_a = {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset turn 2A");
            let prefix_lookup = adapter
                .find_cached_prefix(&full_prompt, &[], 0, false)
                .expect("find_cached_prefix turn 2A");
            adapter
                .allocate_suffix_blocks(full_prompt.len() as u32)
                .expect("allocate_suffix_blocks turn 2A");
            prefix_lookup.cached_token_count
        };
        assert_eq!(
            cached_a, prefix_len as u32,
            "turn 2A must rediscover the 32-token cached prefix from turn 1"
        );
        let suffix_a = &full_prompt[cached_a as usize..];
        let logits_single = match inner.run_paged_prefill_chunk_with_size(
            suffix_a, /* first_logical_position */ cached_a, num_layers, &positions,
            /* chunk_size */ 0, // single-shot
        ) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_chunked_prefill_with_cached_prefix_matches_single_shot \
                         (turn 2A): {msg}"
                    );
                    return;
                }
                panic!("unexpected turn-2A prefill failure: {msg}");
            }
        };
        let single_vec = logits_to_f32_vec(&logits_single);
        assert_eq!(single_vec.len(), cfg.vocab_size as usize);

        // Release turn 2A WITHOUT registering — we don't want turn 2A's
        // additional blocks to alter the prefix-cache state turn 2B sees.
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request turn 2A");
        }

        // ---- Turn 2 (run B): chunked prefill over the same 64-token
        // suffix. cached_prefix_len = 32 > 0 throughout, so every chunk
        // exercises the Q < K branch of `forward_paged_adapter`. ----
        let cached_b = {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset turn 2B");
            let prefix_lookup = adapter
                .find_cached_prefix(&full_prompt, &[], 0, false)
                .expect("find_cached_prefix turn 2B");
            adapter
                .allocate_suffix_blocks(full_prompt.len() as u32)
                .expect("allocate_suffix_blocks turn 2B");
            prefix_lookup.cached_token_count
        };
        assert_eq!(
            cached_b, prefix_len as u32,
            "turn 2B must rediscover the same 32-token cached prefix from turn 1"
        );
        let suffix_b = &full_prompt[cached_b as usize..];
        assert_eq!(suffix_b.len(), 64, "expected a 64-token suffix to chunk");
        let logits_chunked = inner
            .run_paged_prefill_chunk_with_size(
                suffix_b, /* first_logical_position */ cached_b, num_layers, &positions,
                /* chunk_size */ 16, // 4 chunks of 16
            )
            .expect("turn-2B chunked prefill");
        let chunked_vec = logits_to_f32_vec(&logits_chunked);
        assert_eq!(chunked_vec.len(), cfg.vocab_size as usize);

        // Sanity: cumulative state after turn 2B must equal the full 96
        // tokens (32 cached + 64 newly recorded).
        {
            let adapter = inner.paged_adapter.as_ref().expect("paged_adapter");
            assert_eq!(
                adapter.current_token_count() as usize,
                full_prompt.len(),
                "turn 2B cursor must reflect full prompt length (cached + suffix)"
            );
            assert_eq!(
                adapter.request_tokens(),
                full_prompt.as_slice(),
                "turn 2B request_tokens must byte-equal the full prompt"
            );
        }

        assert_logits_parity("cached-prefix chunked-prefill", &single_vec, &chunked_vec);

        // Cleanup.
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request turn 2B");
        }
    }

    /// Env-var fallback test: callers that rely on the env-var
    /// default (chunk_size = 0) MUST still get the byte-equivalent
    /// single-shot path. We exercise this by calling the public
    /// `run_paged_prefill_chunk` (which reads the OnceLock-cached env)
    /// directly and verifying it produces the same `[vocab]` logits as
    /// `run_paged_prefill_chunk_with_size(..., 0)`. Keeps the public
    /// signature stable.
    #[test]
    fn test_run_paged_prefill_chunk_default_matches_single_shot() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // Skip when MLX_PAGED_PREFILL_CHUNK_SIZE is set in the env: the
        // OnceLock-cached `paged_prefill_chunk_size()` is process-global, and
        // a positive value smaller than the 8-token prompt would route the
        // public wrapper through the chunked branch instead of the
        // single-shot path this test is meant to exercise.
        if mlx_core::array::memory::paged_prefill_chunk_size() != 0 {
            eprintln!(
                "skipping test_run_paged_prefill_chunk_default_matches_single_shot: \
                 MLX_PAGED_PREFILL_CHUNK_SIZE is set, default-path coverage is environment-dependent"
            );
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Qwen3Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_run_paged_prefill_chunk_default_matches_single_shot \
                         (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Qwen3Inner::new failure: {msg}");
            }
        };
        cast_qwen3_inner_weights_bf16(&mut inner);

        // Short 8-token prompt: small enough that `chunk_size > 0` would
        // also take the single-shot fast path (`suffix_tokens.len() <=
        // chunk_size`). This means the "default chunk_size = 0" case and
        // the "chunk_size > suffix_len" case both produce numerically
        // identical outputs to single-shot — we exercise the first form
        // here. Bigger prompts are covered by the multi-chunk parity test
        // above.
        let prompt: Vec<u32> = vec![5, 11, 21, 33, 47, 60, 71, 83];
        let positions = MxArray::from_int32(&[0], &[1]).expect("positions");
        let num_layers = inner.num_layers();

        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_default = match inner.run_paged_prefill_chunk(&prompt, 0, num_layers, &positions)
        {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!(
                        "skipping test_run_paged_prefill_chunk_default_matches_single_shot: {msg}"
                    );
                    return;
                }
                panic!("unexpected default prefill failure: {msg}");
            }
        };
        let default_vec = logits_to_f32_vec(&logits_default);
        assert_eq!(default_vec.len(), cfg.vocab_size as usize);
        for (i, v) in default_vec.iter().enumerate() {
            assert!(v.is_finite(), "default-path logits[{i}] not finite: {v}");
        }

        // Reset adapter, run the same prompt explicitly with chunk_size=0
        // (the single-shot path). The two should be byte-equal since the
        // public entry point is a thin wrapper around the _with_size helper
        // at chunk_size=0 (matches the env-default case when
        // MLX_PAGED_PREFILL_CHUNK_SIZE is unset).
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            adapter.release_request().expect("release_request");
            adapter.reset_for_new_request(0).expect("reset");
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32)
                .expect("allocate_suffix_blocks");
        }
        let logits_explicit = inner
            .run_paged_prefill_chunk_with_size(&prompt, 0, num_layers, &positions, 0)
            .expect("explicit chunk_size=0 prefill");
        let explicit_vec = logits_to_f32_vec(&logits_explicit);

        // The default and explicit-zero paths run the SAME code path —
        // bytewise equality is what we expect. Use a vanishingly small
        // tolerance so the assertion still survives if the env var
        // happens to be set to 0 vs. unset (both collapse to chunk_size=0
        // anyway via parse_chunk_size).
        for (i, (a, b)) in default_vec.iter().zip(explicit_vec.iter()).enumerate() {
            let abs_diff = (a - b).abs();
            assert!(
                abs_diff <= 1e-6,
                "default path diverged from explicit chunk_size=0 at index {i}: \
                 default={a}, explicit={b}, abs_diff={abs_diff}"
            );
        }

        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.register_full_blocks_for_reuse(&[], 0);
            adapter.release_request().expect("release_request");
        }
    }
}
