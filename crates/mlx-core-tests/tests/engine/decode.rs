mod run_decode_loop_tests {
    //! Mock-driven tests for [`run_decode_loop`] — a scripted
    //! [`DecodeStep`] steers the T=0 argmax through small-vocab logits
    //! so every loop behavior (EOS stop, repetition cutoff, budget
    //! forcing, streaming suppression, the 256-step cache-clear cadence)
    //! can be pinned without loading a model.

    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    use napi::bindgen_prelude::*;

    use mlx_core::array::MxArray;
    use mlx_core::decode_profiler::DecodeProfiler;
    use mlx_core::engine::backend::{
        ChunkSink, DecodeStep, DefaultStreamEmitter, StreamEmitter, TurnTokenObserver,
    };
    use mlx_core::engine::decode::{DecodeLoopArgs, StreamingCtx, run_decode_loop};
    use mlx_core::engine::params::{ChatParams, extract_chat_params};
    use mlx_core::engine::penalties::ReasoningTracker;
    use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
    use mlx_core::stream::Stream;

    /// Scripted stepper: forward call N returns `[1, vocab]` logits
    /// whose argmax is `script[N]` (the last entry repeats once the
    /// script is exhausted). At T=0 the sampler then deterministically
    /// selects that token.
    struct MockStep {
        script: Vec<u32>,
        vocab: i64,
        forward_calls: usize,
        eval_calls: usize,
    }

    impl MockStep {
        fn new(script: Vec<u32>, vocab: i64) -> Self {
            Self {
                script,
                vocab,
                forward_calls: 0,
                eval_calls: 0,
            }
        }
    }

    impl DecodeStep for MockStep {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            let idx = self.forward_calls.min(self.script.len().saturating_sub(1));
            self.forward_calls += 1;
            let target = self.script[idx] as usize;
            let mut v = vec![0.0f32; self.vocab as usize];
            v[target] = 10.0;
            // Compiled-path shape: [1, vocab], no squeeze needed.
            Ok((MxArray::from_float32(&v, &[1, self.vocab])?, false))
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            // Mirrors the eager closure: schedule async eval; on the
            // budget-forced path also force the logits so the lazy
            // graph stays bounded.
            MxArray::async_eval_arrays(&[next_token]);
            if budget_forced {
                logits.eval();
            }
            self.eval_calls += 1;
        }
    }

    /// Tie stepper for the vLLM-penalty-alignment regression. Every
    /// `forward` returns the SAME `[1, vocab]` logits with two near-tied
    /// entries: `high_id` slightly above `low_id` (everything else 0).
    /// Pre-penalty the argmax is `high_id`; once `high_id` is in the
    /// repetition-penalty context its positive logit is divided down
    /// below `low_id`, flipping the argmax to `low_id`. Whether that flip
    /// happens at the FIRST decode sample is exactly the loop-order
    /// question the test pins.
    struct TieStep {
        vocab: i64,
        high_id: u32,
        high_logit: f32,
        low_id: u32,
        low_logit: f32,
    }

    impl DecodeStep for TieStep {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            let mut v = vec![0.0f32; self.vocab as usize];
            v[self.high_id as usize] = self.high_logit;
            v[self.low_id as usize] = self.low_logit;
            Ok((MxArray::from_float32(&v, &[1, self.vocab])?, false))
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            MxArray::async_eval_arrays(&[next_token]);
            if budget_forced {
                logits.eval();
            }
        }
    }

    /// Greedy (T=0) params from a default `ChatConfig` plus overrides.
    fn greedy_params(mutate: impl FnOnce(&mut ChatConfig)) -> ChatParams {
        let mut cfg = ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            temperature: Some(0.0),
            ..Default::default()
        };
        mutate(&mut cfg);
        extract_chat_params(&cfg)
    }

    struct LoopOutcome {
        generated: Vec<u32>,
        finish_reason: String,
    }

    /// Drive `run_decode_loop` non-streaming with a fresh profiler /
    /// stream and return the committed tokens + finish reason.
    fn drive<S: DecodeStep>(
        step: &mut S,
        first_token: u32,
        params: &ChatParams,
        tracker: &mut ReasoningTracker,
        max_new_tokens: i32,
        eos_id: u32,
        extra_eos_ids: &[u32],
    ) -> Result<LoopOutcome> {
        drive_with_observer(
            step,
            first_token,
            params,
            tracker,
            max_new_tokens,
            eos_id,
            extra_eos_ids,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_with_observer<S: DecodeStep>(
        step: &mut S,
        first_token: u32,
        params: &ChatParams,
        tracker: &mut ReasoningTracker,
        max_new_tokens: i32,
        eos_id: u32,
        extra_eos_ids: &[u32],
        turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
    ) -> Result<LoopOutcome> {
        let y = MxArray::from_int32(&[first_token as i32], &[1])?;
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let generation_stream = Stream::generation();

        run_decode_loop(
            step,
            DecodeLoopArgs {
                y,
                params,
                reasoning_tracker: tracker,
                profiler: &mut profiler,
                max_new_tokens,
                eos_id,
                extra_eos_ids,
                eos_before_emit: false,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag: None,
                turn_token_observer,
            },
            None,
        )?;

        // The loop must keep token_history in lockstep with
        // generated_tokens (same pushes, same order).
        assert_eq!(token_history, generated_tokens);

        Ok(LoopOutcome {
            generated: generated_tokens,
            finish_reason,
        })
    }

    #[test]
    fn stops_at_eos_with_finish_reason_stop() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![7], 16);

        let out = drive(&mut step, 3, &params, &mut tracker, 10, 7, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        // Step 0 commits the prefill token (3); the scripted forward
        // produced EOS (7) which step 1 commits, then stops.
        assert_eq!(out.generated, vec![3, 7]);
        assert_eq!(out.finish_reason, "stop");
    }

    #[test]
    fn repetition_cutoff_triggers() {
        // max_consecutive_tokens = 3: three identical commits trip the
        // consecutive-token detector.
        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(3);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![5], 16);

        let out = drive(&mut step, 5, &params, &mut tracker, 20, 7, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated, vec![5, 5, 5]);
        assert_eq!(out.finish_reason, "repetition");
    }

    #[test]
    fn thinking_budget_is_exact_including_initial_sample() {
        // End "\n</think>" = [8, 9].
        for budget in [0, 1, 2, 3, 16] {
            let params = greedy_params(|cfg| {
                cfg.max_consecutive_tokens = Some(0);
                cfg.max_ngram_repeats = Some(0);
            });
            let mut tracker = ReasoningTracker::new(true, Some(budget), &[8, 9]);
            let mut step = MockStep::new(vec![5], 16);
            let out = drive(&mut step, 4, &params, &mut tracker, budget + 4, 7, &[])
                .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
            let b = budget as usize;
            assert_eq!(&out.generated[b..b + 2], &[8, 9], "budget {budget}");
            for id in [8, 9] {
                assert_eq!(out.generated.iter().filter(|&&t| t == id).count(), 1);
            }
            assert_eq!(out.generated.len(), b + 4);
            assert_eq!(out.finish_reason, "length");
            assert_eq!(tracker.outcome().tokens, budget as u32 + 1);
        }
    }

    /// A model whose next token is a function of its input: a thought of 100
    /// distinct tokens (10..110) runs into a 300-token cycle (200..500); after
    /// the close (9) it answers 150, then the EOS 7.
    struct LoopingStep;

    impl LoopingStep {
        const VOCAB: i64 = 512;

        fn next(token: u32) -> u32 {
            match token {
                9 => 150,
                150 => 7,
                109 | 499 => 200,
                token => token + 1,
            }
        }
    }

    impl DecodeStep for LoopingStep {
        fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
            let input = input_ids.item_at_int32(0)? as u32;
            let mut v = vec![0.0f32; Self::VOCAB as usize];
            v[Self::next(input) as usize] = 10.0;
            Ok((MxArray::from_float32(&v, &[1, Self::VOCAB])?, false))
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            MxArray::async_eval_arrays(&[next_token]);
            if budget_forced {
                logits.eval();
            }
        }
    }

    #[test]
    fn a_looping_thought_is_closed_with_the_end_and_answered() {
        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::guarded(true, None, &[3, 4, 9], true);
        let out = drive(&mut LoopingStep, 10, &params, &mut tracker, 1000, 7, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
        let thought: Vec<u32> = (10..110)
            .chain((0..).flat_map(|_| 200..500))
            .take(764)
            .collect();
        assert_eq!(&out.generated[..764], thought.as_slice());
        assert_eq!(&out.generated[764..], &[3, 4, 9, 150, 7]);
        assert_eq!(out.finish_reason, "stop");
        let outcome = tracker.outcome();
        assert_eq!(
            outcome.close,
            Some(mlx_core::engine::penalties::ReasoningClose::Cycle)
        );
        assert_eq!(
            (outcome.cut_at, outcome.cycle_period),
            (Some(764), Some(300))
        );
        assert_eq!(outcome.tokens, 764 + 3 - 1);

        // Guard off: the same model loops to the output limit.
        let mut off = ReasoningTracker::guarded(true, None, &[3, 4, 9], false);
        let out = drive(&mut LoopingStep, 10, &params, &mut off, 1000, 7, &[]).unwrap();
        let thought: Vec<u32> = (10..110)
            .chain((0..).flat_map(|_| 200..500))
            .take(1000)
            .collect();
        assert_eq!(out.generated, thought);
        assert_eq!(out.finish_reason, "length");
    }

    #[test]
    fn thinking_budget_preserves_natural_close() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(true, Some(16), &[9]);
        let mut step = MockStep::new(vec![9, 5], 16);
        let out = drive(&mut step, 4, &params, &mut tracker, 6, 7, &[]).unwrap();
        assert_eq!(out.generated, vec![4, 9, 5, 5, 5, 5]);
        assert_eq!(tracker.outcome().tokens, 1);
    }

    #[test]
    fn long_run_completes_through_cache_clear_cadence() {
        // >300 steps so the every-256-step `clear_cache` branch (the
        // FLAT `DecodeStep::maintain_cache` default) executes at least
        // once. Cutoffs disabled so the constant script can't trip them.
        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![1], 16);

        let out = drive(&mut step, 1, &params, &mut tracker, 400, 15, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated.len(), 400);
        assert!(out.generated.iter().all(|&t| t == 1));
        assert_eq!(out.finish_reason, "length");
        // Last iteration skips the pipelined forward (step+1 == max).
        assert_eq!(step.forward_calls, 399);
    }

    #[test]
    fn maintain_cache_default_clears_without_synchronize() {
        // Proves the FLAT `DecodeStep::maintain_cache` default cadence
        // (crates/mlx-core/src/engine/backend.rs) fires `clear_cache`
        // and NEVER `synchronize` — the redundant-stall this fix
        // removes. Thread-local counters (`array::memory`) so this is
        // race-free against other tests running concurrently.
        use mlx_core::array::memory::{
            TEST_CLEAR_CACHE_CALLS, TEST_SOFT_TRIM_CALLS, TEST_SYNCHRONIZE_CALLS,
        };

        TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
        TEST_CLEAR_CACHE_CALLS.with(|c| c.set(0));
        TEST_SOFT_TRIM_CALLS.with(|c| c.set(0));

        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![1], 16);

        // >256 steps so the cadence branch fires at least once.
        drive(&mut step, 1, &params, &mut tracker, 300, 15, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(
            TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
            0,
            "FLAT maintain_cache default must not call the stream-less \
             mlx_synchronize — see mlx_core::stream::StreamContext (the \
             generation stream is not the default stream at this point)"
        );
        assert_eq!(
            TEST_CLEAR_CACHE_CALLS.with(|c| c.get()),
            0,
            "FLAT maintain_cache default must not call nuclear clear_cache on Metal or CUDA"
        );
        assert!(
            TEST_SOFT_TRIM_CALLS.with(|c| c.get()) >= 1,
            "FLAT maintain_cache default should run soft-trim on the 256-step cadence"
        );
    }

    // ---- streaming ----

    /// Recording sink — collects every chunk the loop emits.
    struct RecSink {
        chunks: Mutex<Vec<ChatStreamChunk>>,
    }

    impl ChunkSink for RecSink {
        fn send(&self, chunk: Result<ChatStreamChunk>) {
            if let (Ok(c), Ok(mut v)) = (chunk, self.chunks.lock()) {
                v.push(c);
            }
        }
    }

    /// Word-level tokenizer over a tiny fixed vocab so the
    /// DecodeStream produces deterministic per-token text
    /// (space-joined words; ids 0..=5). Built via the standard
    /// tokenizer.json deserialization path (the builder API requires
    /// tokenizers' internal AHashMap, which is not re-exported).
    fn tiny_tokenizer() -> tokenizers::Tokenizer {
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
                    "t0": 0,
                    "t1": 1,
                    "end": 2,
                    "c3": 3,
                    "c4": 4,
                    "eos": 5,
                    "<unk>": 6
                },
                "unk_token": "<unk>"
            }
        }"#;
        tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .unwrap_or_else(|e| panic!("tiny tokenizer build failed: {e}"))
    }

    #[test]
    fn streaming_suppresses_reasoning_chunks_but_detokenization_advances() {
        const THINK_END: u32 = 2;
        const EOS: u32 = 5;
        // include_reasoning = false → reasoning deltas (incl. the
        // `</think>` closer) must be suppressed while the DecodeStream
        // still sees every token.
        let params = greedy_params(|cfg| {
            cfg.include_reasoning = Some(false);
        });
        let mut tracker = ReasoningTracker::new(true, None, &[THINK_END]);
        let mut step = MockStep::new(vec![1, THINK_END, 3, 4, EOS], 7);

        let tokenizer = tiny_tokenizer();
        let mut decode_stream =
            mlx_core::tokenizer::Qwen3DecodeStream::Hf(tokenizer.decode_stream(true));
        let sink = RecSink {
            chunks: Mutex::new(Vec::new()),
        };
        let cancelled = AtomicBool::new(false);
        let mut streamed_text_len = 0usize;
        let mut last_is_reasoning = false;
        let mut emitter = DefaultStreamEmitter;

        let y = MxArray::from_int32(&[0], &[1]).unwrap_or_else(|e| panic!("{}", e.reason));
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let generation_stream = Stream::generation();

        run_decode_loop(
            &mut step,
            DecodeLoopArgs {
                y,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: 10,
                eos_id: EOS,
                extra_eos_ids: &[],
                eos_before_emit: false,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag: Some(&cancelled),
                turn_token_observer: None,
            },
            Some(StreamingCtx {
                callback: &sink,
                cancelled: &cancelled,
                decode_stream: &mut decode_stream,
                tokenizer: (&tokenizer).into(),
                streamed_text_len: &mut streamed_text_len,
                last_is_reasoning: &mut last_is_reasoning,
                emitter: &mut emitter,
            }),
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        // Committed: prefill token 0 (reasoning), 1 (reasoning),
        // 2 (</think>, still reasoning), 3 + 4 (content), 5 (eos).
        assert_eq!(generated_tokens, vec![0, 1, THINK_END, 3, 4, EOS]);
        assert_eq!(finish_reason, "stop");
        assert!(!last_is_reasoning);

        // Only the 3 content tokens were emitted; all tagged
        // is_reasoning == Some(false).
        let chunks = sink
            .chunks
            .lock()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"));
        let sent: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(sent, vec![" c3", " c4", " eos"]);
        assert!(chunks.iter().all(|c| c.is_reasoning == Some(false)));

        // Detokenization advanced through the SUPPRESSED tokens too:
        // streamed_text_len covers the full decoded text, not just the
        // emitted chunks.
        let full_text = "t0 t1 end c3 c4 eos";
        assert_eq!(streamed_text_len, full_text.len());
        let sent_len: usize = chunks.iter().map(|c| c.text.len()).sum();
        assert!(
            sent_len < streamed_text_len,
            "suppressed reasoning text must still advance the detok cursor \
             (sent {sent_len} vs advanced {streamed_text_len})"
        );
    }

    #[test]
    fn streaming_emits_reasoning_chunks_when_included() {
        const THINK_END: u32 = 2;
        const EOS: u32 = 5;
        // include_reasoning defaults to true → every delta is emitted,
        // reasoning ones tagged is_reasoning == Some(true).
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(true, None, &[THINK_END]);
        let mut step = MockStep::new(vec![1, THINK_END, 3, EOS], 7);

        let tokenizer = tiny_tokenizer();
        let mut decode_stream =
            mlx_core::tokenizer::Qwen3DecodeStream::Hf(tokenizer.decode_stream(true));
        let sink = RecSink {
            chunks: Mutex::new(Vec::new()),
        };
        let cancelled = AtomicBool::new(false);
        let mut streamed_text_len = 0usize;
        let mut last_is_reasoning = false;
        let mut emitter = DefaultStreamEmitter;

        let y = MxArray::from_int32(&[0], &[1]).unwrap_or_else(|e| panic!("{}", e.reason));
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let generation_stream = Stream::generation();

        run_decode_loop(
            &mut step,
            DecodeLoopArgs {
                y,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: 10,
                eos_id: EOS,
                extra_eos_ids: &[],
                eos_before_emit: false,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag: Some(&cancelled),
                turn_token_observer: None,
            },
            Some(StreamingCtx {
                callback: &sink,
                cancelled: &cancelled,
                decode_stream: &mut decode_stream,
                tokenizer: (&tokenizer).into(),
                streamed_text_len: &mut streamed_text_len,
                last_is_reasoning: &mut last_is_reasoning,
                emitter: &mut emitter,
            }),
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(generated_tokens, vec![0, 1, THINK_END, 3, EOS]);
        let chunks = sink
            .chunks
            .lock()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"));
        // One chunk per committed token; reasoning tagging flips after
        // the `</think>` closer (which itself is reasoning).
        let tags: Vec<Option<bool>> = chunks.iter().map(|c| c.is_reasoning).collect();
        assert_eq!(
            tags,
            vec![Some(true), Some(true), Some(true), Some(false), Some(false)]
        );
        let sent_len: usize = chunks.iter().map(|c| c.text.len()).sum();
        assert_eq!(sent_len, streamed_text_len);
    }

    /// Stepper that flips a shared cancellation flag DURING a forward —
    /// i.e. AFTER the loop's pre-forward cancellation snapshot is taken
    /// but BEFORE the streaming emit-check runs. Used to pin origin/main
    /// streaming-cancel parity: the emit block must REUSE the pre-forward
    /// snapshot (NOT re-read fresh), so a cancel that lands during this
    /// iteration's forward is acted on at the NEXT iteration's top —
    /// exactly like origin/main's paged loop, whose single cancel check
    /// runs at the iteration top with its forward LAST.
    ///
    /// `forward` argmax-scripts like `MockStep`; on the
    /// `flip_on_forward`-th forward call (1-indexed) it stores `true`
    /// into `cancel` BEFORE returning the logits, so the cancel becomes
    /// visible only after that step's forward — exactly the
    /// "cancel arrives during the forward" race.
    struct CancelDuringForwardStep<'a> {
        script: Vec<u32>,
        vocab: i64,
        forward_calls: usize,
        cancel: &'a AtomicBool,
        flip_on_forward: usize,
    }

    impl DecodeStep for CancelDuringForwardStep<'_> {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            let idx = self.forward_calls.min(self.script.len().saturating_sub(1));
            self.forward_calls += 1;
            // Flip the shared cancel flag mid-forward (after the loop's
            // pre-forward snapshot, before the emit-check). The
            // 1-indexed Nth forward corresponds to step_idx N-1.
            if self.forward_calls == self.flip_on_forward {
                self.cancel
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let target = self.script[idx] as usize;
            let mut v = vec![0.0f32; self.vocab as usize];
            v[target] = 10.0;
            Ok((MxArray::from_float32(&v, &[1, self.vocab])?, false))
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            MxArray::async_eval_arrays(&[next_token]);
            if budget_forced {
                logits.eval();
            }
        }
    }

    /// Streaming-cancellation origin/main-parity lock — PASSES with the
    /// snapshot reuse, FAILS on a fresh re-read. The emit block reuses the
    /// pre-forward `cancelled` snapshot, so a cancel arriving DURING a
    /// forward suppresses the NEXT step's emit (this step's token was
    /// already committed and is still streamed), matching origin/main's
    /// paged loop, whose single cancel check runs at the iteration top
    /// with its forward LAST and whose post-loop residual re-streams
    /// `decode(generated_tokens)`.
    ///
    /// Timeline (prefill seed id 1; script 3,4; eos id 5 never hit;
    /// `flip_on_forward = 2` → cancel flips during step_idx 1's forward).
    /// step_idx 0 commits 1, snapshot=false → forward #1 (→ 3), emits
    /// "t1". step_idx 1 commits 3, snapshot=false (cancel not yet set) →
    /// forward #2 flips cancel=true (→ 4); the emit-check reuses that
    /// false snapshot → emits " c3" and continues. step_idx 2 commits 4,
    /// its snapshot now reads true → `is_terminal` skips the forward and
    /// the emit-check breaks "cancelled" WITHOUT emitting token 4
    /// per-token. Emitted == ["t1", " c3"]; `generated_tokens` == [1,3,4]
    /// (token 4 IS committed — origin/main's residual would re-stream it).
    ///
    /// A FRESH re-read would instead read true inside step_idx 1's
    /// emit-check, breaking there with emitted == ["t1"] and
    /// `generated_tokens` == [1,3] — one token short of origin/main in
    /// BOTH the stream and the committed set. Both variants finish
    /// "cancelled". Deterministic (T=0 argmax, no early EOS/repetition,
    /// thinking disabled so no suppression).
    #[test]
    fn streaming_cancel_during_forward_emits_current_token_then_breaks_next_step_matching_main() {
        const EOS: u32 = 5; // not in the committed sequence
        let params = greedy_params(|_| {});
        // Thinking disabled: every emitted token flows through (no
        // reasoning suppression confounds the emitted set).
        let mut tracker = ReasoningTracker::new(false, None, &[]);

        // ONE atomic, shared by both the stepper (which flips it) and the
        // StreamingCtx (which the loop reads). Two shared &AtomicBool
        // borrows of the same atomic are fine; store-through-& is allowed.
        let cancelled = AtomicBool::new(false);
        let mut step = CancelDuringForwardStep {
            script: vec![3, 4],
            vocab: 7,
            forward_calls: 0,
            cancel: &cancelled,
            // Flip during the 2nd forward == step_idx 1's forward.
            flip_on_forward: 2,
        };

        let tokenizer = tiny_tokenizer();
        let mut decode_stream =
            mlx_core::tokenizer::Qwen3DecodeStream::Hf(tokenizer.decode_stream(true));
        let sink = RecSink {
            chunks: Mutex::new(Vec::new()),
        };
        let mut streamed_text_len = 0usize;
        let mut last_is_reasoning = false;
        let mut emitter = DefaultStreamEmitter;

        // Prefill seed id 1 ("t1").
        let y = MxArray::from_int32(&[1], &[1]).unwrap_or_else(|e| panic!("{}", e.reason));
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let generation_stream = Stream::generation();

        run_decode_loop(
            &mut step,
            DecodeLoopArgs {
                y,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: 10,
                eos_id: EOS,
                extra_eos_ids: &[],
                eos_before_emit: false,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag: Some(&cancelled),
                turn_token_observer: None,
            },
            Some(StreamingCtx {
                callback: &sink,
                cancelled: &cancelled,
                decode_stream: &mut decode_stream,
                tokenizer: (&tokenizer).into(),
                streamed_text_len: &mut streamed_text_len,
                last_is_reasoning: &mut last_is_reasoning,
                emitter: &mut emitter,
            }),
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(finish_reason, "cancelled");

        let chunks = sink
            .chunks
            .lock()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"));
        let sent: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
        // Snapshot reuse: step_idx 1's token (" c3") is committed BEFORE
        // its forward and emitted because the pre-forward snapshot was
        // still false; the loop then breaks at step_idx 2 (whose snapshot
        // reads true) so token 4 is NOT emitted per-token. A fresh re-read
        // would break inside step_idx 1 with emitted == ["t1"] — one token
        // short of origin/main.
        assert_eq!(
            sent,
            vec!["t1", " c3"],
            "snapshot reuse must keep the cancel break on the SAME iteration as \
             origin/main: the step_idx 1 token (committed pre-forward) is still \
             streamed; a fresh re-read would drop it"
        );
        drop(chunks);
        // origin/main token count: token 4 (the post-forward commit the
        // fresh re-read would have dropped) IS in `generated_tokens`, so the
        // post-loop residual flush would re-stream it — the observable
        // total-streamed-text contract.
        assert_eq!(
            generated_tokens,
            vec![1, 3, 4],
            "the post-forward token (4) must be committed (origin/main count); the \
             fresh re-read would have produced [1, 3]"
        );
    }

    /// H2 — NON-streaming turns poll the SAME per-step snapshot via
    /// `DecodeLoopArgs::cancel_flag` and break with finish_reason
    /// "cancelled". Same cancel-during-forward timeline as the streaming
    /// parity test above, minus the StreamingCtx: the flag flips during
    /// step_idx 1's forward, so step_idx 2's snapshot observes it and
    /// the sync `else if cancelled` break fires (token 4 committed, no
    /// further forward). A control drive with `cancel_flag: None` proves
    /// the loop stays uncancellable without the threaded flag (named
    /// mutation: dropping the non-streaming break leaves the cancelled
    /// drive exiting "length" via the pipelined-`None` fall-out).
    #[test]
    fn nonstreaming_cancel_flag_breaks_with_finish_reason_cancelled() {
        const EOS: u32 = 5; // never sampled
        let params = greedy_params(|_| {});

        let run = |wire_flag: bool| -> (Vec<u32>, String) {
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let cancelled = AtomicBool::new(false);
            let mut step = CancelDuringForwardStep {
                script: vec![3, 4],
                vocab: 7,
                forward_calls: 0,
                cancel: &cancelled,
                flip_on_forward: 2,
            };

            let y = MxArray::from_int32(&[1], &[1]).unwrap_or_else(|e| panic!("{}", e.reason));
            let mut profiler = DecodeProfiler::new("test", "mock");
            let mut generated_tokens: Vec<u32> = Vec::new();
            let mut token_history: Vec<u32> = Vec::new();
            let mut finish_reason = String::from("length");
            let mut first_token_instant: Option<std::time::Instant> = None;
            let generation_stream = Stream::generation();

            run_decode_loop(
                &mut step,
                DecodeLoopArgs {
                    y,
                    params: &params,
                    reasoning_tracker: &mut tracker,
                    profiler: &mut profiler,
                    max_new_tokens: 6,
                    eos_id: EOS,
                    extra_eos_ids: &[],
                    eos_before_emit: false,
                    generated_tokens: &mut generated_tokens,
                    token_history: &mut token_history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_token_instant,
                    report_perf: false,
                    generation_stream,
                    cancel_flag: wire_flag.then_some(&cancelled),
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
            (generated_tokens, finish_reason)
        };

        // Wired flag: cancel observed at step_idx 2's snapshot → break
        // "cancelled" with the post-forward token (4) committed.
        let (generated, finish) = run(true);
        assert_eq!(finish, "cancelled");
        assert_eq!(generated, vec![1, 3, 4]);

        // Control (no flag threaded — non-chat drivers): the flip is
        // invisible, the drive runs its full budget and exits "length".
        let (generated, finish) = run(false);
        assert_eq!(finish, "length");
        assert_eq!(generated.len(), 6);
    }

    // ---- optional hook seams ----

    /// Drive `run_decode_loop` in streaming mode with a caller-supplied
    /// emitter / ordering knob / pre-set cancellation, returning the
    /// committed tokens, finish reason, and emitted chunks.
    #[allow(clippy::too_many_arguments)]
    fn drive_streaming<S: DecodeStep>(
        step: &mut S,
        first_token: u32,
        params: &ChatParams,
        tracker: &mut ReasoningTracker,
        eos_id: u32,
        extra_eos_ids: &[u32],
        eos_before_emit: bool,
        emitter: &mut dyn StreamEmitter,
        turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
        cancelled_pre_set: bool,
    ) -> (Vec<u32>, String, Vec<ChatStreamChunk>) {
        let tokenizer = tiny_tokenizer();
        let mut decode_stream =
            mlx_core::tokenizer::Qwen3DecodeStream::Hf(tokenizer.decode_stream(true));
        let sink = RecSink {
            chunks: Mutex::new(Vec::new()),
        };
        let cancelled = AtomicBool::new(cancelled_pre_set);
        let mut streamed_text_len = 0usize;
        let mut last_is_reasoning = false;

        let y = MxArray::from_int32(&[first_token as i32], &[1])
            .unwrap_or_else(|e| panic!("{}", e.reason));
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let generation_stream = Stream::generation();

        run_decode_loop(
            step,
            DecodeLoopArgs {
                y,
                params,
                reasoning_tracker: tracker,
                profiler: &mut profiler,
                max_new_tokens: 10,
                eos_id,
                extra_eos_ids,
                eos_before_emit,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag: Some(&cancelled),
                turn_token_observer,
            },
            Some(StreamingCtx {
                callback: &sink,
                cancelled: &cancelled,
                decode_stream: &mut decode_stream,
                tokenizer: (&tokenizer).into(),
                streamed_text_len: &mut streamed_text_len,
                last_is_reasoning: &mut last_is_reasoning,
                emitter,
            }),
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        let chunks = sink
            .chunks
            .into_inner()
            .unwrap_or_else(|e| panic!("sink poisoned: {e}"));
        (generated_tokens, finish_reason, chunks)
    }

    /// D3 — extra stop ids are honored alongside the session EOS with
    /// finish_reason "stop" (Gemma4's config eos set). The session EOS
    /// id itself is NOT in the script, so only the extra set can stop
    /// the run.
    #[test]
    fn stops_on_extra_eos_id_with_finish_reason_stop() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![9], 16);

        let out = drive(&mut step, 3, &params, &mut tracker, 10, 7, &[9, 11])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated, vec![3, 9]);
        assert_eq!(out.finish_reason, "stop");
    }

    /// D3 — the extra stop set covers the FIRST prefill-sampled token
    /// too (the step-0 commit goes through the same in-loop check).
    #[test]
    fn extra_eos_stops_on_first_prefill_sampled_token() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![1], 16);

        let out = drive(&mut step, 9, &params, &mut tracker, 10, 7, &[9])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated, vec![9]);
        assert_eq!(out.finish_reason, "stop");
    }

    /// D10 — default (ChatML) order emits the EOS token's chunk before
    /// stopping; lfm2's eos_before_emit order stops first so the EOS
    /// text never reaches the stream. Token bytes identical either way.
    #[test]
    fn streaming_eos_before_emit_suppresses_eos_chunk() {
        const EOS: u32 = 5;
        for (eos_before_emit, expected_texts) in [
            (false, vec!["t1", " c3", " eos"]),
            (true, vec!["t1", " c3"]),
        ] {
            let params = greedy_params(|_| {});
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = MockStep::new(vec![3, EOS], 7);
            let mut emitter = DefaultStreamEmitter;

            let (generated, finish, chunks) = drive_streaming(
                &mut step,
                1,
                &params,
                &mut tracker,
                EOS,
                &[],
                eos_before_emit,
                &mut emitter,
                None,
                false,
            );

            assert_eq!(
                generated,
                vec![1, 3, EOS],
                "eos_before_emit={eos_before_emit}"
            );
            assert_eq!(finish, "stop", "eos_before_emit={eos_before_emit}");
            let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
            assert_eq!(texts, expected_texts, "eos_before_emit={eos_before_emit}");
        }
    }

    /// The EOS+cancel race: lfm2's order checks the stop set BEFORE the
    /// cancellation flag, so a turn whose token is EOS while cancellation
    /// is pending finishes "stop"; the default order finishes
    /// "cancelled".
    #[test]
    fn streaming_eos_before_emit_wins_eos_cancel_race() {
        const EOS: u32 = 5;
        for (eos_before_emit, expected_finish) in [(false, "cancelled"), (true, "stop")] {
            let params = greedy_params(|_| {});
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = MockStep::new(vec![1], 7);
            let mut emitter = DefaultStreamEmitter;

            let (generated, finish, chunks) = drive_streaming(
                &mut step,
                EOS, // first committed token IS the session EOS
                &params,
                &mut tracker,
                EOS,
                &[],
                eos_before_emit,
                &mut emitter,
                None,
                true, // cancellation already pending
            );

            assert_eq!(generated, vec![EOS]);
            assert_eq!(finish, expected_finish, "eos_before_emit={eos_before_emit}");
            assert!(chunks.is_empty(), "no chunk on either race outcome");
        }
    }

    /// Recording emitter: the loop must route EVERY committed token's
    /// text through the emitter (suppressed/reasoning ones included — the
    /// suppression gate lives in the EMITTER, not the loop), and the sink
    /// only sees what the emitter chooses to send (here: nothing).
    struct RecordingEmitter {
        seen: Vec<(String, bool, bool)>,
        residuals: Vec<String>,
        finished: usize,
    }

    impl StreamEmitter for RecordingEmitter {
        fn on_token_text(
            &mut self,
            token_text: &str,
            is_reasoning: bool,
            include_reasoning: bool,
            _sink: &dyn ChunkSink,
        ) {
            self.seen
                .push((token_text.to_string(), is_reasoning, include_reasoning));
        }

        fn on_residual(
            &mut self,
            residual: &str,
            _is_reasoning: bool,
            _include_reasoning: bool,
            _sink: &dyn ChunkSink,
        ) {
            self.residuals.push(residual.to_string());
        }

        fn finish(&mut self, _result: &ChatResult, _sink: &dyn ChunkSink) {
            self.finished += 1;
        }
    }

    struct StoppingObserver {
        stop_id: u32,
    }

    impl TurnTokenObserver for StoppingObserver {
        fn observe_token_id(&mut self, token_id: u32) -> bool {
            token_id == self.stop_id
        }
    }

    #[test]
    fn turn_observer_stops_streaming_before_the_next_forward() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![3, 4], 7);
        let mut emitter = DefaultStreamEmitter;

        let (generated, finish, chunks) = drive_streaming(
            &mut step,
            1,
            &params,
            &mut tracker,
            5,
            &[],
            false,
            &mut emitter,
            Some(Box::new(StoppingObserver { stop_id: 3 })),
            false,
        );

        assert_eq!(generated, vec![1, 3]);
        assert_eq!(finish, "stop");
        assert_eq!(step.forward_calls, 1, "no forward after observer stop");
        let texts: Vec<&str> = chunks.iter().map(|chunk| chunk.text.as_str()).collect();
        assert_eq!(texts, vec!["t1", " c3"]);
    }

    #[test]
    fn turn_observer_stops_synchronous_before_the_next_forward() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = MockStep::new(vec![3, 4], 7);

        let out = drive_with_observer(
            &mut step,
            1,
            &params,
            &mut tracker,
            10,
            5,
            &[],
            Some(Box::new(StoppingObserver { stop_id: 3 })),
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated, vec![1, 3]);
        assert_eq!(out.finish_reason, "stop");
        assert_eq!(step.forward_calls, 1, "no forward after observer stop");
    }

    #[test]
    fn custom_emitter_observes_suppressed_tokens_and_owns_the_sink() {
        const THINK_END: u32 = 2;
        const EOS: u32 = 5;
        // include_reasoning = false: the DEFAULT emitter would suppress
        // the reasoning deltas; a custom emitter must still observe
        // them (Gemma4's parser needs every byte).
        let params = greedy_params(|cfg| {
            cfg.include_reasoning = Some(false);
        });
        let mut tracker = ReasoningTracker::new(true, None, &[THINK_END]);
        let mut step = MockStep::new(vec![1, THINK_END, 3, EOS], 7);
        let mut emitter = RecordingEmitter {
            seen: Vec::new(),
            residuals: Vec::new(),
            finished: 0,
        };

        let (generated, finish, chunks) = drive_streaming(
            &mut step,
            0,
            &params,
            &mut tracker,
            EOS,
            &[],
            false,
            &mut emitter,
            None,
            false,
        );

        assert_eq!(generated, vec![0, 1, THINK_END, 3, EOS]);
        assert_eq!(finish, "stop");
        // One on_token_text per committed token, reasoning tags intact,
        // the turn's include_reasoning threaded through.
        let texts: Vec<&str> = emitter.seen.iter().map(|(t, _, _)| t.as_str()).collect();
        assert_eq!(texts, vec!["t0", " t1", " end", " c3", " eos"]);
        let tags: Vec<bool> = emitter.seen.iter().map(|(_, r, _)| *r).collect();
        assert_eq!(tags, vec![true, true, true, false, false]);
        assert!(emitter.seen.iter().all(|(_, _, inc)| !inc));
        // The emitter sent nothing — the loop must not bypass it.
        assert!(chunks.is_empty(), "loop bypassed the emitter: {chunks:?}");
        // The loop never calls on_residual/finish (those are the
        // session core's post-loop responsibilities).
        assert!(emitter.residuals.is_empty());
        assert_eq!(emitter.finished, 0);
    }

    /// vLLM penalty-alignment regression. The just-emitted token must be
    /// in the penalty context when sampling the NEXT token (vLLM appends
    /// each sampled token to the live output list BEFORE the next step's
    /// penalty: gpu_model_runner.py:3691 -> sampler.py:408 ->
    /// apply_penalties).
    ///
    /// Setup: the prefill seed `y == HIGH` (HIGH is NOT in the prompt —
    /// the `drive` helper starts with an EMPTY token_history). Every
    /// decode `forward` returns a near-tie `HIGH=10.0`, `LOW=8.0`. With
    /// `repetition_penalty = 2.0`, the loop pushes HIGH into
    /// token_history at the loop TOP, so the step-0 `apply_all_penalties`
    /// divides HIGH's logit (10.0 -> 5.0) and LOW (8.0, un-penalized)
    /// wins -> the 2nd committed token is LOW.
    ///
    /// Pushing at the loop BOTTOM instead would leave token_history EMPTY
    /// at the step-0 sample -> no penalty applied -> HIGH (10.0 > 8.0)
    /// wins -> the 2nd token would be HIGH. The single assertion
    /// (`generated[1] == LOW`) therefore distinguishes the two loop
    /// orderings. Deterministic (T=0 argmax).
    #[test]
    fn just_emitted_token_is_in_next_penalty_context_vllm_aligned() {
        const HIGH: u32 = 4; // prefill seed + pre-penalty argmax
        const LOW: u32 = 9; // wins once HIGH is penalized
        const EOS: u32 = 1; // distinct from HIGH/LOW; never sampled

        // repetition_penalty 2.0 (the only non-default penalty); cutoffs
        // OFF so the constant near-tie can't trip them. budget 2 so the
        // loop commits exactly [HIGH, LOW] then stops on the pipelined
        // None.
        let params = greedy_params(|cfg| {
            cfg.repetition_penalty = Some(2.0);
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = TieStep {
            vocab: 16,
            high_id: HIGH,
            high_logit: 10.0,
            low_id: LOW,
            low_logit: 8.0,
        };

        let y =
            MxArray::from_int32(&[HIGH as i32], &[1]).unwrap_or_else(|e| panic!("{}", e.reason));
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let generation_stream = Stream::generation();

        run_decode_loop(
            &mut step,
            DecodeLoopArgs {
                y,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: 2,
                eos_id: EOS,
                extra_eos_ids: &[],
                eos_before_emit: false,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream,
                cancel_flag: None,
                turn_token_observer: None,
            },
            None,
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        // Step 0 commits the prefill seed HIGH; step 1 commits LOW (HIGH
        // penalized out of the running). A bottom-push loop would produce
        // [HIGH, HIGH].
        assert_eq!(
            generated_tokens,
            vec![HIGH, LOW],
            "the just-emitted HIGH must be in the next sample's penalty context \
             (vLLM-aligned): with repetition_penalty it is divided down and LOW wins; \
             a bottom-push loop would leave HIGH out of context, so HIGH would repeat"
        );
        // token_history stays in lockstep with the output stream.
        assert_eq!(token_history, generated_tokens);
    }

    // ---- submit-ahead (lazy-token pipelined) arm ----

    /// Pipelined-capable stepper: same scripted argmax as [`MockStep`],
    /// but opts into the submit-ahead arm. Each `forward_with_lazy_token`
    /// pushes a `None` placeholder onto `records`; `commit_lazy_token`
    /// patches the tail; `rollback_lazy_step` pops it — the K2 adapter
    /// contract (`record_placeholder_token` / `patch_last_recorded_token`
    /// / `rollback_last_tokens`). `ledger` captures the per-iteration
    /// call order for the assertions.
    struct PipelinedMockStep {
        inner: MockStep,
        records: Vec<Option<u32>>,
        ledger: Vec<&'static str>,
        /// When `Some(n)`, the Nth `forward_with_lazy_token` call (0-based)
        /// rolls its placeholder back and returns `Err` — modeling the
        /// stepper error contract ("an `Err` return leaves no pending
        /// speculative state") that the loop's `spec_err` recovery leans on.
        fail_lazy_forward_at: Option<usize>,
    }

    impl PipelinedMockStep {
        fn new(script: Vec<u32>, vocab: i64) -> Self {
            Self {
                inner: MockStep::new(script, vocab),
                records: Vec::new(),
                ledger: Vec::new(),
                fail_lazy_forward_at: None,
            }
        }
    }

    impl DecodeStep for PipelinedMockStep {
        fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
            self.ledger.push("forward");
            self.inner.forward(input_ids)
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            self.inner.eval_step(next_token, logits, budget_forced);
        }

        fn supports_token_pipeline(&self) -> bool {
            true
        }

        fn forward_with_lazy_token(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
            self.ledger.push("lazy_forward");
            self.records.push(None);
            if self.fail_lazy_forward_at == Some(self.records.len() - 1) {
                // Contract: self-rollback the placeholder, then Err.
                self.records.pop();
                return Err(Error::from_reason("injected speculative forward failure"));
            }
            self.inner.forward(input_ids)
        }

        fn commit_lazy_token(&mut self, token_id: u32) -> Result<()> {
            self.ledger.push("commit");
            match self.records.last_mut() {
                Some(slot) if slot.is_none() => {
                    *slot = Some(token_id);
                    Ok(())
                }
                _ => Err(Error::from_reason(
                    "commit_lazy_token without a pending placeholder",
                )),
            }
        }

        fn rollback_lazy_step(&mut self) -> Result<()> {
            self.ledger.push("rollback");
            self.records
                .pop()
                .map(|_| ())
                .ok_or_else(|| Error::from_reason("rollback_lazy_step with no recorded step"))
        }
    }

    #[test]
    fn stochastic_pipeline_preserves_serial_rng_after_terminal_steps() {
        fn run<S: DecodeStep>(
            step: &mut S,
            stop: &str,
            params: &ChatParams,
        ) -> (Vec<u32>, String, Vec<i32>) {
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "rng");
            let mut generated = Vec::new();
            let mut history = Vec::new();
            let mut finish = String::from("length");
            let mut first = None;
            let cancel = AtomicBool::new(stop == "cancelled");
            unsafe { mlx_sys::mlx_seed(0x22_0158) };
            run_decode_loop(
                step,
                DecodeLoopArgs {
                    y: MxArray::from_int32(&[3], &[1]).unwrap(),
                    params,
                    reasoning_tracker: &mut tracker,
                    profiler: &mut profiler,
                    max_new_tokens: 6,
                    eos_id: if stop == "eos" { 7 } else { 15 },
                    extra_eos_ids: if stop == "extra_eos" { &[7] } else { &[] },
                    eos_before_emit: false,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish,
                    first_token_instant: &mut first,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: Some(&cancel),
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();
            assert_eq!(history, generated);
            let probe = MxArray::from_float32(&[0.0; 512], &[32, 16]).unwrap();
            let after = mlx_core::sampling::sample(&probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            (generated, finish, after)
        }
        for stop in ["eos", "extra_eos", "repetition", "cancelled", "length"] {
            let params = greedy_params(|cfg| {
                cfg.temperature = Some(0.7);
                cfg.top_k = Some(1);
                cfg.max_consecutive_tokens = Some(if stop == "repetition" { 3 } else { 0 });
                cfg.max_ngram_repeats = Some(0);
            });
            let mut serial = MockStep::new(vec![7], 16);
            let expected = run(&mut serial, stop, &params);
            let mut capable = PipelinedMockStep::new(vec![7], 16);
            let actual = run(&mut capable, stop, &params);
            assert_eq!(actual, expected, "{stop}");
            assert!(capable.records.is_empty(), "{stop}");
            assert!(
                capable.ledger.iter().all(|entry| *entry == "forward"),
                "{stop}"
            );
            assert_eq!(
                actual.1,
                match stop {
                    "eos" | "extra_eos" => "stop",
                    other => other,
                }
            );
        }
    }

    #[test]
    fn pipeline_gate_matches_sampler_temperature_defaults_and_threshold() {
        for temperature in [
            None,
            Some(0.7),
            Some(0.0),
            Some(1e-7),
            Some(mlx_core::engine::decode::GREEDY_TEMPERATURE_EPS_FOR_TEST as f64),
        ] {
            let params = greedy_params(|cfg| {
                cfg.temperature = temperature;
                cfg.top_k = Some(1);
                cfg.max_consecutive_tokens = Some(0);
                cfg.max_ngram_repeats = Some(0);
            });
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = PipelinedMockStep::new(vec![7], 16);
            drive(&mut step, 3, &params, &mut tracker, 3, 15, &[]).unwrap();
            let greedy = mlx_core::sampling::is_greedy_temperature(temperature.unwrap_or(1.0));
            assert_eq!(step.ledger.contains(&"lazy_forward"), greedy);
        }
        let mut params = greedy_params(|_| {});
        params.sampling_config = None;
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = PipelinedMockStep::new(vec![7], 16);
        drive(&mut step, 3, &params, &mut tracker, 3, 15, &[]).unwrap();
        assert!(!step.ledger.contains(&"lazy_forward"));
    }

    /// Pipelined-arm parity on an EOS exit: the submit-ahead drive
    /// commits the SAME token stream + finish reason as the serial arm,
    /// runs `lazy_forward -> commit` per forwarded step, and rolls the
    /// terminal step's record back — the surviving record set is exactly
    /// the forwarded tokens the serial arm would have recorded (the stop
    /// token's placeholder is committed then rewound: net zero).
    #[test]
    fn pipelined_arm_matches_serial_stream_and_rolls_back_terminal_record() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut baseline = MockStep::new(vec![7], 16);
        let serial = drive(&mut baseline, 3, &params, &mut tracker, 10, 7, &[])
            .unwrap_or_else(|e| panic!("serial loop failed: {}", e.reason));

        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = PipelinedMockStep::new(vec![7], 16);
        let out = drive(&mut step, 3, &params, &mut tracker, 10, 7, &[])
            .unwrap_or_else(|e| panic!("pipelined loop failed: {}", e.reason));

        assert_eq!(serial.generated, vec![3, 7]);
        assert_eq!(out.generated, serial.generated);
        assert_eq!(out.finish_reason, serial.finish_reason);
        // iter 0: lazy_forward -> commit; iter 1 (EOS drain):
        // lazy_forward -> commit -> rollback. The serial `forward` never
        // ran in the pipelined drive.
        assert_eq!(
            step.ledger,
            vec![
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
                "rollback"
            ]
        );
        // Token 3's patched record survives; token 7's was rewound — the
        // record count matches the serial arm's accounting on an EOS exit
        // (the stop token's forward is dropped either way).
        assert_eq!(step.records, vec![Some(3)]);
    }

    /// Length exit: the LAST iteration is gated out of both arms
    /// (`step_idx + 1 < max_new_tokens`), so the pipelined arm runs
    /// `lazy_forward -> commit` on steps 0..max-2 and the final commit
    /// takes the shared no-forward fall-out — no rollback fires because
    /// nothing speculative is in flight at the length break.
    #[test]
    fn pipelined_arm_length_exit_runs_serial_tail() {
        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = PipelinedMockStep::new(vec![9], 16);
        let out = drive(&mut step, 1, &params, &mut tracker, 4, 15, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated, vec![1, 9, 9, 9]);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(
            step.ledger,
            vec![
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
            ]
        );
        // Three forwarded steps recorded + patched; the last committed
        // token (9 at index 3) was never forwarded — the same slot the
        // real paged stepper closes via `materialize_final`.
        assert_eq!(step.records, vec![Some(1), Some(9), Some(9)]);
    }

    /// Per-iteration fallback: a non-default penalty keeps EVERY step of
    /// a capable stepper on the serial arm — `forward` serves each step
    /// (via the `forward_with_token` default) and the lazy
    /// placeholder/commit/rollback seam never fires.
    #[test]
    fn pipelined_gate_falls_back_to_serial_arm_under_penalties() {
        let params = greedy_params(|cfg| {
            cfg.repetition_penalty = Some(2.0);
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = PipelinedMockStep::new(vec![3, 4], 16);
        let out = drive(&mut step, 1, &params, &mut tracker, 4, 15, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.finish_reason, "length");
        assert_eq!(out.generated.len(), 4);
        assert_eq!(
            step.ledger,
            vec!["forward", "forward", "forward"],
            "every step must take the serial arm under a non-default penalty"
        );
        assert!(step.records.is_empty());

        // The serial `MockStep` drive under identical params produces the
        // identical stream — fallback changes mechanics, not results.
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut baseline = MockStep::new(vec![3, 4], 16);
        let serial = drive(&mut baseline, 1, &params, &mut tracker, 4, 15, &[])
            .unwrap_or_else(|e| panic!("serial loop failed: {}", e.reason));
        assert_eq!(out.generated, serial.generated);
    }

    /// Forced tokens THROUGH the pipeline: a budget=1 tracker starts the
    /// cut at iteration 0's `observe_token`; iterations 1 and 2 take the
    /// end's tokens at the loop top and swap the in-flight sample for them
    /// BEFORE the gate runs (a taken token is in flight, nothing waits to be
    /// taken), so the pipelined arm still builds those steps' forwards — and
    /// `commit_lazy_token` patches each placeholder to the FORCED id, not the
    /// discarded sample. Stream + records must equal the serial baseline.
    #[test]
    fn pipelined_arm_commits_forced_token_through_placeholder() {
        const THINK_END: u32 = 9;
        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(true, Some(1), &[8, THINK_END]);
        let mut step = PipelinedMockStep::new(vec![5], 16);
        let out = drive(&mut step, 4, &params, &mut tracker, 6, 7, &[])
            .unwrap_or_else(|e| panic!("pipelined loop failed: {}", e.reason));

        // Serial baseline under an identical tracker.
        let mut tracker = ReasoningTracker::new(true, Some(1), &[8, THINK_END]);
        let mut baseline = MockStep::new(vec![5], 16);
        let serial = drive(&mut baseline, 4, &params, &mut tracker, 6, 7, &[])
            .unwrap_or_else(|e| panic!("serial loop failed: {}", e.reason));

        // The forced end lands at positions 1, 2 (budget 1 trips on the
        // first observed token) in BOTH drives; the discarded speculative
        // samples never reach the output.
        assert_eq!(serial.generated, vec![4, 8, THINK_END, 5, 5, 5]);
        assert_eq!(out.generated, serial.generated);
        assert_eq!(out.finish_reason, serial.finish_reason);
        // Iterations 1 and 2 — the enforced steps — still run
        // lazy_forward -> commit, and their records patch to the FORCED
        // ids, proving the placeholder picked up the enforced tokens.
        assert_eq!(
            step.ledger,
            vec![
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
                "lazy_forward",
                "commit",
            ]
        );
        assert_eq!(
            step.records,
            vec![Some(4), Some(8), Some(THINK_END), Some(5), Some(5)]
        );
    }

    /// Speculative-build failure on a TERMINAL step must not abort a
    /// cleanly-stopping turn: the serial arm never attempts a fallible
    /// forward when the drained token is EOS, so the pipelined arm treats
    /// the failure as never-attempted — `commit` is skipped (the stepper
    /// already self-rolled-back), no `rollback` fires, and the turn still
    /// breaks with finish_reason "stop".
    #[test]
    fn pipelined_spec_err_on_terminal_step_still_stops_cleanly() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        // first_token = EOS: iteration 0 drains a terminal token while its
        // speculative forward fails.
        let mut step = PipelinedMockStep::new(vec![9], 16);
        step.fail_lazy_forward_at = Some(0);
        let out = drive(&mut step, 7, &params, &mut tracker, 5, 7, &[])
            .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));

        assert_eq!(out.generated, vec![7]);
        assert_eq!(out.finish_reason, "stop");
        // lazy_forward ran once and self-rolled-back; no commit/rollback.
        assert_eq!(step.ledger, vec!["lazy_forward"]);
        assert!(step.records.is_empty());
    }

    /// The same failure on a NON-terminal step propagates — the serial
    /// arm's real forward would have errored identically.
    #[test]
    fn pipelined_spec_err_on_nonterminal_step_propagates() {
        let params = greedy_params(|_| {});
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = PipelinedMockStep::new(vec![9], 16);
        step.fail_lazy_forward_at = Some(0);
        let result = drive(&mut step, 3, &params, &mut tracker, 5, 7, &[]);

        let error = match result {
            Ok(_) => panic!("non-terminal speculative failure must propagate"),
            Err(error) => error,
        };
        assert!(
            error
                .reason
                .contains("injected speculative forward failure"),
            "unexpected error: {}",
            error.reason
        );
        assert_eq!(step.ledger, vec!["lazy_forward"]);
        assert!(step.records.is_empty());
    }

    /// Cycles `t1 c3 c4` forever: the turn ends only by its token cap or a stop.
    struct CyclingStep {
        forward_calls: usize,
    }

    impl DecodeStep for CyclingStep {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            let target = [3usize, 4, 1][self.forward_calls % 3];
            self.forward_calls += 1;
            let mut v = vec![0.0f32; 7];
            v[target] = 10.0;
            Ok((MxArray::from_float32(&v, &[1, 7])?, false))
        }
    }

    /// Calls `ChatStreamHandle::stop` on its 20th delta, as the server's stop
    /// match does.
    struct StopAtSink<'a> {
        handle: &'a mlx_core::engine::types::ChatStreamHandle,
        deltas: Mutex<usize>,
    }

    impl ChunkSink for StopAtSink<'_> {
        fn send(&self, chunk: Result<ChatStreamChunk>) {
            let Ok(chunk) = chunk else { return };
            if chunk.done {
                return;
            }
            let mut deltas = self.deltas.lock().unwrap();
            *deltas += 1;
            if *deltas == 20 {
                self.handle.stop();
            }
        }
    }

    /// A stop match at token 20 with a 32,000-token cap ends decode within
    /// one step, and the done chunk reads "stop".
    ///
    /// Mutation: `stop()` sets only the stop bit, not the cancel flag
    /// (decode keeps consuming); the loop runs to the cap.
    #[test]
    fn stop_at_token_20_ends_decode_within_one_step() {
        let (plumbing, mut rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let mut tracker = ReasoningTracker::new(false, None, &[]);
        let mut step = CyclingStep { forward_calls: 0 };
        let tokenizer = tiny_tokenizer();
        let mut decode_stream =
            mlx_core::tokenizer::Qwen3DecodeStream::Hf(tokenizer.decode_stream(true));
        let sink = StopAtSink {
            handle: &plumbing.handle,
            deltas: Mutex::new(0),
        };
        let mut streamed_text_len = 0usize;
        let mut last_is_reasoning = false;
        let mut emitter = DefaultStreamEmitter;
        let y = MxArray::from_int32(&[1], &[1]).unwrap_or_else(|e| panic!("{}", e.reason));
        let mut profiler = DecodeProfiler::new("test", "mock");
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut token_history: Vec<u32> = Vec::new();
        let mut finish_reason = String::from("length");
        let mut first_token_instant: Option<std::time::Instant> = None;
        let cancelled: &AtomicBool = &plumbing.cancelled;
        run_decode_loop(
            &mut step,
            DecodeLoopArgs {
                y,
                params: &params,
                reasoning_tracker: &mut tracker,
                profiler: &mut profiler,
                max_new_tokens: 32_000,
                eos_id: 5,
                extra_eos_ids: &[],
                eos_before_emit: false,
                generated_tokens: &mut generated_tokens,
                token_history: &mut token_history,
                finish_reason: &mut finish_reason,
                first_token_instant: &mut first_token_instant,
                report_perf: false,
                generation_stream: Stream::generation(),
                cancel_flag: Some(cancelled),
                turn_token_observer: None,
            },
            Some(StreamingCtx {
                callback: &sink,
                cancelled,
                decode_stream: &mut decode_stream,
                tokenizer: (&tokenizer).into(),
                streamed_text_len: &mut streamed_text_len,
                last_is_reasoning: &mut last_is_reasoning,
                emitter: &mut emitter,
            }),
        )
        .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
        assert_eq!(*sink.deltas.lock().unwrap(), 20);
        assert!(
            generated_tokens.len() <= 21,
            "decoded {} tokens past a stop at 20",
            generated_tokens.len()
        );
        assert_eq!(finish_reason, "cancelled");
        ChunkSink::send(
            &plumbing.stream_tx,
            Ok(ChatStreamChunk {
                text: String::new(),
                done: true,
                finish_reason: Some(finish_reason),
                tool_calls: None,
                thinking: None,
                thinking_enabled: Some(false),
                num_tokens: Some(generated_tokens.len() as u32),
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
            }),
        );
        let done = rx.try_recv().unwrap().unwrap();
        assert_eq!(done.finish_reason.as_deref(), Some("stop"));
    }

    /// Zero-budget dynamic open-token suppression in [`run_decode_loop`]:
    /// when `ReasoningTracker::suppressed_open_token()` is active, both serial
    /// (`supports_token_pipeline() == false`) and pipelined-capable
    /// (`supports_token_pipeline() == true`) steppers must bypass lazy-token
    /// lookahead and mask the dynamic opener token before sampling.
    #[test]
    fn zero_budget_suppressed_open_token_masks_decode_logits_and_disables_pipeline() {
        use std::sync::Arc;

        use mlx_core::engine::backend::{ThinkEndResolution, ThinkingSetup};

        const VOCAB: i64 = 16;
        const OPEN: u32 = 8;
        const CLOSE: u32 = 9;
        const ANSWER_0: u32 = 10;
        const ANSWER_1: u32 = 11;
        const EOS: u32 = 15;

        struct RankedStep {
            script: Vec<(u32, u32)>,
            cursor: usize,
            supports_pipeline: bool,
            ledger: Vec<&'static str>,
            records: Vec<Option<u32>>,
        }

        impl RankedStep {
            fn next_logits(&mut self) -> Result<(MxArray, bool)> {
                let (first, second) = self.script.get(self.cursor).copied().unwrap_or((OPEN, EOS));
                self.cursor += 1;
                let mut v = vec![-100.0f32; VOCAB as usize];
                v[first as usize] = 10.0;
                v[second as usize] = 6.0;
                Ok((MxArray::from_float32(&v, &[1, VOCAB])?, false))
            }
        }

        impl DecodeStep for RankedStep {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.ledger.push("forward");
                self.next_logits()
            }

            fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
                MxArray::async_eval_arrays(&[next_token]);
                if budget_forced {
                    logits.eval();
                }
            }

            fn supports_token_pipeline(&self) -> bool {
                self.supports_pipeline
            }

            fn forward_with_lazy_token(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.ledger.push("lazy_forward");
                self.records.push(None);
                self.next_logits()
            }

            fn commit_lazy_token(&mut self, token_id: u32) -> Result<()> {
                self.ledger.push("commit");
                match self.records.last_mut() {
                    Some(slot) if slot.is_none() => {
                        *slot = Some(token_id);
                        Ok(())
                    }
                    _ => Err(Error::from_reason(
                        "commit_lazy_token without a pending placeholder",
                    )),
                }
            }

            fn rollback_lazy_step(&mut self) -> Result<()> {
                self.ledger.push("rollback");
                self.records
                    .pop()
                    .map(|_| ())
                    .ok_or_else(|| Error::from_reason("rollback_lazy_step with no recorded step"))
            }
        }

        let params = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        let close = ThinkEndResolution::with_open_token(OPEN, Arc::from([CLOSE]));
        let zero_setup = ThinkingSetup {
            enabled: true,
            budget: Some(0),
            cycle_guard: false,
        };

        for supports_pipeline in [false, true] {
            let mut tracker = ReasoningTracker::from_setup(&zero_setup, &close);
            assert_eq!(tracker.suppressed_open_token(), Some(OPEN));
            let mut step = RankedStep {
                script: vec![(OPEN, ANSWER_1), (OPEN, EOS)],
                cursor: 0,
                supports_pipeline,
                ledger: Vec::new(),
                records: Vec::new(),
            };
            let out = drive(&mut step, ANSWER_0, &params, &mut tracker, 6, EOS, &[])
                .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
            assert_eq!(
                out.generated,
                vec![ANSWER_0, ANSWER_1, EOS],
                "supports_pipeline={supports_pipeline} must mask OPEN and emit #2 answer tokens"
            );
            assert!(!out.generated.contains(&OPEN));
            assert!(!out.generated.contains(&CLOSE));
            assert_eq!(out.finish_reason, "stop");
            assert_eq!(tracker.outcome().tokens, 0);
            assert_eq!(tracker.outcome().close, None);
            assert_eq!(tracker.outcome().cut_at, None);
            assert_eq!(
                step.ledger,
                vec!["forward", "forward"],
                "suppressed open token must keep decode on serial masked path (supports_pipeline={supports_pipeline})"
            );
            assert!(step.records.is_empty());
        }

        // Control: when budget is None (suppression inactive), the pipelined
        // stepper stays on the lazy lookahead path and emits OPEN.
        let open_setup = ThinkingSetup {
            enabled: true,
            budget: None,
            cycle_guard: false,
        };
        let mut tracker = ReasoningTracker::from_setup(&open_setup, &close);
        assert_eq!(tracker.suppressed_open_token(), None);
        let mut step = RankedStep {
            script: vec![(OPEN, ANSWER_1), (OPEN, EOS)],
            cursor: 0,
            supports_pipeline: true,
            ledger: Vec::new(),
            records: Vec::new(),
        };
        let out = drive(&mut step, ANSWER_0, &params, &mut tracker, 3, EOS, &[])
            .unwrap_or_else(|e| panic!("control loop failed: {}", e.reason));
        assert_eq!(out.generated, vec![ANSWER_0, OPEN, OPEN]);
        assert!(step.ledger.contains(&"lazy_forward"));
    }

    // ---- stochastic + presence-bitmap submit-ahead (lazy-token pipelined) arm ----

    struct StochasticSpreadStep {
        vocab: i64,
        forward_calls: usize,
        /// Optional scripted dominant token per call (10.0 logit) to deterministically
        /// hit EOS / repetition boundaries while still exercising stochastic draws.
        forced_peak: Option<Vec<u32>>,
        supports_stochastic_pipeline: bool,
        records: Vec<Option<u32>>,
        ledger: Vec<&'static str>,
        fail_lazy_forward_at: Option<usize>,
    }

    impl StochasticSpreadStep {
        fn new(vocab: i64, forced_peak: Option<Vec<u32>>, supports_stochastic: bool) -> Self {
            Self {
                vocab,
                forward_calls: 0,
                forced_peak,
                supports_stochastic_pipeline: supports_stochastic,
                records: Vec::new(),
                ledger: Vec::new(),
                fail_lazy_forward_at: None,
            }
        }

        fn make_logits(&mut self) -> Result<(MxArray, bool)> {
            let call = self.forward_calls;
            self.forward_calls += 1;
            let mut v = vec![0.0f32; self.vocab as usize];
            if let Some(peaks) = &self.forced_peak {
                let target = peaks[call.min(peaks.len().saturating_sub(1))] as usize;
                v[target] = 10.0;
            } else {
                for (tok, slot) in v.iter_mut().enumerate() {
                    let phase = ((tok + call * 3) % (self.vocab as usize)) as f32;
                    *slot = 1.0 + phase * 0.2;
                }
            }
            Ok((MxArray::from_float32(&v, &[1, self.vocab])?, false))
        }
    }

    impl DecodeStep for StochasticSpreadStep {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            self.ledger.push("forward");
            self.make_logits()
        }

        fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
            MxArray::async_eval_arrays(&[next_token]);
            if budget_forced {
                logits.eval();
            }
        }

        fn supports_token_pipeline(&self) -> bool {
            self.supports_stochastic_pipeline
        }

        fn supports_stochastic_token_pipeline(&self) -> bool {
            self.supports_stochastic_pipeline
        }

        fn forward_with_lazy_token(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            self.ledger.push("lazy_forward");
            self.records.push(None);
            if self.fail_lazy_forward_at == Some(self.records.len() - 1) {
                self.records.pop();
                return Err(Error::from_reason(
                    "injected stochastic speculative forward failure",
                ));
            }
            self.make_logits()
        }

        fn commit_lazy_token(&mut self, token_id: u32) -> Result<()> {
            self.ledger.push("commit");
            match self.records.last_mut() {
                Some(slot) if slot.is_none() => {
                    *slot = Some(token_id);
                    Ok(())
                }
                _ => Err(Error::from_reason(
                    "commit_lazy_token without a pending placeholder",
                )),
            }
        }

        fn rollback_lazy_step(&mut self) -> Result<()> {
            self.ledger.push("rollback");
            self.records
                .pop()
                .map(|_| ())
                .ok_or_else(|| Error::from_reason("rollback_lazy_step with no recorded step"))
        }
    }

    #[test]
    fn rng_state_save_and_restore_preserves_exact_draw_sequence() {
        unsafe { mlx_sys::mlx_seed(0x5eed_cafe) };
        let probe = MxArray::from_float32(&[0.0; 256], &[16, 16]).unwrap();

        let saved = mlx_core::sampling::RngState::save().unwrap();
        let first = mlx_core::sampling::sample(&probe, None)
            .unwrap()
            .to_int32()
            .unwrap()
            .to_vec();
        let _extra = mlx_core::sampling::sample(&probe, None)
            .unwrap()
            .to_int32()
            .unwrap();
        saved.restore();

        let replayed = mlx_core::sampling::sample(&probe, None)
            .unwrap()
            .to_int32()
            .unwrap()
            .to_vec();
        assert_eq!(replayed, first);
    }

    #[test]
    fn stochastic_pipelined_arm_matches_serial_tokens_and_rng_across_stops() {
        fn run<S: DecodeStep>(
            step: &mut S,
            stop: &str,
            params: &ChatParams,
        ) -> (Vec<u32>, String, Vec<i32>) {
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut profiler = DecodeProfiler::new("test", "stoch_pipe");
            let mut generated = Vec::new();
            let mut history = Vec::new();
            let mut finish = String::from("length");
            let mut first = None;
            let cancel = AtomicBool::new(stop == "cancelled");
            unsafe { mlx_sys::mlx_seed(0x3a_2026) };
            run_decode_loop(
                step,
                DecodeLoopArgs {
                    y: MxArray::from_int32(&[3], &[1]).unwrap(),
                    params,
                    reasoning_tracker: &mut tracker,
                    profiler: &mut profiler,
                    max_new_tokens: 6,
                    eos_id: if stop == "eos" { 7 } else { 15 },
                    extra_eos_ids: if stop == "extra_eos" { &[7] } else { &[] },
                    eos_before_emit: false,
                    generated_tokens: &mut generated,
                    token_history: &mut history,
                    finish_reason: &mut finish,
                    first_token_instant: &mut first,
                    report_perf: false,
                    generation_stream: Stream::generation(),
                    cancel_flag: Some(&cancel),
                    turn_token_observer: None,
                },
                None,
            )
            .unwrap();
            assert_eq!(history, generated);
            let probe = MxArray::from_float32(&[0.0; 512], &[32, 16]).unwrap();
            let after = mlx_core::sampling::sample(&probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            (generated, finish, after)
        }

        let metal_ar = mlx_core::sampling::metal_sample_ar_supported();
        for stop in ["eos", "extra_eos", "repetition", "cancelled", "length"] {
            let params = greedy_params(|cfg| {
                cfg.temperature = Some(0.7);
                cfg.top_k = Some(1);
                cfg.top_p = Some(0.95);
                cfg.max_consecutive_tokens = Some(if stop == "repetition" { 3 } else { 0 });
                cfg.max_ngram_repeats = Some(0);
            });
            let mut serial = StochasticSpreadStep::new(16, Some(vec![7]), false);
            let expected = run(&mut serial, stop, &params);
            let mut pipelined = StochasticSpreadStep::new(16, Some(vec![7]), true);
            let actual = run(&mut pipelined, stop, &params);

            assert_eq!(actual, expected, "{stop}");
            if metal_ar {
                assert!(
                    pipelined.ledger.contains(&"lazy_forward"),
                    "{stop}: stochastic pipeline should run on Metal"
                );
                assert_eq!(
                    pipelined.records.len(),
                    actual.0.len().saturating_sub(1),
                    "{stop}: surviving records must match serial forwarded count"
                );
                if stop != "length" {
                    assert_eq!(
                        pipelined.ledger.last(),
                        Some(&"rollback"),
                        "{stop}: terminal step must roll back speculative placeholder"
                    );
                }
            }
        }
    }

    #[test]
    fn stochastic_pipelined_arm_with_presence_penalty_matches_serial() {
        let params = greedy_params(|cfg| {
            cfg.temperature = Some(0.8);
            cfg.top_k = Some(8);
            cfg.top_p = Some(0.95);
            cfg.presence_penalty = Some(1.5);
            cfg.presence_context_size = Some(4);
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });

        let run = |supports_stochastic: bool| {
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = StochasticSpreadStep::new(16, None, supports_stochastic);
            unsafe { mlx_sys::mlx_seed(0x99_1234) };
            let out = drive(&mut step, 2, &params, &mut tracker, 8, 15, &[])
                .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
            let probe = MxArray::from_float32(&[0.0; 256], &[16, 16]).unwrap();
            let after = mlx_core::sampling::sample(&probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            (out.generated, out.finish_reason, after, step)
        };

        let (exp_gen, exp_fin, exp_rng, _) = run(false);
        let (act_gen, act_fin, act_rng, step) = run(true);
        assert_eq!(act_gen, exp_gen);
        assert_eq!(act_fin, exp_fin);
        assert_eq!(act_rng, exp_rng);
        if mlx_core::sampling::metal_sample_ar_supported() {
            // Steps 0..4 fit in presence_context_size=4 (pipelined), steps 4..7 exceed
            // the window and seamlessly fall back to the serial sliding window.
            assert!(step.ledger.contains(&"lazy_forward"));
            assert!(step.ledger.contains(&"forward"));
        }
    }

    #[test]
    fn stochastic_pipelined_arm_respects_thinking_budget_and_spec_err_recovery() {
        let params = greedy_params(|cfg| {
            cfg.temperature = Some(0.7);
            cfg.top_k = Some(4);
            cfg.top_p = Some(0.95);
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });

        // Thinking budget = 2 with 2-token close [8, 9]:
        // step 0 (rem=2) pipelines; step 1 (rem=1) and steps 2-3 (ending=true)
        // stay on serial; step 4 (after close) resumes pipelining.
        let run_budget = |supports_stochastic: bool| {
            let mut tracker = ReasoningTracker::new(true, Some(2), &[8, 9]);
            let mut step = StochasticSpreadStep::new(16, Some(vec![5]), supports_stochastic);
            unsafe { mlx_sys::mlx_seed(0x77_abcd) };
            let out = drive(&mut step, 4, &params, &mut tracker, 7, 15, &[])
                .unwrap_or_else(|e| panic!("loop failed: {}", e.reason));
            let probe = MxArray::from_float32(&[0.0; 256], &[16, 16]).unwrap();
            let after = mlx_core::sampling::sample(&probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            (out.generated, out.finish_reason, after, step)
        };

        let (exp_gen, exp_fin, exp_rng, _) = run_budget(false);
        let (act_gen, act_fin, act_rng, step) = run_budget(true);
        assert_eq!(act_gen, exp_gen);
        assert_eq!(act_fin, exp_fin);
        assert_eq!(act_rng, exp_rng);
        if mlx_core::sampling::metal_sample_ar_supported() {
            assert!(step.ledger.contains(&"lazy_forward"));
            assert!(step.ledger.contains(&"forward"));
        }

        // Speculative error on a terminal EOS step stops cleanly without advancing RNG.
        if mlx_core::sampling::metal_sample_ar_supported() {
            unsafe { mlx_sys::mlx_seed(0x42_9999) };
            let baseline_probe = MxArray::from_float32(&[0.0; 256], &[16, 16]).unwrap();
            let expected_rng = mlx_core::sampling::sample(&baseline_probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();

            unsafe { mlx_sys::mlx_seed(0x42_9999) };
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = StochasticSpreadStep::new(16, Some(vec![5]), true);
            step.fail_lazy_forward_at = Some(0);
            let out = drive(&mut step, 7, &params, &mut tracker, 5, 7, &[])
                .unwrap_or_else(|e| panic!("terminal spec_err must stop cleanly: {}", e.reason));
            assert_eq!(out.generated, vec![7]);
            assert_eq!(out.finish_reason, "stop");
            assert!(step.records.is_empty());
            let actual_rng = mlx_core::sampling::sample(&baseline_probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            assert_eq!(actual_rng, expected_rng);
        }
    }

    /// Non-blocking submit-ahead (`try_forward_with_lazy_token` returning
    /// `Ok(None)` under KV block-boundary pressure):
    /// 1. When the current token `y` is EOS, both greedy and stochastic
    ///    pipelined arms drain `y` and stop cleanly without blocking, waiting,
    ///    recording a placeholder, or calling `forward_with_token`.
    /// 2. When `y` is non-terminal, both arms fall directly into the blocking
    ///    serial `forward_with_token` path for that step and keep pipelining
    ///    enabled for subsequent steps with exact token + RNG parity.
    #[test]
    fn pipelined_declined_forward_stops_cleanly_on_eos_and_falls_back_on_nonterminal() {
        const VOCAB: i64 = 16;
        const EOS: u32 = 7;

        struct DecliningStep {
            vocab: i64,
            forward_calls: usize,
            forced_peak: Option<Vec<u32>>,
            supports_pipeline: bool,
            supports_stochastic: bool,
            decline_at_lazy_call: Option<usize>,
            lazy_attempts: usize,
            forbid_blocking_forward: bool,
            records: Vec<Option<u32>>,
            ledger: Vec<&'static str>,
        }

        impl DecliningStep {
            fn make_logits(&mut self) -> Result<(MxArray, bool)> {
                let call = self.forward_calls;
                self.forward_calls += 1;
                let mut v = vec![0.0f32; self.vocab as usize];
                if let Some(peaks) = &self.forced_peak {
                    let target = peaks[call.min(peaks.len().saturating_sub(1))] as usize;
                    v[target] = 10.0;
                } else {
                    for (tok, slot) in v.iter_mut().enumerate() {
                        let phase = ((tok + call * 3) % (self.vocab as usize)) as f32;
                        *slot = 1.0 + phase * 0.2;
                    }
                }
                Ok((MxArray::from_float32(&v, &[1, self.vocab])?, false))
            }
        }

        impl DecodeStep for DecliningStep {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.ledger.push("forward");
                if self.forbid_blocking_forward {
                    return Err(Error::from_reason(
                        "unexpected blocking forward on terminal token",
                    ));
                }
                self.make_logits()
            }

            fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
                MxArray::async_eval_arrays(&[next_token]);
                if budget_forced {
                    logits.eval();
                }
            }

            fn supports_token_pipeline(&self) -> bool {
                self.supports_pipeline
            }

            fn supports_stochastic_token_pipeline(&self) -> bool {
                self.supports_stochastic
            }

            fn try_forward_with_lazy_token(
                &mut self,
                _input_ids: &MxArray,
            ) -> Result<Option<(MxArray, bool)>> {
                let attempt = self.lazy_attempts;
                self.lazy_attempts += 1;
                if self.decline_at_lazy_call == Some(attempt) {
                    self.ledger.push("try_lazy_declined");
                    return Ok(None);
                }
                self.ledger.push("try_lazy_ok");
                self.records.push(None);
                self.make_logits().map(Some)
            }

            fn commit_lazy_token(&mut self, token_id: u32) -> Result<()> {
                self.ledger.push("commit");
                match self.records.last_mut() {
                    Some(slot) if slot.is_none() => {
                        *slot = Some(token_id);
                        Ok(())
                    }
                    _ => Err(Error::from_reason(
                        "commit_lazy_token without a pending placeholder",
                    )),
                }
            }

            fn rollback_lazy_step(&mut self) -> Result<()> {
                self.ledger.push("rollback");
                self.records
                    .pop()
                    .map(|_| ())
                    .ok_or_else(|| Error::from_reason("rollback_lazy_step with no recorded step"))
            }
        }

        // 1. Greedy EOS at a KV block boundary under pressure: step 1 declines
        //    non-blockingly -> drains EOS -> exits cleanly without ever calling
        //    blocking `forward_with_token` or recording a placeholder.
        let greedy = greedy_params(|cfg| {
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        {
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = DecliningStep {
                vocab: VOCAB,
                forward_calls: 0,
                forced_peak: Some(vec![EOS]),
                supports_pipeline: true,
                supports_stochastic: false,
                decline_at_lazy_call: Some(1),
                lazy_attempts: 0,
                forbid_blocking_forward: true,
                records: Vec::new(),
                ledger: Vec::new(),
            };
            let out = drive(&mut step, 3, &greedy, &mut tracker, 6, EOS, &[])
                .unwrap_or_else(|e| panic!("greedy EOS declined loop failed: {}", e.reason));
            assert_eq!(out.generated, vec![3, EOS]);
            assert_eq!(out.finish_reason, "stop");
            assert_eq!(step.records, vec![Some(3)]);
            assert_eq!(
                step.ledger,
                vec!["try_lazy_ok", "commit", "try_lazy_declined"]
            );
        }

        // 2. Greedy non-terminal decline falls back to blocking `forward` once
        //    and resumes pipelining on the following steps.
        {
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = DecliningStep {
                vocab: VOCAB,
                forward_calls: 0,
                forced_peak: Some(vec![4, EOS]),
                supports_pipeline: true,
                supports_stochastic: false,
                decline_at_lazy_call: Some(0),
                lazy_attempts: 0,
                forbid_blocking_forward: false,
                records: Vec::new(),
                ledger: Vec::new(),
            };
            let out = drive(&mut step, 3, &greedy, &mut tracker, 6, EOS, &[])
                .unwrap_or_else(|e| panic!("greedy fallback loop failed: {}", e.reason));
            assert_eq!(out.generated, vec![3, 4, EOS]);
            assert_eq!(out.finish_reason, "stop");
            assert_eq!(step.records, vec![Some(4)]);
            assert_eq!(
                step.ledger,
                vec![
                    "try_lazy_declined",
                    "forward",
                    "try_lazy_ok",
                    "commit",
                    "try_lazy_ok",
                    "commit",
                    "rollback",
                ]
            );
        }

        if mlx_core::sampling::metal_sample_ar_supported() {
            let probe = MxArray::from_float32(&[0.0; 256], &[16, 16]).unwrap();

            // 3. Stochastic EOS at a KV block boundary under pressure: declines
            //    non-blockingly, never calls blocking `forward`, and matches
            //    serial tokens + post-loop RNG exactly.
            let stoch_eos = greedy_params(|cfg| {
                cfg.temperature = Some(0.7);
                cfg.top_k = Some(1);
                cfg.top_p = Some(0.95);
                cfg.presence_penalty = Some(1.2);
                cfg.presence_context_size = Some(8);
                cfg.max_consecutive_tokens = Some(0);
                cfg.max_ngram_repeats = Some(0);
            });
            let run_stoch_eos = |pipelined: bool| {
                let mut tracker = ReasoningTracker::new(false, None, &[]);
                let mut step = DecliningStep {
                    vocab: VOCAB,
                    forward_calls: 0,
                    forced_peak: Some(vec![EOS]),
                    supports_pipeline: pipelined,
                    supports_stochastic: pipelined,
                    decline_at_lazy_call: if pipelined { Some(1) } else { None },
                    lazy_attempts: 0,
                    forbid_blocking_forward: pipelined,
                    records: Vec::new(),
                    ledger: Vec::new(),
                };
                unsafe { mlx_sys::mlx_seed(0x51_0001) };
                let out = drive(&mut step, 3, &stoch_eos, &mut tracker, 6, EOS, &[])
                    .unwrap_or_else(|e| panic!("stochastic EOS failed: {}", e.reason));
                let after = mlx_core::sampling::sample(&probe, None)
                    .unwrap()
                    .to_int32()
                    .unwrap()
                    .to_vec();
                (out.generated, out.finish_reason, after, step)
            };
            let (exp_gen, exp_fin, exp_rng, _) = run_stoch_eos(false);
            let (act_gen, act_fin, act_rng, step) = run_stoch_eos(true);
            assert_eq!((act_gen, act_fin, act_rng), (exp_gen, exp_fin, exp_rng));
            assert_eq!(step.records, vec![Some(3)]);
            assert_eq!(
                step.ledger,
                vec!["try_lazy_ok", "commit", "try_lazy_declined"]
            );

            // 4. Stochastic non-terminal decline falls back to blocking
            //    `forward` without disabling stochastic pipelining or the
            //    presence bitmap on subsequent steps, preserving exact parity.
            let stoch_cont = greedy_params(|cfg| {
                cfg.temperature = Some(0.7);
                cfg.top_k = Some(4);
                cfg.top_p = Some(0.95);
                cfg.presence_penalty = Some(1.2);
                cfg.presence_context_size = Some(8);
                cfg.max_consecutive_tokens = Some(0);
                cfg.max_ngram_repeats = Some(0);
            });
            let run_stoch_cont = |pipelined: bool| {
                let mut tracker = ReasoningTracker::new(false, None, &[]);
                let mut step = DecliningStep {
                    vocab: VOCAB,
                    forward_calls: 0,
                    forced_peak: None,
                    supports_pipeline: pipelined,
                    supports_stochastic: pipelined,
                    decline_at_lazy_call: if pipelined { Some(0) } else { None },
                    lazy_attempts: 0,
                    forbid_blocking_forward: false,
                    records: Vec::new(),
                    ledger: Vec::new(),
                };
                unsafe { mlx_sys::mlx_seed(0x51_0002) };
                let out = drive(&mut step, 2, &stoch_cont, &mut tracker, 4, 15, &[])
                    .unwrap_or_else(|e| panic!("stochastic fallback failed: {}", e.reason));
                let after = mlx_core::sampling::sample(&probe, None)
                    .unwrap()
                    .to_int32()
                    .unwrap()
                    .to_vec();
                (out.generated, out.finish_reason, after, step)
            };
            let (exp_gen, exp_fin, exp_rng, _) = run_stoch_cont(false);
            let (act_gen, act_fin, act_rng, step) = run_stoch_cont(true);
            assert_eq!((act_gen, act_fin, act_rng), (exp_gen, exp_fin, exp_rng));
            assert_eq!(
                &step.ledger[..4],
                &["try_lazy_declined", "forward", "try_lazy_ok", "commit"]
            );
        }
    }

    /// Regression (Codex R3-#5 Part B): when a custom `DecodeStep` returns
    /// `Float16` logits that cause the fused Metal AR sampler to return
    /// `SamplerDeclined` after `try_forward_with_lazy_token` ran:
    /// 1. `synchronize()` and `rollback_lazy_step()` MUST be deferred until
    ///    AFTER `y` is drained and classified for EOS / stop.
    /// 2. On EOS, rollback runs cleanly with zero blocking `forward` calls and
    ///    exact RNG preservation.
    /// 3. On non-terminal tokens, rollback runs cleanly before serial
    ///    `forward_with_token`, disables stochastic pipelining for subsequent
    ///    steps, and produces bit-identical tokens and post-loop RNG parity
    ///    against serial decode (both with and without `presence_penalty`).
    #[test]
    fn stochastic_late_sampler_decline_defers_rollback_past_drain_and_matches_serial() {
        use mlx_core::array::DType;
        use mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS;

        const VOCAB: i64 = 16;
        const EOS: u32 = 7;

        struct Float16StochasticStep {
            vocab: i64,
            forward_calls: usize,
            supports_stochastic: bool,
            forbid_blocking_forward: bool,
            records: Vec<Option<u32>>,
            ledger: Vec<&'static str>,
            sync_calls_at_maintain: Vec<u32>,
        }

        impl Float16StochasticStep {
            fn make_f16_logits(&mut self) -> Result<(MxArray, bool)> {
                let call = self.forward_calls;
                self.forward_calls += 1;
                let mut v = vec![0.0f32; self.vocab as usize];
                for (tok, slot) in v.iter_mut().enumerate() {
                    let phase = ((tok + call * 3) % (self.vocab as usize)) as f32;
                    *slot = 1.0 + phase * 0.2;
                }
                let f32_logits = MxArray::from_float32(&v, &[1, self.vocab])?;
                Ok((f32_logits.astype(DType::Float16)?, false))
            }
        }

        impl DecodeStep for Float16StochasticStep {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.ledger.push("forward");
                if self.forbid_blocking_forward {
                    return Err(Error::from_reason(
                        "unexpected blocking forward on terminal token",
                    ));
                }
                self.make_f16_logits()
            }

            fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
                MxArray::async_eval_arrays(&[next_token]);
                if budget_forced {
                    logits.eval();
                }
            }

            fn supports_token_pipeline(&self) -> bool {
                self.supports_stochastic
            }

            fn supports_stochastic_token_pipeline(&self) -> bool {
                self.supports_stochastic
            }

            fn try_forward_with_lazy_token(
                &mut self,
                _input_ids: &MxArray,
            ) -> Result<Option<(MxArray, bool)>> {
                self.ledger.push("try_lazy_ok");
                self.records.push(None);
                self.make_f16_logits().map(Some)
            }

            fn commit_lazy_token(&mut self, token_id: u32) -> Result<()> {
                self.ledger.push("commit");
                match self.records.last_mut() {
                    Some(slot) if slot.is_none() => {
                        *slot = Some(token_id);
                        Ok(())
                    }
                    _ => Err(Error::from_reason(
                        "commit_lazy_token without a pending placeholder",
                    )),
                }
            }

            fn rollback_lazy_step(&mut self) -> Result<()> {
                self.ledger.push("rollback");
                // Rewind `forward_calls` so the serial fallback sees the same
                // step index logits that a real stateless/rolled-back model does.
                self.forward_calls = self.forward_calls.saturating_sub(1);
                self.records
                    .pop()
                    .map(|_| ())
                    .ok_or_else(|| Error::from_reason("rollback_lazy_step with no recorded step"))
            }

            fn maintain_cache(&mut self, _step_idx: i32) {
                if self.records.last() == Some(&None) {
                    self.ledger.push("maintain_with_pending");
                    self.sync_calls_at_maintain
                        .push(TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
                }
            }
        }

        if !mlx_core::sampling::metal_sample_ar_supported() {
            return;
        }
        let probe = MxArray::from_float32(&[0.0; 256], &[16, 16]).unwrap();

        // 1. Terminal EOS on step 0: `y` is drained (and `maintain_cache`
        //    observes the un-rolled-back placeholder with zero prior
        //    `synchronize()` calls), then `synchronize()` + `rollback_lazy_step()`
        //    runs before exit with zero blocking `forward` calls and exact RNG.
        let eos_params = greedy_params(|cfg| {
            cfg.temperature = Some(0.7);
            cfg.top_k = Some(4);
            cfg.top_p = Some(0.95);
            cfg.max_consecutive_tokens = Some(0);
            cfg.max_ngram_repeats = Some(0);
        });
        {
            unsafe { mlx_sys::mlx_seed(0x52_0001) };
            let expected_rng = mlx_core::sampling::sample(&probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();

            TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            unsafe { mlx_sys::mlx_seed(0x52_0001) };
            let mut tracker = ReasoningTracker::new(false, None, &[]);
            let mut step = Float16StochasticStep {
                vocab: VOCAB,
                forward_calls: 0,
                supports_stochastic: true,
                forbid_blocking_forward: true,
                records: Vec::new(),
                ledger: Vec::new(),
                sync_calls_at_maintain: Vec::new(),
            };
            let out = drive(&mut step, EOS, &eos_params, &mut tracker, 6, EOS, &[])
                .unwrap_or_else(|e| panic!("F16 EOS late decline failed: {}", e.reason));
            let actual_rng = mlx_core::sampling::sample(&probe, None)
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();

            assert_eq!(out.generated, vec![EOS]);
            assert_eq!(out.finish_reason, "stop");
            assert!(step.records.is_empty(), "placeholder must be rolled back");
            assert_eq!(
                step.ledger,
                vec!["try_lazy_ok", "maintain_with_pending", "rollback"],
                "rollback must occur AFTER y drain and without blocking forward"
            );
            assert_eq!(
                step.sync_calls_at_maintain,
                vec![0],
                "synchronize() must not run before y is drained"
            );
            assert_eq!(
                TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "synchronize() must run once during deferred rollback"
            );
            assert_eq!(actual_rng, expected_rng);
        }

        // 2. Non-terminal continuation (both without and with presence_penalty):
        //    step 0 declines once, drains y, rolls back lazily, falls back to
        //    serial `forward`, disables stochastic pipelining for step 1+, and
        //    matches serial tokens + finish_reason + post-loop RNG identically.
        for presence_penalty in [0.0f64, 1.2f64] {
            let cont_params = greedy_params(|cfg| {
                cfg.temperature = Some(0.8);
                cfg.top_k = Some(4);
                cfg.top_p = Some(0.95);
                cfg.presence_penalty = Some(presence_penalty);
                cfg.presence_context_size = Some(8);
                cfg.max_consecutive_tokens = Some(0);
                cfg.max_ngram_repeats = Some(0);
            });
            let run = |supports_stochastic: bool| {
                TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
                unsafe { mlx_sys::mlx_seed(0x52_0002) };
                let mut tracker = ReasoningTracker::new(false, None, &[]);
                let mut step = Float16StochasticStep {
                    vocab: VOCAB,
                    forward_calls: 0,
                    supports_stochastic,
                    forbid_blocking_forward: false,
                    records: Vec::new(),
                    ledger: Vec::new(),
                    sync_calls_at_maintain: Vec::new(),
                };
                let out = drive(&mut step, 2, &cont_params, &mut tracker, 5, u32::MAX, &[])
                    .unwrap_or_else(|e| panic!("F16 continuation failed: {}", e.reason));
                let after = mlx_core::sampling::sample(&probe, None)
                    .unwrap()
                    .to_int32()
                    .unwrap()
                    .to_vec();
                (out.generated, out.finish_reason, after, step)
            };

            let (exp_gen, exp_fin, exp_rng, _) = run(false);
            let (act_gen, act_fin, act_rng, step) = run(true);
            assert_eq!(act_gen.len(), 5);
            assert_eq!(act_fin, "length");
            assert_eq!(
                (act_gen, act_fin, act_rng),
                (exp_gen, exp_fin, exp_rng),
                "presence_penalty={presence_penalty}: token + RNG parity mismatch"
            );
            assert!(step.records.is_empty());
            assert_eq!(
                step.sync_calls_at_maintain,
                vec![0],
                "presence_penalty={presence_penalty}: synchronize() must not run before y drain"
            );
            assert_eq!(
                step.ledger,
                vec![
                    "try_lazy_ok",
                    "maintain_with_pending",
                    "rollback",
                    "forward",
                    "forward",
                    "forward",
                    "forward",
                ],
                "presence_penalty={presence_penalty}: step 0 declines + rolls back once, then stays serial"
            );
        }
    }
}
