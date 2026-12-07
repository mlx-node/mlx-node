mod conv_state_reuse_tests {
    //! Pure-logic coverage of [`conv_state_reusable`] — no model load
    //! required. Guards the `prime_prefix_state` fast path that skips
    //! `run_paged_prefill_chunk`'s Pass 1 (`run_conv_only_prefill`)
    //! whenever `self.caches`'s conv-layer state is provably already at
    //! the incoming cached-prefix boundary.

    use mlx_core::models::lfm2::model::conv_state_reusable;

    #[test]
    fn zero_cached_prefix_is_not_reusable() {
        // First turn ever (or a cross-session/foreign miss the paged
        // adapter itself already reported as 0): nothing to reuse.
        assert!(!conv_state_reusable(&[1, 2, 3], &[], 0));
    }

    #[test]
    fn strict_extension_of_saved_history_is_reusable() {
        // The standard "resend growing conversation" pattern: the new
        // prompt is `cached_token_history` plus new tail tokens, and the
        // paged adapter's own hit length equals the saved history length
        // exactly.
        let history = vec![1u32, 2, 3, 4, 5];
        let plan = vec![1u32, 2, 3, 4, 5, 6, 7];
        assert!(conv_state_reusable(&plan, &history, history.len()));
    }

    #[test]
    fn length_mismatch_is_not_reusable() {
        // Paged-adapter hit length shorter than the saved history (a
        // partial/foreign prefix hit, or a branched conversation that
        // diverges before the end of the prior turn): the live caches
        // are NOT known to be at this exact boundary.
        let history = vec![1u32, 2, 3, 4, 5];
        let plan = vec![1u32, 2, 3, 9, 9, 9];
        assert!(!conv_state_reusable(&plan, &history, 3));

        // Hit length longer than the saved history (foreign cross-session
        // KV-block hit dwarfing this instance's own history): also unsafe.
        assert!(!conv_state_reusable(&plan, &history, 6));
    }

    #[test]
    fn content_divergence_is_not_reusable() {
        // Same lengths, but the prefix bytes differ — a coincidental
        // length match against an unrelated session's history.
        let history = vec![1u32, 2, 3, 4, 5];
        let plan = vec![1u32, 2, 9, 4, 5, 6];
        assert!(!conv_state_reusable(&plan, &history, history.len()));
    }

    #[test]
    fn exact_resend_capped_below_full_length_is_not_reusable() {
        // `prime_prefix_state` caps the paged adapter's own hit at
        // `plan.len() - 1` (never lets a cache hit consume the whole
        // prompt), so an identical resend with zero new tokens reports
        // `cached_prefix_len == history.len() - 1`, not `history.len()`.
        // Mirrors the engine session core's exact-match-is-miss
        // invariant.
        let history = vec![1u32, 2, 3, 4, 5];
        let plan = history.clone();
        assert!(!conv_state_reusable(&plan, &history, history.len() - 1));
    }

    #[test]
    fn chains_across_consecutive_growing_turns() {
        // Turn 2 reuses against turn 1's saved history; turn 3 reuses
        // against turn 2's (longer) saved history. Proves the invariant
        // is not a one-shot check.
        let history_after_turn1 = vec![1u32, 2, 3];
        let plan_turn2 = vec![1u32, 2, 3, 4, 5];
        assert!(conv_state_reusable(
            &plan_turn2,
            &history_after_turn1,
            history_after_turn1.len()
        ));

        let history_after_turn2 = vec![1u32, 2, 3, 4, 5, 6];
        let plan_turn3 = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        assert!(conv_state_reusable(
            &plan_turn3,
            &history_after_turn2,
            history_after_turn2.len()
        ));
    }
}

mod paged_adapter_construction_tests {
    //! Construction-only coverage of `Lfm2Inner::paged_adapter`. The
    //! flag is opt-in and currently a no-op for chat dispatch — see the
    //! doc comment on the field for the architectural rationale (LFM2's
    //! hybrid conv + attention requires a bespoke per-layer dispatch and
    //! an attention-ordinal-indexed cache wrapper). These tests pin the
    //! "default = no allocation" invariant and verify that flipping the
    //! flag wires up a real adapter without churning forward-path code.

    use mlx_core::array::{DType, MxArray};
    use mlx_core::engine::persistence::paged_kv_backend_available;
    use mlx_core::models::lfm2::Lfm2Config;
    use mlx_core::models::lfm2::decoder_layer::OperatorType;
    use mlx_core::models::lfm2::model::{
        Lfm2ConvColdCheckpoint, Lfm2Inner, Lfm2SchedulerState, compute_layer_kinds_for,
        lfm2_cold_restore_boundary, lfm2_fused_batch_decode_enabled, release_cache_owner_now,
    };
    use mlx_core::transformer::paged_kv_cache_adapter::SeqId;

    #[test]
    fn cold_restore_boundary_keeps_one_prompt_token_uncached() {
        assert_eq!(lfm2_cold_restore_boundary(0, 16), 0);
        assert_eq!(lfm2_cold_restore_boundary(15, 16), 0);
        assert_eq!(lfm2_cold_restore_boundary(16, 16), 0);
        assert_eq!(lfm2_cold_restore_boundary(17, 16), 16);
        assert_eq!(lfm2_cold_restore_boundary(32, 16), 16);
        assert_eq!(lfm2_cold_restore_boundary(33, 16), 32);
        assert_eq!(lfm2_cold_restore_boundary(33, 0), 0);
    }

    /// Tiny LFM2-shaped config compatible with `LayerKVPool`'s validate
    /// constraints (head_size in {32, 64, 96, 128, 256}).
    /// Two layers: one conv + one full_attention. Mirrors the same hybrid
    /// shape as production LFM2 so the adapter sizing exercises the
    /// "attention layers only" path.
    ///
    /// `use_block_paged` is `Option<bool>` so tests can distinguish the
    /// three states the production code now cares about:
    /// * `Some(true)`  — explicit opt-in, paged adapter must allocate.
    /// * `Some(false)` — explicit opt-out, paged adapter must NOT allocate.
    /// * `None`        — default-on under the new policy (`unwrap_or(true)`),
    ///   paged adapter must allocate on Metal hosts.
    fn paged_tiny_config(use_block_paged: Option<bool>) -> Lfm2Config {
        Lfm2Config {
            vocab_size: 100,
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            max_position_embeddings: 128,
            norm_eps: 1e-5,
            conv_bias: false,
            conv_l_cache: 3,
            block_dim: 64,
            block_ff_dim: 64,
            block_multiple_of: 256,
            block_ffn_dim_multiplier: 1.0,
            block_auto_adjust_ff_dim: false,
            rope_theta: 1_000_000.0,
            // 1 conv + 1 full_attention — the adapter pool should be
            // sized for ONE attention layer, not two.
            layer_types: vec!["conv".to_string(), "full_attention".to_string()],
            tie_embedding: true,
            eos_token_id: 7,
            bos_token_id: 1,
            pad_token_id: 0,
            paged_cache_memory_mb: Some(256),
            paged_block_size: Some(16),
            use_block_paged_cache: use_block_paged,
            persist_paged_cache: None,
            intermediate_size: None,
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            num_dense_layers: None,
            norm_topk_prob: Some(true),
            use_expert_bias: Some(true),
            routed_scaling_factor: None,
        }
    }

    /// Explicit opt-out (`Some(false)`) must NOT allocate the block-paged
    /// adapter.
    ///
    /// The previous "None means no adapter" assertion was removed when the
    /// default flipped from `unwrap_or(false)` to `unwrap_or(true)`. The
    /// opt-out path is the new "no adapter" guarantee.
    #[test]
    fn test_lfm2_inner_no_paged_adapter_when_flag_is_explicit_false() {
        let cfg = paged_tiny_config(Some(false));
        let inner = match Lfm2Inner::new(cfg) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping (no Metal device): {msg}");
                    return;
                }
                panic!("unexpected Lfm2Inner::new failure: {msg}");
            }
        };
        assert!(
            inner.paged_adapter.is_none(),
            "paged_adapter must be None when use_block_paged_cache is Some(false)"
        );
    }

    /// Default-flag construction (`None`) must allocate the block-paged
    /// adapter under the new default-on policy (`unwrap_or(true)`).
    /// Allocates a `LayerKVPool`, so requires Metal — gracefully skips on
    /// no-Metal sandboxes.
    #[test]
    fn test_lfm2_inner_paged_adapter_when_flag_is_none_default_on_macos() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(None);
        match Lfm2Inner::new(cfg) {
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
                panic!("unexpected Lfm2Inner::new failure: {msg}");
            }
        }
    }

    /// Construction with `use_block_paged_cache: Some(true)` must populate
    /// `paged_adapter`. Allocates a `LayerKVPool`, so requires Metal —
    /// gracefully skips on no-Metal sandboxes.
    #[test]
    fn test_lfm2_inner_constructs_paged_adapter_when_flag_is_true() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let cfg = paged_tiny_config(Some(true));
        match Lfm2Inner::new(cfg) {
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
                panic!("unexpected Lfm2Inner::new failure: {msg}");
            }
        }
    }

    /// **Smoke test for `paged_turn_sync_core` helpers**. Without real
    /// weights / tokenizer we cannot drive the full chat path, but we
    /// CAN drive the underlying `run_paged_prefill_chunk` +
    /// `run_paged_decode_step` helpers that the chat path delegates to.
    /// This validates the adapter lifecycle (reset → find_cached_prefix
    /// → allocate_suffix → record_tokens → forward_paged_or_flat),
    /// the prefill SDPA path (no-cache branch), and the decode-loop
    /// control flow against a freshly-constructed Lfm2Inner with random
    /// BFloat16 weights.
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
    /// validation is deferred to an end-to-end test with loaded weights.
    ///
    /// Cast every random-init Float32 weight on `inner` to BFloat16 so the
    /// layers match the paged pool dtype — `update_keys_values` rejects
    /// F32-typed K/V against a BF16 pool. Mirrors Qwen3's smoke-test cast.
    fn cast_lfm2_inner_weights_bf16(inner: &mut Lfm2Inner) {
        let cast = |a: &MxArray| -> MxArray { a.astype(DType::BFloat16).expect("astype BFloat16") };

        let w = inner.embed_tokens.get_weight();
        inner.embed_tokens.set_weight(&cast(&w)).expect("set embed");
        let w = inner.embedding_norm.get_weight();
        inner
            .embedding_norm
            .set_weight(&cast(&w))
            .expect("set embedding_norm");

        for layer in inner.layers.iter_mut() {
            let w = layer.operator_norm.get_weight();
            layer
                .operator_norm
                .set_weight(&cast(&w))
                .expect("set op_norm");
            let w = layer.ffn_norm.get_weight();
            layer.ffn_norm.set_weight(&cast(&w)).expect("set ffn_norm");

            match &mut layer.operator {
                OperatorType::Attention(attn) => {
                    let w = attn.q_proj.get_weight();
                    attn.q_proj.set_weight(&cast(&w), "q_proj").expect("set q");
                    let w = attn.k_proj.get_weight();
                    attn.k_proj.set_weight(&cast(&w), "k_proj").expect("set k");
                    let w = attn.v_proj.get_weight();
                    attn.v_proj.set_weight(&cast(&w), "v_proj").expect("set v");
                    let w = attn.out_proj.get_weight();
                    attn.out_proj
                        .set_weight(&cast(&w), "out_proj")
                        .expect("set o");
                    let w = attn.q_layernorm.get_weight();
                    attn.q_layernorm.set_weight(&cast(&w)).expect("set qn");
                    let w = attn.k_layernorm.get_weight();
                    attn.k_layernorm.set_weight(&cast(&w)).expect("set kn");
                }
                OperatorType::Conv(conv) => {
                    let w = conv.conv.get_weight();
                    conv.conv.set_weight(&cast(&w)).expect("set conv_w");
                    let w = conv.in_proj.get_weight();
                    conv.in_proj
                        .set_weight(&cast(&w), "in_proj")
                        .expect("set in_proj");
                    let w = conv.out_proj.get_weight();
                    conv.out_proj
                        .set_weight(&cast(&w), "out_proj")
                        .expect("set out_proj");
                }
            }

            let mlp = layer
                .dense_mlp_mut()
                .expect("paged_tiny_config layers are all dense MLPs");
            let w = mlp.get_gate_proj_weight();
            mlp.set_gate_proj_weight(&cast(&w)).expect("set gate");
            let w = mlp.get_up_proj_weight();
            mlp.set_up_proj_weight(&cast(&w)).expect("set up");
            let w = mlp.get_down_proj_weight();
            mlp.set_down_proj_weight(&cast(&w)).expect("set down");
        }
    }

    /// Prime `seq_id` for paged decode the way `prepare_scheduled_prefix`
    /// leaves a fully-recomputed request: adapter request active, suffix
    /// blocks allocated, conv state parked/installed by
    /// `activate_paged_seq`, full prompt forwarded. `skip_lookup` keeps the
    /// prefill a full recompute — blocks released by an earlier request on
    /// this adapter stay content-addressed in the shared allocator and a
    /// lookup would serve them back as a cached prefix instead.
    fn prime_paged_seq_for_decode(inner: &mut Lfm2Inner, seq_id: SeqId, prompt: &[u32]) {
        inner
            .activate_paged_seq(seq_id)
            .expect("activate_paged_seq");
        {
            let adapter = inner.paged_adapter.as_mut().expect("paged_adapter");
            let prefix = adapter
                .find_cached_prefix(prompt, &[], 0, true)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + 1)
                .expect("allocate_suffix_blocks");
        }
        inner
            .run_paged_prefill_chunk(prompt, prompt, 0, false)
            .expect("run_paged_prefill_chunk");
    }

    /// Skips on no-Metal hosts.
    #[test]
    fn test_lfm2_paged_turn_sync_core_smoke_via_helpers() {
        // Block-paged needs the Metal backend; on a non-Metal build the
        // adapter is gated off (None) and there is nothing to exercise.
        if !paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }

        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Lfm2Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!(
                        "skipping test_lfm2_paged_turn_sync_core_smoke_via_helpers (no Metal): {msg}"
                    );
                    return;
                }
                panic!("unexpected Lfm2Inner::new failure: {msg}");
            }
        };
        assert!(
            inner.paged_adapter.is_some(),
            "paged_tiny_config(Some(true)) must construct paged_adapter"
        );
        cast_lfm2_inner_weights_bf16(&mut inner);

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
            let prefix = adapter
                .find_cached_prefix(&prompt, &[], 0, false)
                .expect("find_cached_prefix");
            assert_eq!(prefix.cached_token_count, 0);
            adapter
                .allocate_suffix_blocks(prompt.len() as u32 + max_decode)
                .expect("allocate_suffix_blocks");
        }

        // Prefill the suffix == full prompt (cached_prefix_len = 0).
        let logits = match inner.run_paged_prefill_chunk(&prompt, &prompt, 0, false) {
            Ok(l) => l,
            Err(e) => {
                let msg = e.reason.to_string();
                if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                    eprintln!("skipping test_lfm2_paged_turn_sync_core_smoke_via_helpers: {msg}");
                    return;
                }
                panic!("unexpected run_paged_prefill_chunk failure: {msg}");
            }
        };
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
        let logits_f32 = logits.astype(DType::Float32).expect("astype f32");
        logits_f32.eval();
        let v0 = logits_f32.item_at_float32(0).expect("item_at_float32(0)");
        assert!(v0.is_finite(), "prefill logits[0] must be finite, got {v0}");

        // Adapter cursor should now equal prompt length.
        {
            let adapter = inner.paged_adapter.as_ref().unwrap();
            assert_eq!(adapter.current_token_count(), prompt.len() as u32);
        }

        // Two decode steps with arbitrary token values.
        for (i, tok) in [50u32, 60u32].iter().enumerate() {
            let next_logits = match inner.run_paged_decode_step(*tok) {
                Ok(l) => l,
                Err(e) => {
                    let msg = e.reason.to_string();
                    if msg.contains("Metal GPU not available") || msg.contains("No Metal device") {
                        eprintln!(
                            "skipping test_lfm2_paged_turn_sync_core_smoke_via_helpers: {msg}"
                        );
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
            let next_f32 = next_logits.astype(DType::Float32).expect("astype f32");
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
                "decode steps must advance the adapter cursor"
            );
        }
    }

    /// Regression: the DEFAULT multi-row decode wave must be bit-identical
    /// to running each row through the N=1 path — the same path the serial
    /// lane in `tests/lfm2_concurrent_batched_parity.rs` oracles against.
    ///
    /// The fused `[N,1,H]` forward's M=N GEMM tiles round differently from
    /// M=1 (a few bf16 ULPs per layer), and LFM2's carried conv state
    /// amplifies that into occasional greedy near-tie flips on real
    /// checkpoints — the flaky batched-vs-serial host failure. The wave
    /// therefore defaults to replaying each row through
    /// `forward_paged_decode_rows` at N=1 unless
    /// `MLX_LFM2_FUSED_BATCH_DECODE=1` opts back in.
    ///
    /// Two seqs are primed identically in two phases (released and
    /// re-primed between them) so the wave output can be compared
    /// element-for-element against the N=1 serial result.
    #[test]
    fn test_lfm2_row_exact_decode_wave_matches_serial_rows() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        // The flag is read once and cached for the process; if the harness
        // opted into the fused path this test would assert the wrong
        // contract, so refuse to run rather than compare fused-vs-serial.
        assert!(
            !lfm2_fused_batch_decode_enabled(),
            "row-exact regression test requires the default decode path"
        );

        let cfg = paged_tiny_config(Some(true));
        let mut inner = match Lfm2Inner::new(cfg.clone()) {
            Ok(i) => i,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("No Metal device found") {
                    eprintln!("skipping row-exact decode wave test (no Metal): {msg}");
                    return;
                }
                panic!("unexpected Lfm2Inner::new failure: {msg}");
            }
        };
        cast_lfm2_inner_weights_bf16(&mut inner);

        const SEQ_A: SeqId = 0;
        const SEQ_B: SeqId = 1;
        let prompt_a: Vec<u32> = vec![10, 20, 30, 40];
        let prompt_b: Vec<u32> = vec![15, 25, 35, 45, 55];
        let decode_a: u32 = 60;
        let decode_b: u32 = 70;

        // Phase 1: prime both seqs, run one two-row decode wave.
        prime_paged_seq_for_decode(&mut inner, SEQ_A, &prompt_a);
        prime_paged_seq_for_decode(&mut inner, SEQ_B, &prompt_b);
        let wave = inner
            .run_paged_decode_step_batched(&[(SEQ_A, decode_a), (SEQ_B, decode_b)])
            .expect("wave decode");
        assert_eq!(wave.ndim().expect("ndim"), 3, "wave logits must be [N,1,V]");
        assert_eq!(wave.shape_at(0).expect("shape_at(0)"), 2);
        assert_eq!(wave.shape_at(1).expect("shape_at(1)"), 1);
        assert_eq!(
            wave.shape_at(2).expect("shape_at(2)"),
            cfg.vocab_size as i64
        );

        // Release both rows' KV blocks and recurrent state so phase 2
        // re-primes from a cold adapter (identical post-prefill state).
        for seq in [SEQ_A, SEQ_B] {
            inner
                .paged_adapter
                .as_mut()
                .expect("paged_adapter")
                .release_request_for(seq)
                .expect("release_request_for");
            inner.release_scheduled_caches_for(seq);
        }

        // Phase 2: same prompts, one single-row step per seq.
        prime_paged_seq_for_decode(&mut inner, SEQ_A, &prompt_a);
        prime_paged_seq_for_decode(&mut inner, SEQ_B, &prompt_b);
        let serial_a = inner
            .run_paged_decode_step_batched(&[(SEQ_A, decode_a)])
            .expect("serial decode A");
        let serial_b = inner
            .run_paged_decode_step_batched(&[(SEQ_B, decode_b)])
            .expect("serial decode B");

        let row_f32 = |logits: &MxArray, row: i64| -> Vec<f32> {
            let slice = logits
                .slice_axis(0, row, row + 1)
                .expect("slice row")
                .astype(DType::Float32)
                .expect("astype f32");
            slice.eval();
            slice.to_float32().expect("to_float32").as_ref().to_vec()
        };
        assert_eq!(
            row_f32(&wave, 0),
            row_f32(&serial_a, 0),
            "wave row 0 must be bit-identical to the serial N=1 decode of seq A"
        );
        assert_eq!(
            row_f32(&wave, 1),
            row_f32(&serial_b, 0),
            "wave row 1 must be bit-identical to the serial N=1 decode of seq B"
        );
    }

    /// All-conv config (zero attention layers) with the flag enabled must
    /// fail with a clear error — paged KV cache is meaningless without
    /// attention layers, and silently constructing a pool with
    /// `num_layers=0` would violate `LayerKVPool::new`'s invariant.
    #[test]
    fn test_lfm2_inner_rejects_all_conv_with_paged_flag() {
        // The all-conv rejection is a paged-path guard; it only runs when the
        // adapter is built, which needs the Metal backend. Skip elsewhere.
        if !paged_kv_backend_available() {
            eprintln!("skipping (paged backend unavailable without Metal)");
            return;
        }
        let mut cfg = paged_tiny_config(Some(true));
        cfg.layer_types = vec!["conv".to_string(), "conv".to_string()];
        let result = Lfm2Inner::new(cfg);
        assert!(
            result.is_err(),
            "all-conv layer_types with use_block_paged_cache=true must fail"
        );
        let err_msg = result.err().unwrap().reason.to_string();
        assert!(
            err_msg.contains("no full_attention layers")
                || err_msg.contains("No Metal device found"),
            "expected clear error about missing attention layers, got: {err_msg}"
        );
    }

    #[test]
    fn inner_caches_layer_kinds_matching_fresh_compute() {
        // The paged decode stepper consumes the cached classification
        // instead of re-deriving it per step; pin cache == fresh compute
        // (paged OFF so construction needs no Metal pool).
        let cfg = paged_tiny_config(Some(false));
        let inner = Lfm2Inner::new(cfg.clone()).expect("construct");
        let fresh = compute_layer_kinds_for(&cfg, cfg.num_hidden_layers as usize);
        assert_eq!(
            inner.layer_kinds, fresh,
            "cached layer classification must equal a fresh compute over the same config"
        );
    }

    #[test]
    fn cache_owner_release_drops_history_sequence_and_recurrent_state() {
        let inner = Lfm2Inner::new(paged_tiny_config(Some(false))).expect("construct");
        let mut state = Lfm2SchedulerState::new(inner).expect("construct scheduler state");
        state.owner_sequences.insert("stateless-owner".into(), 9);
        state
            .owner_states
            .insert("stateless-owner".into(), vec![7, 8]);
        state.inner.reset_scheduled_caches_for(9);

        release_cache_owner_now(&mut state, "stateless-owner").expect("release owner");

        assert!(!state.owner_sequences.contains_key("stateless-owner"));
        assert!(!state.owner_states.contains_key("stateless-owner"));
        assert!(!state.inner.has_scheduled_caches_for(9));
    }

    #[test]
    fn stacked_conv_state_fails_closed_for_unknown_sequence() {
        let cfg = paged_tiny_config(Some(false));
        let mut inner = Lfm2Inner::new(cfg).expect("construct");
        let error = match inner.stacked_conv_state(&[99], 0, DType::BFloat16) {
            Ok(_) => panic!("missing scheduler state must not be fabricated as zeros"),
            Err(error) => error,
        };
        assert!(error.reason.contains("99"));
    }

    /// The content-keyed conv-state pool must seat ONLY on an exact
    /// `boundary + tokens[..boundary]` match — the property that lets a
    /// foreign prefix hit skip `run_conv_only_prefill` safely.
    #[test]
    fn conv_state_pool_seats_only_on_exact_prefix_match() {
        let cfg = paged_tiny_config(Some(false));
        let mut inner = Lfm2Inner::new(cfg).expect("construct");

        // One conv layer (layer_types[0] == "conv"), conv_l_cache=3 →
        // state shape [1, 2, 64]. Publish a checkpoint at boundary 16.
        let state = MxArray::from_float32(&vec![0.5f32; 2 * 64], &[1, 2, 64]).expect("state");
        inner.conv_state_pool.push_back(Lfm2ConvColdCheckpoint {
            boundary: 16,
            tokens: (0..16).collect(),
            states: vec![state],
        });
        let plan: Vec<u32> = (0..20).collect();

        // Exact match → seats into the live caches.
        assert!(
            inner
                .seat_conv_state_checkpoint(0, &plan, 16)
                .expect("seat")
        );
        let seated = inner.caches[0]
            .as_conv_cache_mut()
            .and_then(|cache| cache.get(0).cloned())
            .expect("seated conv state");
        assert_eq!(
            seated.to_float32().expect("to_f32").to_vec(),
            vec![0.5f32; 2 * 64]
        );
        // The warm-continuation oracle must now describe the seated prefix.
        assert_eq!(inner.cached_token_history, (0..16).collect::<Vec<u32>>());

        // Token-content divergence fails closed.
        let mut divergent = plan.clone();
        divergent[3] = 999;
        assert!(
            !inner
                .seat_conv_state_checkpoint(0, &divergent, 16)
                .expect("seat")
        );
        // A hit shorter than the captured boundary fails closed.
        assert!(!inner.seat_conv_state_checkpoint(0, &plan, 8).expect("seat"));
        // Zero-length hits never seat.
        assert!(!inner.seat_conv_state_checkpoint(0, &plan, 0).expect("seat"));
        // Geometry drift (wrong state count) fails closed.
        let mut drifted = Lfm2Inner::new(paged_tiny_config(Some(false))).expect("construct");
        drifted.conv_state_pool.push_back(Lfm2ConvColdCheckpoint {
            boundary: 16,
            tokens: (0..16).collect(),
            states: vec![],
        });
        assert!(
            !drifted
                .seat_conv_state_checkpoint(0, &plan, 16)
                .expect("seat")
        );
    }
}
