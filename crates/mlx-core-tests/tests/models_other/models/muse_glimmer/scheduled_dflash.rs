#[cfg(target_os = "macos")]
mod tests {
    use mlx_core::engine::backend::PagedBackend;
    use mlx_core::engine::hybrid_scheduler::{
        HybridSchedulerBackend, ScheduledPrefixAdmission, ScheduledVerifyCommit, ScheduledVerifyRow,
    };
    use mlx_core::models::muse_glimmer::model::MuseGlimmerInner;
    use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_inner;
    use mlx_core::stream::{DeviceType, Stream};

    fn seed(inner: &mut MuseGlimmerInner, seq: u32, tokens: &[u32], draft: bool) {
        let prefix = match inner
            .prepare_scheduled_prefix(seq, tokens, &[], false, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(prefix) => prefix,
            _ => unreachable!(),
        };
        inner.activate_paged_seq(seq).unwrap();
        if draft {
            assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
        }
        inner
            .run_scheduled_prefill_slice(
                seq,
                tokens,
                &prefix,
                0,
                tokens.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
    }

    #[test]
    fn ragged_dflash_preserves_owners_rejection_and_sliding_frontiers() {
        let Some(mut packed) = seeded_inner(1906) else {
            return;
        };
        let mut scalar = seeded_inner(1906).unwrap();
        for inner in [&mut packed, &mut scalar] {
            seed(inner, 51, &(0..13).collect::<Vec<_>>(), true);
            seed(inner, 52, &(4..23).collect::<Vec<_>>(), true);
        }
        let rows = [
            ScheduledVerifyRow {
                seq_id: 51,
                first_position: 13,
                tokens: vec![13, 14, 15],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 52,
                first_position: 19,
                tokens: vec![23, 24],
                speculative: true,
            },
        ];
        let actual = packed.verify_scheduled_dflash(&rows).unwrap();
        actual.eval();
        let actual = actual.to_float32().unwrap();
        let mut expected = Vec::new();
        for (row, keep) in rows.iter().zip([2, 1]) {
            let logits = scalar
                .verify_scheduled_dflash(std::slice::from_ref(row))
                .unwrap();
            logits.eval();
            expected.extend_from_slice(&logits.to_float32().unwrap());
            scalar
                .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                    seq_id: row.seq_id,
                    keep,
                }])
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();
        }
        for result in packed
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 51,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: 52,
                    keep: 1,
                },
            ])
            .unwrap()
        {
            result.unwrap();
        }
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 0.02, "packed versus independent error={error}");
        for seq in [51, 52] {
            assert_eq!(
                packed.paged_adapter().unwrap().request_tokens_for(seq),
                scalar.paged_adapter().unwrap().request_tokens_for(seq)
            );
            assert_eq!(
                packed.scheduled_dflash_context_len(seq).unwrap(),
                if seq == 51 { 15 } else { 20 }
            );
        }
        // Invalid commit retracts both owners, and no draft context advances.
        let next = [
            ScheduledVerifyRow {
                seq_id: 51,
                first_position: 15,
                tokens: vec![30, 31],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 52,
                first_position: 20,
                tokens: vec![32],
                speculative: true,
            },
        ];
        packed.verify_scheduled_dflash(&next).unwrap().eval();
        assert!(
            packed
                .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                    seq_id: 51,
                    keep: 3
                }])
                .is_err()
        );
        assert_eq!(packed.scheduled_dflash_context_len(51).unwrap(), 15);
        assert_eq!(
            packed.scheduled_dflash_frontier(51).unwrap().attn_tokens,
            15
        );
        assert_eq!(
            packed.scheduled_dflash_frontier(52).unwrap().attn_tokens,
            20
        );
    }

    #[test]
    fn dflash2_enables_multi_lane_adaptive_device_verify_and_restores_window() {
        use mlx_core::engine::cmd::ChatCmd;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let Some(mut inner) = seeded_dflash2_inner(1907) else {
            return;
        };
        let dir =
            std::env::temp_dir().join(format!("mlx-muse-dflash2-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 64
        });
        write_test_checkpoint(&dir, &json).unwrap();
        let (draft, bytes) = load_muse_dflash2_from_dir(&dir, &inner.config).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(bytes > 0);
        inner.attach_dflash2_for_test(draft);

        // Multi-lane default-on DFlash2 scheduling invariants (no flat-lane trap,
        // no exclusive-barrier double-gate, device + greedy verify enabled).
        let (reply, _rx) = tokio::sync::oneshot::channel();
        let cmd = ChatCmd::SessionStart {
            messages: Vec::new(),
            config: ChatConfig::default(),
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        assert!(!inner.requires_flat_lane(&cmd));
        assert!(inner.supports_scheduled_speculation());
        assert!(inner.supports_adaptive_scheduled_speculation());
        assert!(inner.supports_device_scheduled_verify());
        assert!(inner.supports_greedy_scheduled_verify());

        // Turn 2+ / prefix-hit window restore: position > 0 restores DFlash2 context
        // from `restored_draft_windows` instead of dropping to AR!
        let seq = 88u32;
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.reset_scheduled_request(seq).unwrap();
            coord
                .record_tokens_all(seq, &[1, 2, 3, 4, 5, 6, 7, 8])
                .unwrap();
        }
        inner
            .seed_restored_draft_window_for_test(seq, 8, 0)
            .unwrap();
        assert!(
            inner.begin_scheduled_dflash(seq, 8).unwrap(),
            "begin_scheduled_dflash at position > 0 must restore from restored_draft_windows"
        );
        assert!(inner.has_scheduled_dflash_state(seq));
        assert_eq!(inner.scheduled_dflash_context_len(seq), Some(8));
    }

    #[test]
    fn commit_scheduled_dflash_isolates_draft_eval_failure_and_preserves_healthy_lanes() {
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            CommitDraftEvalPhase, CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
            tests::seeded_dflash2_inner,
        };
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;
        use napi::bindgen_prelude::Error;

        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                set_commit_draft_eval_hook_for_test(None);
            }
        }
        let _hook_reset = HookReset;

        let Some(mut inner) = seeded_dflash2_inner(1908) else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-dflash2-r1-8-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 64
        });
        write_test_checkpoint(&dir, &json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&dir, &inner.config).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        inner.attach_dflash2_for_test(draft);

        // Seed two speculative DFlash2 lanes (`seq 61` healthy, `seq 62` failing draft eval).
        for (seq, tokens) in [
            (61u32, (1..=10).collect::<Vec<u32>>()),
            (62u32, (5..=16).collect::<Vec<u32>>()),
        ] {
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &tokens, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq).unwrap();
            assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
            inner
                .run_scheduled_prefill_slice(
                    seq,
                    &tokens,
                    &prefix,
                    0,
                    tokens.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .unwrap()
                .eval();
        }

        let wave = [
            ScheduledVerifyRow {
                seq_id: 61,
                first_position: 10,
                tokens: vec![11, 12, 13],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 62,
                first_position: 12,
                tokens: vec![17, 18],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave).unwrap().eval();

        // Inject a batched draft eval failure caused solely by lane 62's draft ring.
        set_commit_draft_eval_hook_for_test(Some(Box::new(|target, _async_overlap, phase| {
            if phase != CommitDraftEvalPhase::PreEval {
                return Ok(());
            }
            match target {
                CommitDraftEvalTarget::Batch => {
                    Err(Error::from_reason("simulated batched draft eval failure"))
                }
                CommitDraftEvalTarget::DraftContext(62) => {
                    Err(Error::from_reason("simulated lane 62 draft ring failure"))
                }
                CommitDraftEvalTarget::DraftContext(_) | CommitDraftEvalTarget::DraftWindow(_) => {
                    Ok(())
                }
            }
        })));

        let per_lane = inner
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 61,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: 62,
                    keep: 1,
                },
            ])
            .expect(
                "commit_scheduled_dflash must preserve per-lane Ok results on draft eval failure",
            );
        assert_eq!(per_lane.len(), 2);
        assert!(
            per_lane[0].is_ok(),
            "healthy lane 61 must survive when lane 62's draft eval fails: {:?}",
            per_lane[0]
        );
        assert!(
            per_lane[1].is_ok(),
            "lane 62's already-committed target KV turn must stay Ok when draft eval fails: {:?}",
            per_lane[1]
        );
        // Healthy lane 61 keeps BOTH its target KV frontier and its live DFlash2 context.
        assert!(inner.has_scheduled_dflash_state(61));
        assert_eq!(inner.scheduled_dflash_context_len(61), Some(12));
        assert_eq!(inner.scheduled_dflash_frontier(61).unwrap().attn_tokens, 12);
        // Failing lane 62's draft state is invalidated while its committed target KV stays intact.
        assert!(!inner.has_scheduled_dflash_state(62));
        assert_eq!(inner.scheduled_dflash_frontier(62).unwrap().attn_tokens, 13);

        // Second wave with healthy lane 61 + new healthy lane 63: even if ONLY lane 61's
        // optional draft window fails eval, lane 61's target commit AND live draft ring remain
        // 100% healthy!
        set_commit_draft_eval_hook_for_test(None);
        let tokens63: Vec<u32> = (2..=9).collect();
        let prefix63 = match inner
            .prepare_scheduled_prefix(63, &tokens63, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(prefix) => prefix,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(63).unwrap();
        assert!(inner.begin_scheduled_dflash(63, 0).unwrap());
        inner
            .run_scheduled_prefill_slice(
                63,
                &tokens63,
                &prefix63,
                0,
                tokens63.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();

        let wave2 = [
            ScheduledVerifyRow {
                seq_id: 61,
                first_position: 12,
                tokens: vec![22, 23],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 63,
                first_position: 8,
                tokens: vec![24, 25],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave2).unwrap().eval();
        set_commit_draft_eval_hook_for_test(Some(Box::new(|target, _async_overlap, phase| {
            if phase != CommitDraftEvalPhase::PreEval {
                return Ok(());
            }
            match target {
                CommitDraftEvalTarget::Batch => {
                    Err(Error::from_reason("simulated batched window eval failure"))
                }
                CommitDraftEvalTarget::DraftWindow(61) => Err(Error::from_reason(
                    "simulated lane 61 optional window failure",
                )),
                CommitDraftEvalTarget::DraftWindow(_) | CommitDraftEvalTarget::DraftContext(_) => {
                    Ok(())
                }
            }
        })));
        let wave2_res = inner
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 61,
                    keep: 1,
                },
                ScheduledVerifyCommit {
                    seq_id: 63,
                    keep: 1,
                },
            ])
            .unwrap();
        assert_eq!(wave2_res.len(), 2);
        assert!(wave2_res[0].is_ok());
        assert!(wave2_res[1].is_ok());
        assert!(inner.has_scheduled_dflash_state(61));
        assert!(inner.has_scheduled_dflash_state(63));
    }

    #[test]
    fn commit_scheduled_dflash_rebuilds_independently_on_shared_batched_failure_and_preserves_target_commits()
     {
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            CommitDraftEvalPhase, CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
            tests::seeded_dflash2_inner,
        };
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;
        use napi::bindgen_prelude::Error;

        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                set_commit_draft_eval_hook_for_test(None);
            }
        }
        let _hook_reset = HookReset;

        let Some(mut inner) = seeded_dflash2_inner(1909) else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-dflash2-r2-2-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 64
        });
        write_test_checkpoint(&dir, &json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&dir, &inner.config).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        inner.attach_dflash2_for_test(draft);

        // Seed two speculative DFlash2 lanes (`seq 71` and `seq 72`) past the sliding
        // window so batched append also exercises rollback restoration cleanly.
        for (seq, tokens) in [
            (
                71u32,
                (1..=18).map(|t| (t % 60) as u32 + 1).collect::<Vec<_>>(),
            ),
            (
                72u32,
                (5..=24).map(|t| (t % 60) as u32 + 1).collect::<Vec<_>>(),
            ),
        ] {
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &tokens, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq).unwrap();
            assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
            inner
                .run_scheduled_prefill_slice(
                    seq,
                    &tokens,
                    &prefix,
                    0,
                    tokens.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .unwrap()
                .eval();
        }

        // Part 1: Real native MLX eval failure on the shared batched projection/flush
        // (`"muse_scheduled_commit_batch"`). Neither lane may re-evaluate the failed
        // shared batched graph: both must roll back off the shared graph, rebuild
        // independently via solo `append_taps`, return `Ok(())`, and keep live DFlash2
        // contexts AND committed target KV frontiers!
        let wave1 = [
            ScheduledVerifyRow {
                seq_id: 71,
                first_position: 18,
                tokens: vec![19, 20, 21],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 72,
                first_position: 20,
                tokens: vec![25, 26],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave1).unwrap().eval();
        let wave1_res = {
            let _fail_batch = mlx_core::array::fail_native_call_at(
                "muse_scheduled_commit_batch",
                "simulated shared batched projection allocation failure",
            );
            inner
                .commit_scheduled_dflash(&[
                    ScheduledVerifyCommit {
                        seq_id: 71,
                        keep: 2,
                    },
                    ScheduledVerifyCommit {
                        seq_id: 72,
                        keep: 1,
                    },
                ])
                .expect("shared batched draft failure must never abort commit_scheduled_dflash")
        };
        assert_eq!(wave1_res.len(), 2);
        assert!(
            wave1_res[0].is_ok(),
            "lane 71 must recover via solo rebuild: {:?}",
            wave1_res[0]
        );
        assert!(
            wave1_res[1].is_ok(),
            "lane 72 must recover via solo rebuild: {:?}",
            wave1_res[1]
        );
        assert!(inner.has_scheduled_dflash_state(71));
        assert!(inner.has_scheduled_dflash_state(72));
        assert_eq!(inner.scheduled_dflash_context_len(71), Some(20));
        assert_eq!(inner.scheduled_dflash_context_len(72), Some(21));
        assert_eq!(inner.scheduled_dflash_frontier(71).unwrap().attn_tokens, 20);
        assert_eq!(inner.scheduled_dflash_frontier(72).unwrap().attn_tokens, 21);

        // Part 2: Shared batched draft failure FOLLOWED by solo draft eval failures on
        // EVERY lane (e.g., GPU OOM during draft eval after target KV already committed).
        // Every lane's target KV commit MUST STILL reach callers as `Ok(())`, while every
        // failing lane's draft state is cleanly invalidated!
        let wave2 = [
            ScheduledVerifyRow {
                seq_id: 71,
                first_position: 20,
                tokens: vec![31, 32],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 72,
                first_position: 21,
                tokens: vec![33, 34, 35],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave2).unwrap().eval();
        set_commit_draft_eval_hook_for_test(Some(Box::new(|target, _async_overlap, phase| {
            if phase != CommitDraftEvalPhase::PreEval {
                return Ok(());
            }
            match target {
                CommitDraftEvalTarget::Batch | CommitDraftEvalTarget::DraftContext(_) => {
                    Err(Error::from_reason("simulated shared + solo draft OOM"))
                }
                CommitDraftEvalTarget::DraftWindow(_) => Ok(()),
            }
        })));
        let wave2_res = inner
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 71,
                    keep: 1,
                },
                ScheduledVerifyCommit {
                    seq_id: 72,
                    keep: 2,
                },
            ])
            .expect("draft eval OOM after target KV commit must preserve Ok results");
        assert_eq!(wave2_res.len(), 2);
        assert!(
            wave2_res[0].is_ok(),
            "lane 71 target commit must stay Ok: {:?}",
            wave2_res[0]
        );
        assert!(
            wave2_res[1].is_ok(),
            "lane 72 target commit must stay Ok: {:?}",
            wave2_res[1]
        );
        assert!(!inner.has_scheduled_dflash_state(71));
        assert!(!inner.has_scheduled_dflash_state(72));
        assert_eq!(inner.scheduled_dflash_frontier(71).unwrap().attn_tokens, 21);
        assert_eq!(inner.scheduled_dflash_frontier(72).unwrap().attn_tokens, 23);
    }

    fn make_dflash2_inner(seed: u64) -> Option<MuseGlimmerInner> {
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

        let mut inner = seeded_dflash2_inner(seed)?;
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-dflash2-sched-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 64
        });
        write_test_checkpoint(&dir, &json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&dir, &inner.config).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        inner.attach_dflash2_for_test(draft);
        Some(inner)
    }

    #[test]
    fn commit_scheduled_dflash_batch_uses_sync_eval_and_recovers_from_completion_time_failure() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            CommitDraftEvalPhase, CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
        };
        use napi::bindgen_prelude::Error;
        use std::sync::{Arc, Mutex};

        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                set_commit_draft_eval_hook_for_test(None);
            }
        }
        let _hook_reset = HookReset;

        let Some(mut inner) = make_dflash2_inner(1910) else {
            return;
        };

        // Seed two speculative DFlash2 lanes past sliding_window=16 so batched append
        // exercises rollback snapshots on wrapped ring buffers.
        for (seq, tokens) in [
            (
                81u32,
                (1..=18).map(|t| (t % 60) as u32 + 1).collect::<Vec<_>>(),
            ),
            (
                82u32,
                (5..=24).map(|t| (t % 60) as u32 + 1).collect::<Vec<_>>(),
            ),
        ] {
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &tokens, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq).unwrap();
            assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
            inner
                .run_scheduled_prefill_slice(
                    seq,
                    &tokens,
                    &prefix,
                    0,
                    tokens.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .unwrap()
                .eval();
        }

        let wave1 = [
            ScheduledVerifyRow {
                seq_id: 81,
                first_position: 18,
                tokens: vec![19, 20, 21],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 82,
                first_position: 20,
                tokens: vec![25, 26],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave1).unwrap().eval();

        // Allow `PreEval` to run `flush_commit_draft_arrays` to completion, then
        // fail in `PostEval` (completion-time error) on the first Batch flush. This proves:
        //   1. On async-overlap hosts (Metal / CUDA), `commit_scheduled_dflash` defers
        //      `CommitDraftEvalTarget::Batch` into ONE single async submit (`async_overlap == true`),
        //      eliminating SYNC #3, while non-overlap hosts still run synchronous checked eval
        //      (`async_overlap == false`) inside `append_committed_taps_batch` before dropping rollbacks, AND
        //   2. On `Batch` failure in either mode, every lane isolates/rebuilds independently via
        //      synchronous per-lane `DraftContext` eval (`async_overlap == false`).
        let expected_batch_async = mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available();
        let events: Arc<Mutex<Vec<(CommitDraftEvalTarget, bool, CommitDraftEvalPhase)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let events_hook = Arc::clone(&events);
        let mut injected_batch_completion_err = false;
        set_commit_draft_eval_hook_for_test(Some(Box::new(move |target, async_overlap, phase| {
            events_hook
                .lock()
                .unwrap()
                .push((target, async_overlap, phase));
            if target == CommitDraftEvalTarget::Batch
                && phase == CommitDraftEvalPhase::PostEval
                && !injected_batch_completion_err
            {
                assert_eq!(
                    async_overlap, expected_batch_async,
                    "Batch commit draft eval must use single-CB async overlap on async hosts \
                     and synchronous checked eval on non-async fallback hosts"
                );
                injected_batch_completion_err = true;
                return Err(Error::from_reason(
                    "simulated GPU completion-time error after batched eval",
                ));
            }
            Ok(())
        })));

        let wave1_res = inner
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 81,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: 82,
                    keep: 1,
                },
            ])
            .expect("completion-time batch failure must recover via per-lane isolation/rebuild");
        assert_eq!(wave1_res.len(), 2);
        assert!(wave1_res[0].is_ok(), "lane 81 failed: {:?}", wave1_res[0]);
        assert!(wave1_res[1].is_ok(), "lane 82 failed: {:?}", wave1_res[1]);

        let recorded = events.lock().unwrap().clone();
        assert!(
            recorded.len() >= 6,
            "expected Batch Pre/Post + solo DraftContext(81/82) Pre/Post, got {recorded:?}"
        );
        assert_eq!(
            recorded[0],
            (
                CommitDraftEvalTarget::Batch,
                expected_batch_async,
                CommitDraftEvalPhase::PreEval
            ),
            "first batch flush PreEval must match host async-overlap mode"
        );
        assert_eq!(
            recorded[1],
            (
                CommitDraftEvalTarget::Batch,
                expected_batch_async,
                CommitDraftEvalPhase::PostEval
            ),
            "first batch flush PostEval must match host async-overlap mode"
        );
        assert!(
            recorded.contains(&(
                CommitDraftEvalTarget::DraftContext(81),
                false,
                CommitDraftEvalPhase::PostEval,
            )),
            "lane 81 must rebuild and synchronously eval solo draft context: {recorded:?}"
        );
        assert!(
            recorded.contains(&(
                CommitDraftEvalTarget::DraftContext(82),
                false,
                CommitDraftEvalPhase::PostEval,
            )),
            "lane 82 must rebuild and synchronously eval solo draft context: {recorded:?}"
        );

        // Exact context lengths prove rollback restored pre-append slots rather than double-appending.
        assert!(inner.has_scheduled_dflash_state(81));
        assert!(inner.has_scheduled_dflash_state(82));
        assert!(inner.has_scheduled_draft_owner(81));
        assert!(inner.has_scheduled_draft_owner(82));
        assert_eq!(inner.scheduled_dflash_context_len(81), Some(20));
        assert_eq!(inner.scheduled_dflash_context_len(82), Some(21));
        assert_eq!(inner.scheduled_dflash_frontier(81).unwrap().attn_tokens, 20);
        assert_eq!(inner.scheduled_dflash_frontier(82).unwrap().attn_tokens, 21);

        // Already-materialized context arrays make `complete_scheduled_draft_state` a clean no-op.
        inner.complete_scheduled_draft_state(&[81, 82]).unwrap();

        // Follow-up wave without injected errors must advance both rebuilt contexts cleanly.
        set_commit_draft_eval_hook_for_test(None);
        let wave2 = [
            ScheduledVerifyRow {
                seq_id: 81,
                first_position: 20,
                tokens: vec![22, 23],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 82,
                first_position: 21,
                tokens: vec![27, 28],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave2).unwrap().eval();
        for res in inner
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 81,
                    keep: 1,
                },
                ScheduledVerifyCommit {
                    seq_id: 82,
                    keep: 2,
                },
            ])
            .unwrap()
        {
            res.unwrap();
        }
        assert_eq!(inner.scheduled_dflash_context_len(81), Some(21));
        assert_eq!(inner.scheduled_dflash_context_len(82), Some(23));
    }

    #[test]
    fn scheduler_downgrades_draft_lost_lanes_to_ar_while_healthy_peers_keep_speculating() {
        use mlx_core::decode_profiler::DecodeProfiler;
        use mlx_core::engine;
        use mlx_core::engine::backend::{ChatBackend, PagedPrefix};
        use mlx_core::engine::hybrid_scheduler::{
            HybridStepExecutor, ScheduledReply, ScheduledTurn,
        };
        use mlx_core::engine::scheduler::{Scheduler, SchedulerAction, StepKind, TurnState};
        use mlx_core::models::gemma4::dspark_decode::tests::{
            tiny_qwen_tokenizer, tiny_turn_config,
        };
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            CommitDraftEvalPhase, CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
        };
        use napi::bindgen_prelude::Error;
        use rand::SeedableRng;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                set_commit_draft_eval_hook_for_test(None);
            }
        }
        let _hook_reset = HookReset;

        fn build_spec_turn(
            inner: &mut MuseGlimmerInner,
            seq: u32,
            prompt: Vec<u32>,
            max_new_tokens: i32,
        ) -> TurnState<
            ScheduledTurn<<MuseGlimmerInner as engine::backend::PagedBackend>::PrefixState>,
        > {
            let mut config = tiny_turn_config(Some(4), max_new_tokens);
            config.reuse_cache = Some(true);
            let mut params = inner.resolve_params(&config);
            params.mtp_adaptive_depth = false;
            params.max_consecutive_tokens = 0;
            params.max_ngram_repeats = 0;
            params.extra_eos_ids.clear();
            let thinking = inner.thinking_setup(&config);
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            let (reply, _rx) = tokio::sync::oneshot::channel();
            let requested_tokens = engine::scheduler::scheduled_materialized_tokens(
                prompt.len() as u32,
                params.max_new_tokens.max(0) as u32,
            );
            let payload = ScheduledTurn::new_for_test(
                format!("muse-owner-{seq}"),
                Some(rand::rngs::StdRng::seed_from_u64(u64::from(seq))),
                tiny_qwen_tokenizer(),
                999,
                config,
                params,
                thinking,
                prompt.clone(),
                prefix,
                true,
                ScheduledReply::Sync(reply),
                engine::penalties::ReasoningTracker::new(thinking.enabled, thinking.budget, &[]),
                Stream::default(DeviceType::Gpu),
                DecodeProfiler::new("muse-r3-1-test", "MuseGlimmer"),
                requested_tokens,
            );
            let cached = payload.prefix.effective_cached_prefix_len() as u32;
            let mut turn = TurnState::new(
                seq,
                prompt,
                cached,
                Vec::new(),
                Some(Arc::new(AtomicBool::new(false))),
                payload,
            )
            .unwrap();
            turn.decode_draft_allowance = 4;
            turn
        }

        // Case 1: Lane A (91) loses its draft context on wave 1 while Lane B (92) stays
        // speculative. Lane B finishes first (shorter budget / faster speculation), so
        // subsequent waves test BOTH mixed (Lane A AR + Lane B DFlash2) AND solo-AR tail
        // waves for Lane A!
        {
            let Some(mut inner) = make_dflash2_inner(1911) else {
                return;
            };
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 32).unwrap();
            let max_a = 12usize;
            let max_b = 10usize;
            scheduler
                .enqueue_turn(build_spec_turn(
                    &mut inner,
                    91,
                    vec![1, 2, 3, 4, 5, 6, 7, 8],
                    max_a as i32,
                ))
                .unwrap();
            scheduler
                .enqueue_turn(build_spec_turn(
                    &mut inner,
                    92,
                    vec![9, 10, 11, 12, 13, 14, 15, 16, 17],
                    max_b as i32,
                ))
                .unwrap();

            // Inject wave-1 completion-time batch failure + solo rebuild failure ONLY for lane 91.
            let expected_batch_async = mlx_core::accelerator::supports_async_overlap()
                || mlx_core::accelerator::cuda_ops_available();
            let mut failed_batch_once = false;
            set_commit_draft_eval_hook_for_test(Some(Box::new(
                move |target, async_overlap, phase| match (target, phase) {
                    (CommitDraftEvalTarget::Batch, CommitDraftEvalPhase::PostEval)
                        if !failed_batch_once =>
                    {
                        assert_eq!(
                            async_overlap, expected_batch_async,
                            "batched commit draft eval must match host async-overlap capability"
                        );
                        failed_batch_once = true;
                        Err(Error::from_reason(
                            "simulated wave-1 completion-time batch draft failure",
                        ))
                    }
                    (CommitDraftEvalTarget::DraftContext(91), CommitDraftEvalPhase::PostEval) => {
                        Err(Error::from_reason(
                            "simulated lane 91 solo draft rebuild completion failure",
                        ))
                    }
                    _ => Ok(()),
                },
            )));

            let mut decode_waves = 0usize;
            let mut lane_a_ar_waves_after_loss = 0usize;
            let mut lane_b_spec_waves_after_loss = 0usize;
            let mut mixed_waves = 0usize;
            let mut lane_a_solo_ar_waves = 0usize;
            let mut completed = std::collections::HashMap::new();

            for _ in 0..80 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                match action {
                    SchedulerAction::Idle => break,
                    SchedulerAction::Stepped {
                        plan,
                        completed: done,
                        ..
                    } => {
                        let decode_rows: Vec<_> = plan
                            .rows
                            .iter()
                            .filter(|p| p.kind == StepKind::Decode)
                            .collect();
                        if !decode_rows.is_empty() {
                            decode_waves += 1;
                            if decode_waves == 1 {
                                assert_eq!(
                                    decode_rows.len(),
                                    2,
                                    "wave 1 must decode both speculative lanes together"
                                );
                                // Wave 1: BOTH lanes committed accepted tokens cleanly, while
                                // lane 91 lost its draft owner (and was downgraded to AR) and
                                // lane 92 kept its DFlash2 context and speculation state.
                                assert!(!inner.has_scheduled_draft_owner(91));
                                assert!(inner.has_scheduled_draft_owner(92));
                                let turn_a = scheduler
                                    .turns()
                                    .find(|t| t.seq_id == 91)
                                    .expect("lane 91 still running after wave 1");
                                assert!(
                                    turn_a.payload.scheduled_speculation.is_none(),
                                    "downgraded lane 91 must clear scheduled_speculation"
                                );
                                assert_eq!(
                                    turn_a.decode_draft_allowance, 0,
                                    "downgraded lane 91 must clear decode_draft_allowance"
                                );
                                assert!(
                                    turn_a.payload.generated_tokens.len() >= 2,
                                    "lane 91 must keep prefill seed + wave-1 committed tokens, got {}",
                                    turn_a.payload.generated_tokens.len()
                                );
                                let turn_b = scheduler
                                    .turns()
                                    .find(|t| t.seq_id == 92)
                                    .expect("lane 92 still running after wave 1");
                                assert!(
                                    turn_b.payload.scheduled_speculation.is_some(),
                                    "healthy lane 92 must retain scheduled_speculation"
                                );
                                assert_eq!(turn_b.decode_draft_allowance, 4);
                                assert!(
                                    turn_b.payload.generated_tokens.len() >= 2,
                                    "lane 92 must keep prefill seed + wave-1 committed tokens, got {}",
                                    turn_b.payload.generated_tokens.len()
                                );
                            } else {
                                let mut a_ar = false;
                                let mut b_spec = false;
                                for p in &decode_rows {
                                    if p.seq_id == 91 {
                                        assert_eq!(
                                            p.num_tokens, 1,
                                            "downgraded lane 91 must plan cap=0 (num_tokens=1)"
                                        );
                                        lane_a_ar_waves_after_loss += 1;
                                        a_ar = true;
                                    } else if p.seq_id == 92 {
                                        assert!(
                                            p.num_tokens > 1,
                                            "healthy lane 92 must keep speculating (num_tokens={})",
                                            p.num_tokens
                                        );
                                        lane_b_spec_waves_after_loss += 1;
                                        b_spec = true;
                                    }
                                }
                                if a_ar && b_spec {
                                    mixed_waves += 1;
                                } else if a_ar && decode_rows.len() == 1 {
                                    lane_a_solo_ar_waves += 1;
                                }
                            }
                        }
                        for turn in done {
                            assert!(
                                turn.payload.failure.is_none(),
                                "seq {} failed: {:?}",
                                turn.seq_id,
                                turn.payload.failure
                            );
                            completed.insert(turn.seq_id, turn);
                        }
                    }
                    _ => {}
                }
            }
            set_commit_draft_eval_hook_for_test(None);

            assert_eq!(completed.len(), 2, "both turns must complete cleanly");
            assert!(
                lane_a_ar_waves_after_loss >= 2,
                "lane 91 must execute subsequent AR waves after losing draft state"
            );
            assert!(
                lane_b_spec_waves_after_loss >= 1 && mixed_waves >= 1,
                "healthy lane 92 must keep speculating alongside downgraded AR lane 91 \
                 (b_spec={lane_b_spec_waves_after_loss}, mixed={mixed_waves})"
            );
            assert!(
                lane_a_solo_ar_waves >= 1,
                "lane 91 must also finish cleanly in solo AR waves after lane 92 completes"
            );
            for (seq, expected_len) in [(91u32, max_a), (92u32, max_b)] {
                let turn = completed.get(&seq).unwrap();
                assert_eq!(turn.payload.generated_tokens.len(), expected_len);
                assert_eq!(turn.payload.finish_reason, "length");
                let mut expected_kv = turn.payload.prompt_tokens.clone();
                expected_kv.extend_from_slice(&turn.payload.generated_tokens[..expected_len - 1]);
                assert_eq!(
                    inner.paged_adapter().unwrap().request_tokens_for(seq),
                    Some(expected_kv.as_slice()),
                    "seq {seq} target KV history must match committed frontier exactly"
                );
            }
        }

        // Case 2: BOTH lanes (93 & 94) lose their draft contexts on wave 1, and BOTH
        // finish cleanly through all-AR waves (`pending_token_emitted == true`,
        // `scheduled_speculation == None`, `cap == 0`).
        {
            let Some(mut inner) = make_dflash2_inner(1912) else {
                return;
            };
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 32).unwrap();
            let max_tokens = 10usize;
            scheduler
                .enqueue_turn(build_spec_turn(
                    &mut inner,
                    93,
                    vec![2, 3, 4, 5, 6, 7, 8, 9],
                    max_tokens as i32,
                ))
                .unwrap();
            scheduler
                .enqueue_turn(build_spec_turn(
                    &mut inner,
                    94,
                    vec![10, 11, 12, 13, 14, 15, 16, 17, 18],
                    max_tokens as i32,
                ))
                .unwrap();

            set_commit_draft_eval_hook_for_test(Some(Box::new(
                |target, _async_overlap, phase| match (target, phase) {
                    (CommitDraftEvalTarget::Batch, CommitDraftEvalPhase::PostEval)
                    | (CommitDraftEvalTarget::DraftContext(_), CommitDraftEvalPhase::PostEval) => {
                        Err(Error::from_reason(
                            "simulated wave-1 draft OOM across all lanes",
                        ))
                    }
                    _ => Ok(()),
                },
            )));

            let mut decode_waves = 0usize;
            let mut both_ar_waves = 0usize;
            let mut completed = std::collections::HashMap::new();

            for _ in 0..80 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                match action {
                    SchedulerAction::Idle => break,
                    SchedulerAction::Stepped {
                        plan,
                        completed: done,
                        ..
                    } => {
                        let decode_rows: Vec<_> = plan
                            .rows
                            .iter()
                            .filter(|p| p.kind == StepKind::Decode)
                            .collect();
                        if !decode_rows.is_empty() {
                            decode_waves += 1;
                            if decode_waves == 1 {
                                assert_eq!(
                                    decode_rows.len(),
                                    2,
                                    "wave 1 must decode both speculative lanes together"
                                );
                                assert!(!inner.has_scheduled_draft_owner(93));
                                assert!(!inner.has_scheduled_draft_owner(94));
                                for seq in [93u32, 94u32] {
                                    let turn = scheduler
                                        .turns()
                                        .find(|t| t.seq_id == seq)
                                        .expect("lane still running after wave 1");
                                    assert!(turn.payload.scheduled_speculation.is_none());
                                    assert_eq!(turn.decode_draft_allowance, 0);
                                    assert!(turn.payload.generated_tokens.len() >= 2);
                                }
                            } else {
                                for p in &decode_rows {
                                    assert_eq!(p.num_tokens, 1);
                                }
                                if decode_rows.len() == 2 {
                                    both_ar_waves += 1;
                                }
                            }
                        }
                        for turn in done {
                            assert!(
                                turn.payload.failure.is_none(),
                                "seq {} failed: {:?}",
                                turn.seq_id,
                                turn.payload.failure
                            );
                            completed.insert(turn.seq_id, turn);
                        }
                    }
                    _ => {}
                }
            }
            set_commit_draft_eval_hook_for_test(None);

            assert_eq!(
                completed.len(),
                2,
                "both all-AR downgraded turns must finish"
            );
            assert!(
                both_ar_waves >= 2,
                "both lanes must step together autoregressively after losing draft state"
            );
            for seq in [93u32, 94u32] {
                let turn = completed.get(&seq).unwrap();
                assert_eq!(turn.payload.generated_tokens.len(), max_tokens);
                assert_eq!(turn.payload.finish_reason, "length");
                let mut expected_kv = turn.payload.prompt_tokens.clone();
                expected_kv.extend_from_slice(&turn.payload.generated_tokens[..max_tokens - 1]);
                assert_eq!(
                    inner.paged_adapter().unwrap().request_tokens_for(seq),
                    Some(expected_kv.as_slice()),
                    "seq {seq} target KV history must match committed frontier exactly"
                );
            }
        }
    }

    #[test]
    fn sampled_adaptive_dflash2_stays_scheduled_and_completes_solo_and_concurrent() {
        use mlx_core::decode_profiler::DecodeProfiler;
        use mlx_core::engine;
        use mlx_core::engine::backend::{ChatBackend, PagedPrefix};
        use mlx_core::engine::cmd::ChatCmd;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerState, HybridStepExecutor, ScheduledReply, ScheduledTurn,
        };
        use mlx_core::engine::scheduler::{Scheduler, SchedulerAction, StepKind, TurnState};
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer;
        use rand::SeedableRng;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        fn sampled_adaptive_config(max_new_tokens: i32) -> ChatConfig {
            ChatConfig {
                enable_mtp: Some(true),
                mtp_depth: None,
                mtp_adaptive_depth: None,
                temperature: Some(1.0),
                top_p: Some(0.95),
                top_k: Some(64),
                max_new_tokens: Some(max_new_tokens),
                reuse_cache: Some(true),
                include_reasoning: Some(false),
                ..ChatConfig::default()
            }
        }

        fn build_sampled_adaptive_turn(
            inner: &mut MuseGlimmerInner,
            seq: u32,
            prompt: Vec<u32>,
            max_new_tokens: i32,
        ) -> TurnState<
            ScheduledTurn<<MuseGlimmerInner as engine::backend::PagedBackend>::PrefixState>,
        > {
            let config = sampled_adaptive_config(max_new_tokens);
            let mut params = inner.resolve_params(&config);
            assert!(
                params.mtp_adaptive_depth,
                "default Muse-Glimmer 1.5 DFlash2 config must resolve mtp_adaptive_depth=true"
            );
            assert_eq!(
                params.sampling_config.and_then(|s| s.temperature),
                Some(1.0),
                "sampled turn must preserve temperature=1.0"
            );
            params.max_consecutive_tokens = 0;
            params.max_ngram_repeats = 0;
            params.extra_eos_ids.clear();
            let draft_allowance = inner.scheduled_draft_allowance(&params);
            assert!(
                draft_allowance > 0,
                "DFlash2 scheduled draft allowance must be positive"
            );
            let thinking = inner.thinking_setup(&config);
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            let (reply, _rx) = tokio::sync::oneshot::channel();
            let requested_tokens = engine::scheduler::scheduled_materialized_tokens(
                prompt.len() as u32,
                params.max_new_tokens.max(0) as u32,
            );
            let payload = ScheduledTurn::new_for_test(
                format!("muse-sampled-owner-{seq}"),
                Some(rand::rngs::StdRng::seed_from_u64(u64::from(seq) + 700)),
                tiny_qwen_tokenizer(),
                999,
                config,
                params,
                thinking,
                prompt.clone(),
                prefix,
                true,
                ScheduledReply::Sync(reply),
                engine::penalties::ReasoningTracker::new(thinking.enabled, thinking.budget, &[]),
                Stream::default(DeviceType::Gpu),
                DecodeProfiler::new("muse-sampled-dflash2-test", "MuseGlimmer"),
                requested_tokens,
            );
            let cached = payload.prefix.effective_cached_prefix_len() as u32;
            let mut turn = TurnState::new(
                seq,
                prompt,
                cached,
                Vec::new(),
                Some(Arc::new(AtomicBool::new(false))),
                payload,
            )
            .unwrap();
            turn.decode_draft_allowance = draft_allowance;
            turn
        }

        // Part 1: Verify backend capability + HybridSchedulerState barrier/exclusive routing
        // keep sampled adaptive DFlash2 turns on the scheduled lane (sync + streaming).
        {
            let Some(inner) = make_dflash2_inner(1920) else {
                return;
            };
            assert!(inner.supports_scheduled_speculation());
            assert!(inner.supports_adaptive_scheduled_speculation());
            assert!(inner.supports_sampled_adaptive_scheduled_speculation());
            assert!(inner.scheduled_sampled_rows());

            let cfg = sampled_adaptive_config(12);
            let params = inner.resolve_params(&cfg);
            assert!(params.mtp_adaptive_depth);

            let state = HybridSchedulerState::new(inner).expect("construct Muse scheduler state");
            for streaming in [false, true] {
                assert!(
                    !state.adaptive_requires_exclusive_lane(&params, streaming),
                    "sampled adaptive Muse-Glimmer DFlash2 (streaming={streaming}) must stay on the scheduled lane"
                );
                let (cmd, _keep): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
                    let (tx, rx) = mlx_core::model_thread::stream_channel(4);
                    (
                        ChatCmd::StreamSessionStart {
                            messages: Vec::new(),
                            config: cfg.clone(),
                            stream_tx: tx,
                            cancelled: Arc::new(AtomicBool::new(false)),
                        },
                        Box::new(rx),
                    )
                } else {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    (
                        ChatCmd::SessionStart {
                            messages: Vec::new(),
                            config: cfg.clone(),
                            reply: tx,
                            cancelled: Arc::new(AtomicBool::new(false)),
                        },
                        Box::new(rx),
                    )
                };
                assert!(
                    !state.chat_requires_barrier_with_concurrency(&cmd, false),
                    "sampled adaptive Muse-Glimmer DFlash2 (streaming={streaming}, solo) must not require barrier"
                );
                assert!(
                    !state.chat_requires_barrier_with_concurrency(&cmd, true),
                    "sampled adaptive Muse-Glimmer DFlash2 (streaming={streaming}, concurrent) must not require barrier"
                );
            }
        }

        // Part 2: Solo sampled adaptive DFlash2 turn completes cleanly through Scheduler +
        // HybridStepExecutor with DFlash2 speculation.
        {
            let Some(mut inner) = make_dflash2_inner(1921) else {
                return;
            };
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 32).unwrap();
            let max_tokens = 12usize;
            scheduler
                .enqueue_turn(build_sampled_adaptive_turn(
                    &mut inner,
                    101,
                    vec![1, 2, 3, 4, 5, 6, 7, 8],
                    max_tokens as i32,
                ))
                .unwrap();

            let mut spec_decode_waves = 0usize;
            let mut completed = Vec::new();
            for _ in 0..80 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                match action {
                    SchedulerAction::Idle => break,
                    SchedulerAction::Stepped {
                        plan,
                        completed: done,
                        ..
                    } => {
                        for row in &plan.rows {
                            if row.kind == StepKind::Decode && row.num_tokens > 1 {
                                spec_decode_waves += 1;
                            }
                        }
                        for turn in done {
                            assert!(
                                turn.payload.failure.is_none(),
                                "solo sampled adaptive seq {} failed: {:?}",
                                turn.seq_id,
                                turn.payload.failure
                            );
                            completed.push(turn);
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(completed.len(), 1);
            assert!(
                spec_decode_waves >= 1,
                "solo sampled adaptive turn must execute speculative DFlash2 decode waves"
            );
            let turn = &completed[0];
            assert_eq!(turn.payload.generated_tokens.len(), max_tokens);
            assert_eq!(turn.payload.finish_reason, "length");
            let mut expected_kv = turn.payload.prompt_tokens.clone();
            expected_kv.extend_from_slice(&turn.payload.generated_tokens[..max_tokens - 1]);
            assert_eq!(
                inner.paged_adapter().unwrap().request_tokens_for(101),
                Some(expected_kv.as_slice()),
                "solo sampled adaptive target KV history must match committed frontier"
            );
        }

        // Part 3: 2-lane concurrent sampled adaptive DFlash2 turns complete cleanly together
        // through Scheduler + HybridStepExecutor.
        {
            let Some(mut inner) = make_dflash2_inner(1922) else {
                return;
            };
            let mut scheduler = Scheduler::<_, (), ()>::new(2, 32).unwrap();
            let max_a = 12usize;
            let max_b = 10usize;
            scheduler
                .enqueue_turn(build_sampled_adaptive_turn(
                    &mut inner,
                    111,
                    vec![1, 2, 3, 4, 5, 6, 7, 8],
                    max_a as i32,
                ))
                .unwrap();
            scheduler
                .enqueue_turn(build_sampled_adaptive_turn(
                    &mut inner,
                    112,
                    vec![9, 10, 11, 12, 13, 14, 15, 16, 17],
                    max_b as i32,
                ))
                .unwrap();

            let mut concurrent_spec_waves = 0usize;
            let mut completed = std::collections::HashMap::new();
            for _ in 0..80 {
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                match action {
                    SchedulerAction::Idle => break,
                    SchedulerAction::Stepped {
                        plan,
                        completed: done,
                        ..
                    } => {
                        let spec_decode_rows = plan
                            .rows
                            .iter()
                            .filter(|row| row.kind == StepKind::Decode && row.num_tokens > 1)
                            .count();
                        if spec_decode_rows == 2 {
                            concurrent_spec_waves += 1;
                        }
                        for turn in done {
                            assert!(
                                turn.payload.failure.is_none(),
                                "concurrent sampled adaptive seq {} failed: {:?}",
                                turn.seq_id,
                                turn.payload.failure
                            );
                            completed.insert(turn.seq_id, turn);
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(
                completed.len(),
                2,
                "both concurrent sampled adaptive turns must finish"
            );
            assert!(
                concurrent_spec_waves >= 1,
                "2-lane concurrent sampled adaptive turns must step together speculatively"
            );
            for (seq, expected_len) in [(111u32, max_a), (112u32, max_b)] {
                let turn = completed.get(&seq).unwrap();
                assert_eq!(turn.payload.generated_tokens.len(), expected_len);
                assert_eq!(turn.payload.finish_reason, "length");
                let mut expected_kv = turn.payload.prompt_tokens.clone();
                expected_kv.extend_from_slice(&turn.payload.generated_tokens[..expected_len - 1]);
                assert_eq!(
                    inner.paged_adapter().unwrap().request_tokens_for(seq),
                    Some(expected_kv.as_slice()),
                    "seq {seq} target KV history must match committed frontier"
                );
            }
        }
    }

    #[test]
    fn wired_limit_bytes_and_admit_paged_speculative_decode_for_dflash2() {
        use mlx_core::engine::backend::{ChatBackend, PagedBackend};
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::stream::WiredResidency;

        // Without DFlash2 attached, sampled adaptive scheduled speculation is false and
        // `admit_paged_speculative_decode` retains the default missing-core error.
        let Some(mut plain_inner) = seeded_dflash2_inner(1923) else {
            return;
        };
        assert!(!plain_inner.supports_sampled_adaptive_scheduled_speculation());
        let plain_params = plain_inner.resolve_params(&ChatConfig::default());
        assert!(
            PagedBackend::admit_paged_speculative_decode(&mut plain_inner, &plain_params).is_err(),
            "without DFlash2, admit_paged_speculative_decode keeps the default error"
        );

        // With DFlash2 attached:
        // 1. `wired_limit_bytes()` never returns `Some(usize::MAX)` when `WiredResidency` is
        //    absent, and returns `None` when `WiredResidency` is installed.
        // 2. `admit_paged_speculative_decode()` returns `Ok(false)` so any ownerless or
        //    forced-barrier turn degrades cleanly to paged AR instead of crashing.
        let Some(mut inner) = make_dflash2_inner(1924) else {
            return;
        };
        let unwired = ChatBackend::wired_limit_bytes(&inner);
        assert_ne!(unwired, Some(usize::MAX));
        if let Some(bytes) = unwired {
            assert!(bytes > 0);
        }

        let clock = mlx_paged_attn::residency::Clock::new(600.0).unwrap();
        inner.set_wired_for_test(Some(WiredResidency::for_test(clock)));
        assert_eq!(
            ChatBackend::wired_limit_bytes(&inner),
            None,
            "installed WiredResidency must suppress per-turn WiredLimitContext"
        );

        let params = inner.resolve_params(&ChatConfig {
            enable_mtp: Some(true),
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(64),
            ..ChatConfig::default()
        });
        assert!(
            !PagedBackend::admit_paged_speculative_decode(&mut inner, &params).unwrap(),
            "DFlash2 must decline paged barrier speculation cleanly with Ok(false)"
        );
    }

    #[test]
    fn mpp_verify_paged_ragged_matches_varlen_reference_full_int8_and_swa_bf16() {
        use std::sync::{Arc, Mutex};

        use mlx_core::array::{DType, MxArray};
        use mlx_core::models::muse_glimmer::attention::MuseGlimmerAttention;
        use mlx_core::models::muse_glimmer::config::{LayerKind, MuseGlimmerTextConfig};
        use mlx_core::models::muse_glimmer::kv_cache::{WindowCarrier, paged_window_for_kind};
        use mlx_core::models::quantized_linear::LinearProj;
        use mlx_core::nn::Linear;
        use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, PagedRaggedRow};
        use mlx_core::transformer::{Activations, AttentionKind};
        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{BlockAllocator, LayerKVPool, PagedAttentionConfig};

        const HIDDEN: usize = 64;
        const NUM_HEADS: usize = 32;
        const NUM_KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 128;
        const BLOCK_SIZE: u32 = 16;

        fn scaled_linear(in_dim: u32, out_dim: u32, scale: f64) -> LinearProj {
            let weight = Linear::new(in_dim, out_dim, Some(false))
                .unwrap()
                .get_weight()
                .mul_scalar(scale)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            weight.eval();
            LinearProj::Standard(Linear::from_weights(&weight, None).unwrap())
        }

        fn build_attention(seed: u64, sliding_window: Option<usize>) -> MuseGlimmerAttention {
            unsafe { mlx_sys::mlx_seed(seed) };
            let (kind, rope_theta, win) = match sliding_window {
                Some(w) => (LayerKind::Sliding, 500_000.0f32, w),
                None => (LayerKind::Full, 0.0f32, 2048),
            };
            let cfg = MuseGlimmerTextConfig {
                hidden_size: HIDDEN,
                intermediate_size: HIDDEN * 2,
                num_hidden_layers: 1,
                num_attention_heads: NUM_HEADS,
                num_key_value_heads: NUM_KV_HEADS,
                head_dim: HEAD_DIM,
                vocab_size: 256,
                sliding_window: win,
                max_position_embeddings: 4096,
                rms_norm_eps: 1e-5,
                post_norm_eps: 1e-8,
                qk_scale_factor: 3.87,
                output_multiplier: 0.196_116_13,
                final_logit_softcapping: 20.0,
                tie_word_embeddings: false,
                layer_kinds: vec![kind],
                layer_rope_theta: vec![rope_theta],
            };
            let q_dim = (NUM_HEADS * HEAD_DIM) as u32;
            let kv_dim = (NUM_KV_HEADS * HEAD_DIM) as u32;
            MuseGlimmerAttention::from_projections(
                &cfg,
                0,
                false,
                scaled_linear(HIDDEN as u32, q_dim, 0.25),
                scaled_linear(HIDDEN as u32, kv_dim, 0.25),
                scaled_linear(HIDDEN as u32, kv_dim, 0.25),
                scaled_linear(q_dim, HIDDEN as u32, 0.25),
                scaled_linear(HIDDEN as u32, q_dim, 0.25),
            )
            .unwrap()
        }

        fn build_adapter(
            dtype: MetalDtype,
            sliding_window: Option<u32>,
            num_blocks: u32,
            force_varlen: bool,
        ) -> Option<PagedKVCacheAdapter> {
            let cfg = PagedAttentionConfig {
                block_size: BLOCK_SIZE,
                num_kv_heads: NUM_KV_HEADS as u32,
                head_size: HEAD_DIM as u32,
                num_layers: 1,
                ..PagedAttentionConfig::default()
            };
            let pool = match LayerKVPool::new_for_test(cfg, num_blocks, 1, dtype) {
                Ok(p) => Arc::new(p),
                Err(err) if err.contains("No Metal device found") => return None,
                Err(err) => panic!("LayerKVPool::new_for_test failed: {err}"),
            };
            let allocator = Arc::new(Mutex::new(BlockAllocator::new(
                num_blocks, num_blocks, BLOCK_SIZE,
            )));
            let mut adapter = match sliding_window {
                Some(w) => PagedKVCacheAdapter::new_sliding(allocator, pool, BLOCK_SIZE, w, 2048),
                None => PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE),
            }
            .unwrap();
            if dtype == MetalDtype::Int8 {
                adapter.set_activations(Activations::Auto);
            }
            if force_varlen {
                adapter.force_portable_prefill();
            }
            Some(adapter)
        }

        fn run_parity_case(
            label: &str,
            seed: u64,
            dtype: MetalDtype,
            sliding_window: Option<u32>,
            lanes: &[(u32, usize, usize)],
            tol: f32,
            expect_int8_q_launches: Option<bool>,
        ) {
            let total_tokens: usize = lanes.iter().map(|&(_, p, v)| p + v).sum();
            let num_blocks =
                ((total_tokens as u32) / BLOCK_SIZE + lanes.len() as u32 * 4 + 32).max(64);
            let Some(mut mpp_adapter) = build_adapter(dtype, sliding_window, num_blocks, false)
            else {
                return;
            };
            let mut ref_adapter = build_adapter(dtype, sliding_window, num_blocks, true).unwrap();
            let attn = build_attention(seed, sliding_window.map(|w| w as usize));

            let kind = match sliding_window {
                Some(w) => AttentionKind::SlidingWindow { sliding_window: w },
                None => AttentionKind::Full,
            };
            let prefill_window = paged_window_for_kind(kind, WindowCarrier::ExplicitMask).unwrap();
            let decode_window = paged_window_for_kind(kind, WindowCarrier::KernelArgument).unwrap();

            // Seed identical prefill prefixes into both adapters; for SWA layers, also
            // prune retired blocks to `null_block` to verify Pass::Verify never touches
            // retired pages past `sliding_window`.
            for &(seq_id, prefix_len, _) in lanes {
                unsafe { mlx_sys::mlx_seed(seed + u64::from(seq_id) * 17) };
                let x_pre = MxArray::random_normal(
                    &[1, prefix_len as i64, HIDDEN as i64],
                    0.0,
                    0.5,
                    Some(DType::BFloat16),
                )
                .unwrap();
                x_pre.eval();
                let pre_tokens: Vec<u32> = (0..prefix_len)
                    .map(|i| ((seq_id as usize * 31 + i) % 250) as u32 + 1)
                    .collect();
                for adapter in [&mut mpp_adapter, &mut ref_adapter] {
                    adapter.begin_request(seq_id).unwrap();
                    adapter.record_tokens(&pre_tokens).unwrap();
                    let pre_out = attn
                        .forward_paged(&x_pre, adapter, 0, 0, 0, true, prefill_window)
                        .unwrap();
                    pre_out.eval();
                    if sliding_window.is_some() {
                        let _ = adapter.prune_sliding_window_for(seq_id).unwrap();
                    }
                }
            }

            let mpp_before = mpp_adapter.tile_query_launches();
            let ref_before = ref_adapter.tile_query_launches();

            // Build verify wave inputs + ragged metadata + hoisted slot mapping.
            let mut ragged_rows = Vec::with_capacity(lanes.len());
            let mut positions = Vec::new();
            for &(seq_id, prefix_len, verify_len) in lanes {
                let ver_tokens: Vec<u32> = (0..verify_len)
                    .map(|i| ((seq_id as usize * 37 + prefix_len + i) % 250) as u32 + 1)
                    .collect();
                for adapter in [&mut mpp_adapter, &mut ref_adapter] {
                    adapter.activate_request(seq_id).unwrap();
                    adapter.record_tokens(&ver_tokens).unwrap();
                }
                ragged_rows.push(PagedRaggedRow {
                    seq_id,
                    first_logical_position: prefix_len as u32,
                    query_len: verify_len as u32,
                });
                for off in 0..verify_len {
                    positions.push((prefix_len + off) as i32);
                }
            }

            let total_rows = positions.len() as i64;
            unsafe { mlx_sys::mlx_seed(seed + 9999) };
            let x_wave = MxArray::random_normal(
                &[total_rows, 1, HIDDEN as i64],
                0.0,
                0.5,
                Some(DType::BFloat16),
            )
            .unwrap();
            x_wave.eval();
            let offsets = MxArray::from_int32(&positions, &[total_rows]).unwrap();

            let (mpp_slots, mpp_total) =
                mpp_adapter.build_ragged_slot_mapping(&ragged_rows).unwrap();
            let (ref_slots, ref_total) =
                ref_adapter.build_ragged_slot_mapping(&ragged_rows).unwrap();

            let mpp_out = attn
                .forward_paged_ragged_with_slot_mapping(
                    &x_wave,
                    &mut mpp_adapter,
                    0,
                    &ragged_rows,
                    &offsets,
                    decode_window,
                    false,
                    Some((&mpp_slots, mpp_total)),
                )
                .unwrap();
            let ref_out = attn
                .forward_paged_ragged_with_slot_mapping(
                    &x_wave,
                    &mut ref_adapter,
                    0,
                    &ragged_rows,
                    &offsets,
                    decode_window,
                    false,
                    Some((&ref_slots, ref_total)),
                )
                .unwrap();
            MxArray::eval_arrays(&[&mpp_out, &ref_out]).unwrap();

            let mpp_after = mpp_adapter.tile_query_launches();
            let ref_after = ref_adapter.tile_query_launches();
            assert_eq!(
                ref_after, ref_before,
                "{label}: reference adapter with force_portable_prefill must not dispatch MPP"
            );
            let mpp_bf16_delta = mpp_after[0] - mpp_before[0];
            let mpp_i8_delta = mpp_after[1] - mpp_before[1];
            if mpp_adapter.paged_prefill_attention_supported() {
                assert!(
                    mpp_bf16_delta + mpp_i8_delta >= lanes.len() as u64,
                    "{label}: expected >= {} MPP Pass::Verify launches, got bf16={mpp_bf16_delta} i8={mpp_i8_delta}",
                    lanes.len()
                );
                if let Some(expect_i8) = expect_int8_q_launches
                    && mpp_adapter.int8_queries_from().is_some()
                {
                    assert_eq!(
                        mpp_i8_delta > 0,
                        expect_i8,
                        "{label}: unexpected INT8 query launch state (bf16={mpp_bf16_delta}, i8={mpp_i8_delta})"
                    );
                }
            }

            let mpp_vals = mpp_out.to_float32().unwrap();
            let ref_vals = ref_out.to_float32().unwrap();
            assert_eq!(mpp_vals.len(), ref_vals.len());
            assert!(
                mpp_vals.iter().all(|v| v.is_finite()),
                "{label}: non-finite MPP output"
            );
            let max_abs_err = mpp_vals
                .iter()
                .zip(ref_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_err <= tol,
                "{label}: MPP Pass::Verify + PrefillGateScopeGuard vs varlen max_abs_err={max_abs_err:.5} > tol={tol}"
            );
        }

        // 1. Full NoPE, INT8 KV, 1 lane, short ctx (< 256 -> BF16 Q over INT8 KV)
        run_parity_case(
            "full_int8_1lane_short",
            4101,
            MetalDtype::Int8,
            None,
            &[(1, 48, 8)],
            0.03,
            Some(false),
        );
        // 2. Full NoPE, INT8 KV + INT8 Q8Q, 1 lane, long ctx (>= 256)
        run_parity_case(
            "full_int8_1lane_q8q",
            4102,
            MetalDtype::Int8,
            None,
            &[(2, 280, 8)],
            0.06,
            Some(true),
        );
        // 3. Full NoPE, INT8 KV, 4 concurrent uniform 8-row lanes (including one straddling
        //    the 256 INT8-query threshold so 2-piece split + PrefillGateScopeGuard is tested!)
        run_parity_case(
            "full_int8_4lanes_uniform",
            4103,
            MetalDtype::Int8,
            None,
            &[(10, 48, 8), (11, 260, 8), (12, 320, 8), (13, 252, 8)],
            0.06,
            Some(true),
        );
        // 4. Full NoPE, INT8 KV, 4 concurrent MIXED verify (8, 4, 3) + AR peer (1)
        run_parity_case(
            "full_int8_4lanes_mixed_with_ar",
            4104,
            MetalDtype::Int8,
            None,
            &[(20, 300, 8), (21, 96, 1), (22, 280, 4), (23, 64, 3)],
            0.06,
            Some(true),
        );
        // 5. SWA RoPE, BF16 KV, sliding_window=64, pos > sliding_window with pruned blocks, 1 lane
        run_parity_case(
            "swa_bf16_1lane_pruned",
            4105,
            MetalDtype::BFloat16,
            Some(64),
            &[(30, 120, 8)],
            0.03,
            None,
        );
        // 6. SWA RoPE, BF16 KV, sliding_window=64, 4 concurrent lanes mixing pos < W,
        //    pos > W (pruned), verify (8, 8, 5), and AR peer (1)
        run_parity_case(
            "swa_bf16_4lanes_mixed_pruned",
            4106,
            MetalDtype::BFloat16,
            Some(64),
            &[(40, 140, 8), (41, 32, 8), (42, 110, 1), (43, 96, 5)],
            0.03,
            None,
        );
    }

    #[test]
    fn dflash2_guard_slots_avoid_wrap_copy_and_preserve_batch_rollback() {
        use mlx_core::array::{DType, MxArray};
        use mlx_core::models::muse_glimmer::dflash2::{
            MuseDflash2Context, load_muse_dflash2_from_dir,
        };
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            CommitDraftEvalPhase, CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
            tests::seeded_dflash2_inner,
        };
        use mlx_core::models::qwen3_5::dflash2::{DRAFT_RING_GUARD_SLOTS, write_test_checkpoint};
        use napi::bindgen_prelude::Error;

        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                set_commit_draft_eval_hook_for_test(None);
            }
        }
        let _hook_reset = HookReset;

        let Some(inner_for_cfg) = seeded_dflash2_inner(4201) else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-dflash2-guard-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 16,
            "vocab_size": 64
        });
        write_test_checkpoint(&dir, &json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&dir, &inner_for_cfg.config).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        // 1. Production 2048-window ring stays within Metal NAX 2112-row key cap:
        //    sliding_window (2048) + reserve (8) + guard_slots (16) + query_rows (8) = 2080 <= 2112.
        let mut prod_cfg = draft.config.clone();
        prod_cfg.sliding_window = 2048;
        let prod_ctx = MuseDflash2Context::new(&prod_cfg);
        assert_eq!(DRAFT_RING_GUARD_SLOTS, 16);
        assert_eq!(prod_ctx.cache.logical_len(), 0);
        let prod_ring_slots =
            prod_cfg.sliding_window + (prod_cfg.block_size + 1) + DRAFT_RING_GUARD_SLOTS;
        assert_eq!(prod_ring_slots, 2072);
        assert!(prod_ring_slots + (prod_cfg.block_size + 1) <= 2112);

        // 2. With sliding_window = 16, guard_slots = 16, block_size = 7:
        //    physical slots = 16 + 8 + 16 = 40; appending past wrap (> 40) must NEVER
        //    overwrite live slots (`will_overwrite_live_slots(8) == false` and
        //    `snapshot_for_append_lazy(8)` collects 0 saved GPU arrays -> 0-copy, 0-sync!).
        let mut ctx = MuseDflash2Context::new(&draft.config);
        // Walk well past ring wrap (slots = 16 + 8 + 16 = 40 -> walk to 56).
        for step in 0..7usize {
            let tap0 =
                MxArray::random_normal(&[1, 8, 256], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
            let tap1 =
                MxArray::random_normal(&[1, 8, 256], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
            let ids: Vec<u32> = (0..8).map(|i| ((step * 8 + i) % 60) as u32 + 1).collect();
            assert!(
                !ctx.cache.will_overwrite_live_slots(8),
                "step {step} (pos={}): guard slots must prevent overwriting live ring slots",
                ctx.committed_len()
            );
            let rb = ctx.snapshot_for_append_lazy(8).unwrap();
            let mut saved = Vec::new();
            rb.collect_saved_arrays(&mut saved);
            assert!(
                saved.is_empty(),
                "step {step} (pos={}): snapshot_for_append_lazy must be 0-copy (got {} arrays)",
                ctx.committed_len(),
                saved.len()
            );
            ctx.append_taps(&draft, &[tap0, tap1], &ids).unwrap();
            ctx.eval_state().unwrap();
        }
        assert_eq!(ctx.committed_len(), 56);

        // 3. After wrapping past `slots = 40` on two concurrent lanes in `MuseGlimmerInner`,
        //    an injected completion-time batch failure still recovers both lanes cleanly
        //    (via single-CB async batch -> per-lane sync isolation on async-overlap hosts,
        //    or synchronous batch rollback -> solo `append_taps` rebuild on non-async hosts).
        let Some(mut inner) = make_dflash2_inner(4202) else {
            return;
        };
        for (seq, len) in [(121u32, 44usize), (122u32, 48usize)] {
            let tokens: Vec<u32> = (0..len)
                .map(|i| ((seq as usize * 7 + i) % 60) as u32 + 1)
                .collect();
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &tokens, &[], true, 0, 8)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq).unwrap();
            assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
            inner
                .run_scheduled_prefill_slice(
                    seq,
                    &tokens,
                    &prefix,
                    0,
                    tokens.len(),
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .unwrap()
                .eval();
        }

        let wave = [
            ScheduledVerifyRow {
                seq_id: 121,
                first_position: 44,
                tokens: vec![11, 12, 13, 14],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 122,
                first_position: 48,
                tokens: vec![21, 22, 23],
                speculative: true,
            },
        ];
        inner.verify_scheduled_dflash(&wave).unwrap().eval();

        let expected_batch_async = mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available();
        let mut failed_once = false;
        set_commit_draft_eval_hook_for_test(Some(Box::new(move |target, async_overlap, phase| {
            if target == CommitDraftEvalTarget::Batch
                && phase == CommitDraftEvalPhase::PostEval
                && !failed_once
            {
                assert_eq!(
                    async_overlap, expected_batch_async,
                    "batched commit draft eval must match host async-overlap capability"
                );
                failed_once = true;
                return Err(Error::from_reason(
                    "simulated post-wrap guard-slot batch completion failure",
                ));
            }
            Ok(())
        })));
        let res = inner
            .commit_scheduled_dflash(&[
                ScheduledVerifyCommit {
                    seq_id: 121,
                    keep: 3,
                },
                ScheduledVerifyCommit {
                    seq_id: 122,
                    keep: 2,
                },
            ])
            .unwrap();
        set_commit_draft_eval_hook_for_test(None);

        assert!(res[0].is_ok());
        assert!(res[1].is_ok());
        assert!(inner.has_scheduled_dflash_state(121));
        assert!(inner.has_scheduled_dflash_state(122));
        assert_eq!(inner.scheduled_dflash_context_len(121), Some(47));
        assert_eq!(inner.scheduled_dflash_context_len(122), Some(50));
        assert_eq!(
            inner.scheduled_dflash_frontier(121).unwrap().attn_tokens,
            47
        );
        assert_eq!(
            inner.scheduled_dflash_frontier(122).unwrap().attn_tokens,
            50
        );
    }

    fn make_d128_tree_pair(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
    ) -> Option<(MuseGlimmerInner, MuseGlimmerInner)> {
        make_d128_tree_pair_with_top_k(seed, full_int8, rope_traditional, 8)
    }

    fn make_d128_tree_pair_with_top_k(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
        selector_top_k: usize,
    ) -> Option<(MuseGlimmerInner, MuseGlimmerInner)> {
        make_d128_tree_pair_with_layers(seed, full_int8, rope_traditional, selector_top_k, 4)
    }

    fn make_d128_tree_pair_with_layers(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
        selector_top_k: usize,
        num_layers: usize,
    ) -> Option<(MuseGlimmerInner, MuseGlimmerInner)> {
        make_d128_tree_pair_with_capacity(
            seed,
            full_int8,
            rope_traditional,
            selector_top_k,
            num_layers,
            64,
            64,
        )
    }

    fn make_d128_tree_pair_with_capacity(
        seed: u64,
        full_int8: bool,
        rope_traditional: bool,
        selector_top_k: usize,
        num_layers: usize,
        initial_blocks: u32,
        max_blocks: u32,
    ) -> Option<(MuseGlimmerInner, MuseGlimmerInner)> {
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_d128_tree_inner_with_capacity;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

        let mut a = seeded_d128_tree_inner_with_capacity(
            seed,
            full_int8,
            rope_traditional,
            num_layers,
            initial_blocks,
            max_blocks,
        )?;
        let mut b = seeded_d128_tree_inner_with_capacity(
            seed,
            full_int8,
            rope_traditional,
            num_layers,
            initial_blocks,
            max_blocks,
        )?;
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-d128-tree-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let target_layer_ids = if num_layers == 4 {
            vec![0usize, 2, 3]
        } else {
            vec![0usize, num_layers / 2 - 1, num_layers - 1]
        };
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": selector_top_k,
                "target_layer_ids": target_layer_ids
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 512,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": num_layers,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 32,
            "vocab_size": 64
        });
        write_test_checkpoint(&dir, &json).unwrap();
        let draft_a = load_muse_dflash2_from_dir(&dir, &a.config).unwrap().0;
        let draft_b = load_muse_dflash2_from_dir(&dir, &b.config).unwrap().0;
        let _ = std::fs::remove_dir_all(&dir);
        a.attach_dflash2_for_test(draft_a);
        b.attach_dflash2_for_test(draft_b);
        Some((a, b))
    }

    fn seed_d128(inner: &mut MuseGlimmerInner, seq: u32, tokens: &[u32], draft: bool) -> Vec<f32> {
        let prefix = match inner
            .prepare_scheduled_prefix(seq, tokens, &[], false, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(prefix) => prefix,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(seq).unwrap();
        if draft {
            assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
        }
        let logits = inner
            .run_scheduled_prefill_slice(
                seq,
                tokens,
                &prefix,
                0,
                tokens.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap();
        logits.eval();
        logits.to_float32().unwrap().to_vec()
    }

    fn step_1d_decode_logits(inner: &mut MuseGlimmerInner, seq: u32, token: u32) -> Vec<f32> {
        let logits = inner
            .run_paged_decode_step_batched(&[(seq, token)])
            .unwrap();
        logits.eval();
        inner
            .finish_scheduled_decode_batch(&[(seq, token)])
            .unwrap();
        logits.to_float32().unwrap().to_vec()
    }

    fn argmax_of(vals: &[f32]) -> u32 {
        vals.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
            .unwrap()
    }

    /// Pin Group 1 (SWA) blocks with dummy filler sequences until `free_blocks == target_free`,
    /// without touching Group 0 (Full) blocks or `active_scheduled_seqs`.
    fn pin_swa_free_blocks_down_to(
        inner: &mut MuseGlimmerInner,
        target_free: u32,
        mut next_filler_seq: u32,
    ) {
        let swa = inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .sliding_adapter_mut()
            .unwrap();
        let bs = swa.block_size() as usize;
        // Stay comfortably below `logical_max_tokens = 512` (32 blocks) per filler seq.
        const MAX_BLOCKS_PER_FILLER: u32 = 24;
        loop {
            let free = swa.block_telemetry().unwrap().free_blocks;
            if free <= target_free {
                break;
            }
            let take = (free - target_free).min(MAX_BLOCKS_PER_FILLER);
            let filler_seq = next_filler_seq;
            next_filler_seq += 1;
            swa.begin_request(filler_seq).unwrap();
            let tokens = vec![4u32; take as usize * bs];
            swa.record_tokens_for(filler_seq, &tokens).unwrap();
        }
        assert_eq!(swa.block_telemetry().unwrap().free_blocks, target_free);
    }

    #[test]
    fn muse_qkv_prep_d128_matches_unfused_prefill_and_verify_swa_bf16_and_full_int8() {
        use mlx_core::models::muse_glimmer::attention::{
            take_muse_qkv_prep_call_count, with_muse_qkv_prep_disabled,
        };

        for rope_traditional in [false, true] {
            let Some((mut fused, mut unfused)) =
                make_d128_tree_pair(5101 + u64::from(rope_traditional), true, rope_traditional)
            else {
                return;
            };

            // 1. Prefill parity across SWA BF16 RoPE (layers 0..2) + Full INT8 NoPE (layer 3),
            //    spanning past `sliding_window = 32` and multiple 16-token blocks.
            let prompt: Vec<u32> = (0..40).map(|i| ((i * 5 + 3) % 60) as u32 + 1).collect();
            let _ = take_muse_qkv_prep_call_count();
            let fused_prefill = seed_d128(&mut fused, 201, &prompt, true);
            let fused_prefill_calls = take_muse_qkv_prep_call_count();
            assert_eq!(
                fused_prefill_calls, 4,
                "expected muse_qkv_prep_d128 to run on all 4 layers (3 SWA BF16 + 1 Full INT8), rope_traditional={rope_traditional}"
            );

            let unfused_prefill =
                with_muse_qkv_prep_disabled(|| seed_d128(&mut unfused, 201, &prompt, true));
            assert_eq!(take_muse_qkv_prep_call_count(), 0);

            let prefill_err = fused_prefill
                .iter()
                .zip(&unfused_prefill)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                prefill_err < 0.05,
                "muse_qkv_prep_d128 prefill max err {prefill_err} (rope_traditional={rope_traditional})"
            );

            // Seed a second sequence so we also test multi-lane ragged verify parity.
            let prompt2: Vec<u32> = (0..24).map(|i| ((i * 7 + 11) % 60) as u32 + 1).collect();
            let _ = take_muse_qkv_prep_call_count();
            let _ = seed_d128(&mut fused, 202, &prompt2, true);
            assert_eq!(take_muse_qkv_prep_call_count(), 4);
            with_muse_qkv_prep_disabled(|| {
                let _ = seed_d128(&mut unfused, 202, &prompt2, true);
            });
            assert_eq!(take_muse_qkv_prep_call_count(), 0);

            // 2. Single-lane 8-row verify parity (fused `muse_qkv_prep_d128` + `q_staged`).
            let solo_row = [ScheduledVerifyRow {
                seq_id: 201,
                first_position: 40,
                tokens: vec![5, 6, 7, 8, 9, 10, 11, 12],
                speculative: true,
            }];
            let _ = take_muse_qkv_prep_call_count();
            let fused_solo = fused.verify_scheduled_dflash(&solo_row).unwrap();
            fused_solo.eval();
            let fused_solo_vals = fused_solo.to_float32().unwrap().to_vec();
            assert_eq!(
                take_muse_qkv_prep_call_count(),
                4,
                "solo 8-row verify must invoke muse_qkv_prep_d128 on all 4 layers"
            );
            let unfused_solo_vals = with_muse_qkv_prep_disabled(|| {
                let out = unfused.verify_scheduled_dflash(&solo_row).unwrap();
                out.eval();
                out.to_float32().unwrap().to_vec()
            });
            assert_eq!(take_muse_qkv_prep_call_count(), 0);
            let solo_err = fused_solo_vals
                .iter()
                .zip(&unfused_solo_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                solo_err < 0.05,
                "muse_qkv_prep_d128 solo verify max err {solo_err} (rope_traditional={rope_traditional})"
            );
            fused
                .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                    seq_id: 201,
                    keep: 4,
                }])
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();
            unfused
                .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                    seq_id: 201,
                    keep: 4,
                }])
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();

            // 3. Multi-lane ragged verify parity (seq 201: 8 rows + seq 202: 5 rows).
            let ragged_rows = [
                ScheduledVerifyRow {
                    seq_id: 201,
                    first_position: 44,
                    tokens: vec![13, 14, 15, 16, 17, 18, 19, 20],
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 202,
                    first_position: 24,
                    tokens: vec![21, 22, 23, 24, 25],
                    speculative: true,
                },
            ];
            let _ = take_muse_qkv_prep_call_count();
            let fused_ragged = fused.verify_scheduled_dflash(&ragged_rows).unwrap();
            fused_ragged.eval();
            let fused_ragged_vals = fused_ragged.to_float32().unwrap().to_vec();
            assert_eq!(
                take_muse_qkv_prep_call_count(),
                4,
                "2-lane ragged verify must invoke one batched muse_qkv_prep_d128 per layer across all 4 layers"
            );
            let unfused_ragged_vals = with_muse_qkv_prep_disabled(|| {
                let out = unfused.verify_scheduled_dflash(&ragged_rows).unwrap();
                out.eval();
                out.to_float32().unwrap().to_vec()
            });
            assert_eq!(take_muse_qkv_prep_call_count(), 0);
            let ragged_err = fused_ragged_vals
                .iter()
                .zip(&unfused_ragged_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                ragged_err < 0.05,
                "muse_qkv_prep_d128 ragged verify max err {ragged_err} (rope_traditional={rope_traditional})"
            );
            for res in fused
                .commit_scheduled_dflash(&[
                    ScheduledVerifyCommit {
                        seq_id: 201,
                        keep: 3,
                    },
                    ScheduledVerifyCommit {
                        seq_id: 202,
                        keep: 2,
                    },
                ])
                .unwrap()
            {
                res.unwrap();
            }
            for res in unfused
                .commit_scheduled_dflash(&[
                    ScheduledVerifyCommit {
                        seq_id: 201,
                        keep: 3,
                    },
                    ScheduledVerifyCommit {
                        seq_id: 202,
                        keep: 2,
                    },
                ])
                .unwrap()
            {
                res.unwrap();
            }

            // 4. Subsequent 1-token paged decode validates K/V pages written by `muse_qkv_prep_d128`.
            let dec_fused = step_1d_decode_logits(&mut fused, 201, 31);
            let dec_unfused = step_1d_decode_logits(&mut unfused, 201, 31);
            let dec_err = dec_fused
                .iter()
                .zip(&dec_unfused)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                dec_err < 0.05,
                "post-muse_qkv_prep_d128 decode max err {dec_err} (rope_traditional={rope_traditional})"
            );
        }
    }

    #[test]
    fn solo_verify_tree_greedy_and_suppressed_token_match_1d_decode() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::attention::take_muse_qkv_prep_call_count;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::with_muse_verify_tree_fixed_rows;
        use rand::{SeedableRng, rngs::StdRng};

        let Some((mut tree_inner, mut ref_inner)) = make_d128_tree_pair(5201, true, false) else {
            return;
        };

        // Prompt containing a repeated 8-token span so SAM `LookupIndex` triggers.
        let mut prompt: Vec<u32> = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let first_logits_tree = seed_d128(&mut tree_inner, 301, &prompt, true);
        let first_logits_ref = seed_d128(&mut ref_inner, 301, &prompt, false);
        let mut anchor = argmax_of(&first_logits_tree);
        assert_eq!(anchor, argmax_of(&first_logits_ref));
        prompt.push(anchor);

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 7;

        let mut rng = StdRng::seed_from_u64(0x1234_5678);
        let mut history = prompt;

        // Run 3 consecutive greedy solo verify-tree cycles at T=16 and compare token-for-token
        // against clean 1D AR decode.
        for cycle in 0..3usize {
            let pos = tree_inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(301)
                .unwrap();
            let _ = take_muse_qkv_prep_call_count();
            let solo_out = with_muse_verify_tree_fixed_rows(Some(16), || {
                tree_inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: 301,
                        anchor,
                        first_position: pos,
                        max_nodes: 16,
                        max_depth: 15,
                        token_history: &history,
                        params: &greedy_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng,
                    })
                    .unwrap()
            })
            .expect("greedy solo verify tree must run on D=128 Metal runtime");

            assert!(
                take_muse_qkv_prep_call_count() >= 4,
                "cycle {cycle}: solo verify tree must hit fused muse_qkv_prep_d128"
            );
            assert!(solo_out.trailing_empty_row_error.is_none());
            let tree_res = solo_out.tree;
            assert!(!tree_res.emitted_tokens.is_empty());
            assert_eq!(tree_res.accepted_nodes.len(), tree_res.emitted_tokens.len());
            assert_eq!(tree_res.accepted_nodes[0], 0);
            assert!(tree_res.tree_nodes >= 2 && tree_res.tree_nodes <= 16);
            assert!(tree_res.accepted_nodes.windows(2).all(|w| w[0] < w[1]));

            tree_inner
                .commit_scheduled_solo_verify_tree(
                    301,
                    &tree_res.accepted_nodes,
                    tree_res.is_contiguous_prefix,
                    &tree_res.emitted_tokens,
                )
                .unwrap();

            // Match every emitted token against sequential 1D decode on `ref_inner`.
            let mut ref_anchor = anchor;
            for (step_idx, &emitted) in tree_res.emitted_tokens.iter().enumerate() {
                let ref_logits = step_1d_decode_logits(&mut ref_inner, 301, ref_anchor);
                let ref_tok = argmax_of(&ref_logits);
                assert_eq!(
                    emitted, ref_tok,
                    "cycle {cycle} step {step_idx}: solo greedy tree token {emitted} != 1D AR {ref_tok}"
                );
                ref_anchor = ref_tok;
            }
            history.extend_from_slice(&tree_res.emitted_tokens);
            anchor = *tree_res.emitted_tokens.last().unwrap();
            assert_eq!(
                tree_inner.scheduled_dflash_context_len(301),
                Some(history.len() as i32 - 1)
            );
        }

        // Now exercise `suppressed_open_token`: suppress the exact unmasked argmax of row 0
        // and confirm greedy solo tree emits the exact 2nd-best token matching 1D masked AR!
        let pos = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(301)
            .unwrap();
        let ref_logits = step_1d_decode_logits(&mut ref_inner, 301, anchor);
        let unmasked_top = argmax_of(&ref_logits);
        let mut masked_ref = ref_logits.clone();
        masked_ref[unmasked_top as usize] = f32::NEG_INFINITY;
        let expected_suppressed = argmax_of(&masked_ref);
        assert_ne!(expected_suppressed, unmasked_top);

        let suppressed_out = with_muse_verify_tree_fixed_rows(Some(12), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 301,
                    anchor,
                    first_position: pos,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: Some(unmasked_top),
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("suppressed greedy solo verify tree must run");
        assert_eq!(
            suppressed_out.tree.emitted_tokens[0], expected_suppressed,
            "suppressed_open_token={unmasked_top} must be masked out on row 0"
        );
        tree_inner
            .commit_scheduled_solo_verify_tree(
                301,
                &suppressed_out.tree.accepted_nodes[..1],
                true,
                &suppressed_out.tree.emitted_tokens[..1],
            )
            .unwrap();

        // Parking via `release_scheduled_speculation` must drop SAM lookup heap cleanly.
        tree_inner.release_scheduled_speculation(301);
        assert!(tree_inner.begin_scheduled_dflash(301, pos + 1).unwrap());

        // Directly verify SAM `LookupIndex` heap accounting in `MuseDflash2Context::resident_bytes()`
        // and full heap release on `reset_lookup_for_turn()`.
        let mut sam_ctx = mlx_core::models::muse_glimmer::dflash2::MuseDflash2Context::new(
            &mlx_core::models::qwen3_5::dflash2::tiny_dflash2_config(),
        );
        let base_bytes = sam_ctx.resident_bytes();
        sam_ctx.sync_lookup_history(&history);
        assert!(sam_ctx.lookup.heap_bytes() > 0);
        assert_eq!(
            sam_ctx.resident_bytes(),
            base_bytes + sam_ctx.lookup.heap_bytes()
        );
        sam_ctx.reset_lookup_for_turn();
        assert_eq!(sam_ctx.lookup.heap_bytes(), 0);
        assert_eq!(sam_ctx.resident_bytes(), base_bytes);
    }

    #[test]
    fn solo_verify_tree_noncontig_tile1_compaction_and_abort_rollback_parity() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::verify_and_compact_custom_tree_for_test;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::with_muse_verify_tree_fixed_rows;
        use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
        use rand::{SeedableRng, rngs::StdRng};

        let Some((mut tree_inner, mut ref_inner)) = make_d128_tree_pair(5301, true, false) else {
            return;
        };

        let prompt: Vec<u32> = (0..36).map(|i| ((i * 3 + 5) % 60) as u32 + 1).collect();
        let _ = seed_d128(&mut tree_inner, 401, &prompt, true);
        let _ = seed_d128(&mut ref_inner, 401, &prompt, false);

        // 1. Open a solo verify tree and ABORT it — verify KV cursor, recorded tokens,
        //    and draft context length roll back cleanly with zero corruption.
        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 7;
        let mut rng = StdRng::seed_from_u64(0x9999_0001);
        let mut history = prompt.clone();
        history.push(7);
        let opened = with_muse_verify_tree_fixed_rows(Some(14), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 401,
                    anchor: 7,
                    first_position: 36,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        });
        assert!(opened.is_some());
        tree_inner.abort_scheduled_solo_verify_tree(401);
        assert_eq!(
            tree_inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(401)
                .unwrap(),
            36,
            "abort must roll back every speculative KV row across all groups"
        );
        assert_eq!(tree_inner.scheduled_dflash_context_len(401), Some(36));

        // 2. Construct an explicit 12-node branching tree with a Tile-1 (`row >= 8`) branch:
        //    Branch A: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8
        //    Branch B: 1 -> 9 -> 10 -> 11  (rows 9, 10, 11 live in Tile 1!)
        let tokens: Vec<u32> = vec![7, 11, 21, 22, 23, 24, 25, 26, 27, 31, 32, 33];
        let parent: Vec<i32> = vec![-1, 0, 1, 2, 3, 4, 5, 6, 7, 1, 9, 10];
        let depth: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4];
        let mut ancestors_mask = vec![0u32; tokens.len()];
        for i in 0..tokens.len() {
            ancestors_mask[i] = if i == 0 {
                1u32
            } else {
                ancestors_mask[parent[i] as usize] | (1u32 << i)
            };
        }
        let custom_tree = VerifyTree {
            tokens: tokens.clone(),
            parent,
            depth,
            ancestors_mask,
            conv_taps: vec![[0; 4]; tokens.len()],
            draft_probs: vec![1.0; tokens.len()],
            estimates: vec![1.0; tokens.len()],
            caps: vec![1.0; tokens.len()],
            on_chain: vec![false; tokens.len()],
        };

        // Commit the non-contiguous Tile-1 path `[0, 1, 9, 10]` (tokens `[7, 11, 31, 32]`),
        // exercising `compact_kv_path_all` on BOTH SWA BF16 (`kv_mode = 1`) and Full INT8
        // (`kv_mode = 3`) plus non-contiguous `append_taps_path`.
        let keep_nodes = [0usize, 1, 9, 10];
        let path_tokens = [7u32, 11, 31, 32];
        let emitted = [11u32, 31, 32, 42];
        let tree_argmax = verify_and_compact_custom_tree_for_test(
            &mut tree_inner,
            401,
            &custom_tree,
            &keep_nodes,
            &emitted,
            None,
        )
        .unwrap();

        // Compare per-node greedy argmax along `[0, 1, 9, 10]` AND subsequent decode logits
        // against clean sequential 1D decode of `[7, 11, 31, 32]` on `ref_inner`.
        for (&node_idx, &tok) in keep_nodes.iter().zip(&path_tokens) {
            let ref_logits = step_1d_decode_logits(&mut ref_inner, 401, tok);
            let ref_top = argmax_of(&ref_logits);
            assert_eq!(
                tree_argmax[node_idx], ref_top,
                "Tile-1 non-contiguous tree node {node_idx} (tok {tok}) argmax {} != 1D AR {ref_top}",
                tree_argmax[node_idx]
            );
        }

        assert_eq!(
            tree_inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(401)
                .unwrap(),
            40
        );
        assert_eq!(tree_inner.scheduled_dflash_context_len(401), Some(40));
        let recorded = tree_inner
            .paged_adapter()
            .unwrap()
            .request_tokens_for(401)
            .unwrap();
        assert_eq!(&recorded[36..40], &path_tokens);

        // Follow-up decode token proves compacted SWA BF16 + Full INT8 KV slots match 1D decode.
        let post_tree_logits = step_1d_decode_logits(&mut tree_inner, 401, 42);
        let post_ref_logits = step_1d_decode_logits(&mut ref_inner, 401, 42);
        let post_err = post_tree_logits
            .iter()
            .zip(&post_ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            post_err < 0.05,
            "post-Tile-1 compaction decode max err {post_err} exceeds tolerance"
        );
    }

    #[test]
    fn solo_verify_tree_sampled_matches_contract_and_commits_cleanly() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::with_muse_verify_tree_fixed_rows;
        use mlx_core::models::qwen3_5::verify_tree::sampled::sampled_tree_kernel_supported;
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        if !sampled_tree_kernel_supported() {
            return;
        }
        let Some((mut tree_inner, _)) = make_d128_tree_pair(5401, true, false) else {
            return;
        };

        let mut prompt: Vec<u32> = vec![
            3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 3, 4, 5, 6, 7, 8,
        ];
        let first_logits = seed_d128(&mut tree_inner, 501, &prompt, true);
        let mut anchor = argmax_of(&first_logits);
        prompt.push(anchor);
        let mut history = prompt;

        // 1. Unsupported sampled params (non-neutral repetition penalty) must return Ok(None)
        //    WITHOUT consuming RNG or mutating KV state.
        let mut penalized = extract_chat_params(&ChatConfig {
            temperature: Some(0.8),
            top_k: Some(16),
            top_p: Some(0.95),
            repetition_penalty: Some(1.15),
            ..Default::default()
        });
        penalized.mtp_depth = 7;
        let mut probe_rng = StdRng::seed_from_u64(0xCAFE_BABE);
        let expected_rng_val = StdRng::seed_from_u64(0xCAFE_BABE).random::<u64>();
        let declined = tree_inner
            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                seq_id: 501,
                anchor,
                first_position: 24,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &penalized,
                suppressed_open_token: None,
                stop_tokens: &[63],
                rng: &mut probe_rng,
            })
            .unwrap();
        assert!(declined.is_none());
        assert_eq!(probe_rng.random::<u64>(), expected_rng_val);
        assert_eq!(
            tree_inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(501)
                .unwrap(),
            24
        );

        // 2. Run 3 consecutive sampled (`T = 0.8`) multi-child Plackett-Luce verify-tree cycles.
        let mut sampled_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.8),
            top_k: Some(16),
            top_p: Some(0.95),
            ..Default::default()
        });
        sampled_params.mtp_depth = 7;
        let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);

        for cycle in 0..3usize {
            let pos = tree_inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(501)
                .unwrap();
            let solo_out = with_muse_verify_tree_fixed_rows(Some(16), || {
                tree_inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: 501,
                        anchor,
                        first_position: pos,
                        max_nodes: 16,
                        max_depth: 15,
                        token_history: &history,
                        params: &sampled_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng,
                    })
                    .unwrap()
            })
            .expect("sampled solo verify tree must run on D=128 Metal runtime");

            assert!(solo_out.trailing_empty_row_error.is_none());
            let tree_res = solo_out.tree;
            assert!(!tree_res.emitted_tokens.is_empty());
            assert_eq!(tree_res.accepted_nodes.len(), tree_res.emitted_tokens.len());
            assert_eq!(tree_res.accepted_nodes[0], 0);
            assert!(tree_res.tree_nodes >= 2 && tree_res.tree_nodes <= 16);
            assert!(tree_res.accepted_nodes.windows(2).all(|w| w[0] < w[1]));
            assert!(
                tree_res.emitted_tokens.iter().all(|&tok| tok < 64),
                "cycle {cycle}: emitted token out of vocab range: {:?}",
                tree_res.emitted_tokens
            );

            tree_inner
                .commit_scheduled_solo_verify_tree(
                    501,
                    &tree_res.accepted_nodes,
                    tree_res.is_contiguous_prefix,
                    &tree_res.emitted_tokens,
                )
                .unwrap();

            history.extend_from_slice(&tree_res.emitted_tokens);
            anchor = *tree_res.emitted_tokens.last().unwrap();
            let expected_committed = pos + tree_res.accepted_nodes.len() as u32;
            assert_eq!(
                tree_inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(501)
                    .unwrap(),
                expected_committed
            );
            assert_eq!(
                tree_inner.scheduled_dflash_context_len(501),
                Some(expected_committed as i32)
            );
        }

        // Subsequent 1D decode step produces finite logits after sampled tree commits.
        let final_logits = step_1d_decode_logits(&mut tree_inner, 501, anchor);
        assert!(final_logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn solo_verify_tree_decode_ahead_prefetch_hit_and_invalidation() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            take_muse_decode_ahead_counts, with_muse_verify_tree_fixed_rows,
        };
        use rand::{SeedableRng, rngs::StdRng};

        if !mlx_core::accelerator::supports_async_overlap()
            && !mlx_core::accelerator::cuda_ops_available()
        {
            return;
        }
        let Some((mut tree_inner, mut ref_inner)) = make_d128_tree_pair(5501, true, false) else {
            return;
        };

        let mut prompt: Vec<u32> = (0..32).map(|i| ((i * 5 + 3) % 60) as u32 + 1).collect();
        let first_logits_tree = seed_d128(&mut tree_inner, 601, &prompt, true);
        let first_logits_ref = seed_d128(&mut ref_inner, 601, &prompt, false);
        let anchor0 = argmax_of(&first_logits_tree);
        assert_eq!(anchor0, argmax_of(&first_logits_ref));
        prompt.push(anchor0);

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 7;
        let mut rng = StdRng::seed_from_u64(0x5501_AAAA);
        let mut history = prompt;

        // 1. Cycle 0 (cold): no prefetched lattice before commit; commit stages
        //    DecodeAhead prefetch for `(next_anchor, committed)`.
        let _ = take_muse_decode_ahead_counts();
        assert_eq!(tree_inner.prefetched_tree_lattice_key(601), None);
        let cycle0 = with_muse_verify_tree_fixed_rows(Some(12), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 601,
                    anchor: anchor0,
                    first_position: 32,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("cycle 0 solo verify tree");
        assert_eq!(take_muse_decode_ahead_counts(), (0, 0));
        tree_inner
            .commit_scheduled_solo_verify_tree(
                601,
                &cycle0.tree.accepted_nodes,
                cycle0.tree.is_contiguous_prefix,
                &cycle0.tree.emitted_tokens,
            )
            .unwrap();

        let mut ref_anchor = anchor0;
        for &emitted in &cycle0.tree.emitted_tokens {
            let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, 601, ref_anchor));
            assert_eq!(emitted, ref_tok);
            ref_anchor = ref_tok;
        }
        history.extend_from_slice(&cycle0.tree.emitted_tokens);
        let anchor1 = *cycle0.tree.emitted_tokens.last().unwrap();
        let pos1 = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(601)
            .unwrap();
        assert_eq!(
            tree_inner.prefetched_tree_lattice_key(601),
            Some((anchor1, pos1)),
            "solo tree commit must stage DecodeAhead prefetched lattice for next anchor"
        );

        // 2. Cycle 1 (matching anchor & position): MUST hit the prefetched lattice
        //    with zero invalidation and preserve exact 1D AR parity!
        let _ = take_muse_decode_ahead_counts();
        let cycle1 = with_muse_verify_tree_fixed_rows(Some(12), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 601,
                    anchor: anchor1,
                    first_position: pos1,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("cycle 1 solo verify tree");
        assert_eq!(
            take_muse_decode_ahead_counts(),
            (1, 0),
            "matching (anchor, first_position) must hit DecodeAhead prefetch"
        );
        tree_inner
            .commit_scheduled_solo_verify_tree(
                601,
                &cycle1.tree.accepted_nodes,
                cycle1.tree.is_contiguous_prefix,
                &cycle1.tree.emitted_tokens,
            )
            .unwrap();
        for &emitted in &cycle1.tree.emitted_tokens {
            let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, 601, ref_anchor));
            assert_eq!(emitted, ref_tok);
            ref_anchor = ref_tok;
        }
        history.extend_from_slice(&cycle1.tree.emitted_tokens);
        let anchor2 = *cycle1.tree.emitted_tokens.last().unwrap();
        let pos2 = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(601)
            .unwrap();
        assert_eq!(
            tree_inner.prefetched_tree_lattice_key(601),
            Some((anchor2, pos2))
        );

        // 3. Anchor mismatch MUST invalidate the prefetched lattice and recompute cleanly.
        let alt_anchor = ((anchor2 + 7) % 58) + 1;
        assert_ne!(alt_anchor, anchor2);
        let _ = take_muse_decode_ahead_counts();
        let mismatch_out = with_muse_verify_tree_fixed_rows(Some(8), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 601,
                    anchor: alt_anchor,
                    first_position: pos2,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("mismatch cycle must still succeed via fresh draft");
        assert_eq!(
            take_muse_decode_ahead_counts(),
            (0, 1),
            "mismatched anchor must invalidate DecodeAhead prefetch and recompute"
        );
        // Abort the mismatch cycle so KV rolls back cleanly to `pos2`.
        tree_inner.abort_scheduled_solo_verify_tree(601);
        assert_eq!(tree_inner.prefetched_tree_lattice_key(601), None);

        // 4. Commit another cycle to stage a fresh prefetch, then verify abort clears it.
        let cycle2 = with_muse_verify_tree_fixed_rows(Some(8), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 601,
                    anchor: anchor2,
                    first_position: pos2,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("cycle 2 solo verify tree");
        tree_inner
            .commit_scheduled_solo_verify_tree(
                601,
                &cycle2.tree.accepted_nodes,
                cycle2.tree.is_contiguous_prefix,
                &cycle2.tree.emitted_tokens,
            )
            .unwrap();
        let anchor3 = *cycle2.tree.emitted_tokens.last().unwrap();
        let pos3 = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(601)
            .unwrap();
        assert_eq!(
            tree_inner.prefetched_tree_lattice_key(601),
            Some((anchor3, pos3))
        );
        let _ = take_muse_decode_ahead_counts();
        tree_inner.abort_scheduled_solo_verify_tree(601);
        assert_eq!(tree_inner.prefetched_tree_lattice_key(601), None);
        assert_eq!(take_muse_decode_ahead_counts(), (0, 1));

        // 5. Parking via `release_scheduled_speculation` clears any staged prefetch.
        let cycle3 = with_muse_verify_tree_fixed_rows(Some(8), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 601,
                    anchor: anchor3,
                    first_position: pos3,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("cycle 3 solo verify tree");
        tree_inner
            .commit_scheduled_solo_verify_tree(
                601,
                &cycle3.tree.accepted_nodes,
                cycle3.tree.is_contiguous_prefix,
                &cycle3.tree.emitted_tokens,
            )
            .unwrap();
        let pos4 = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(601)
            .unwrap();
        assert!(tree_inner.prefetched_tree_lattice_key(601).is_some());
        tree_inner.release_scheduled_speculation(601);
        assert_eq!(tree_inner.prefetched_tree_lattice_key(601), None);
        assert!(tree_inner.begin_scheduled_dflash(601, pos4).unwrap());
        assert_eq!(tree_inner.prefetched_tree_lattice_key(601), None);
        let _ = mismatch_out;
    }

    #[test]
    fn solo_verify_tree_commit_async_settle_and_swa_only_prune() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::verify_and_compact_custom_tree_for_test;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            take_muse_solo_tree_commit_settle_counts, with_muse_verify_tree_fixed_rows,
        };
        use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
        use rand::{SeedableRng, rngs::StdRng};

        if !mlx_core::accelerator::supports_async_overlap()
            && !mlx_core::accelerator::cuda_ops_available()
        {
            return;
        }
        // `seeded_d128_tree_inner` has `sliding_window = 32`, `block_size = 16`, `num_blocks = 64`.
        let Some((mut tree_inner, mut ref_inner)) = make_d128_tree_pair(5601, true, false) else {
            return;
        };

        // 45-token prompt: `(45 - 32) / 16 == 0`, so block 0 stays live after prefill.
        let prompt: Vec<u32> = (0..45).map(|i| ((i * 3 + 7) % 58) as u32 + 1).collect();
        let _ = seed_d128(&mut tree_inner, 701, &prompt, true);
        let _ = seed_d128(&mut ref_inner, 701, &prompt, false);

        // Part A: Non-contiguous Tile-1 commit (`45 -> 49`) crosses `(49 - 32)/16 == 1`,
        // but solo decode has ample SWA free headroom -> MUST take the fully-async
        // settle path `(1, 0, 0)` (no blocking Group 0 OR Group 1 GPU drain!).
        let tokens: Vec<u32> = vec![7, 11, 21, 22, 23, 24, 25, 26, 27, 31, 32, 33];
        let parent: Vec<i32> = vec![-1, 0, 1, 2, 3, 4, 5, 6, 7, 1, 9, 10];
        let depth: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4];
        let mut ancestors_mask = vec![0u32; tokens.len()];
        for i in 0..tokens.len() {
            ancestors_mask[i] = if i == 0 {
                1u32
            } else {
                ancestors_mask[parent[i] as usize] | (1u32 << i)
            };
        }
        let custom_tree = VerifyTree {
            tokens: tokens.clone(),
            parent,
            depth,
            ancestors_mask,
            conv_taps: vec![[0; 4]; tokens.len()],
            draft_probs: vec![1.0; tokens.len()],
            estimates: vec![1.0; tokens.len()],
            caps: vec![1.0; tokens.len()],
            on_chain: vec![false; tokens.len()],
        };
        let keep_nodes = [0usize, 1, 9, 10];
        let path_tokens = [7u32, 11, 31, 32];
        let emitted = [11u32, 31, 32, 42];

        let _ = take_muse_solo_tree_commit_settle_counts();
        let tree_argmax = verify_and_compact_custom_tree_for_test(
            &mut tree_inner,
            701,
            &custom_tree,
            &keep_nodes,
            &emitted,
            None,
        )
        .unwrap();
        assert_eq!(
            take_muse_solo_tree_commit_settle_counts(),
            (1, 0, 0),
            "solo tree commit with SWA headroom must skip blocking Group 0 & Group 1 drains"
        );
        for (&node_idx, &tok) in keep_nodes.iter().zip(&path_tokens) {
            let ref_top = argmax_of(&step_1d_decode_logits(&mut ref_inner, 701, tok));
            assert_eq!(tree_argmax[node_idx], ref_top);
        }

        // Part B1: Introduce an active peer sequence (`active_seqs == 2`) while seq 701
        // still holds unpruned expired block 0 (`committed == 49`, `first_live_block == 1`).
        // `needed_headroom = (16.div_ceil(16) + 2) * 2 = 6`. With ample SWA free headroom
        // (`free_blocks >= 6`), commit MUST STILL take the async skip path `(1, 0, 0)` even
        // when `active_seqs == 2`!
        tree_inner
            .reserve_swa_blocks_for_peer_for_test(702, &[5u32; 16])
            .unwrap();
        tree_inner.activate_paged_seq(701).unwrap();
        tree_inner.set_active_scheduled_seqs(&[701, 702]);
        let swa_free_before_b1 = tree_inner
            .swa_block_telemetry_for_test()
            .unwrap()
            .free_blocks;
        assert!(
            swa_free_before_b1 >= 6,
            "Part B1 expects ample SWA headroom >= needed_headroom (6), got {swa_free_before_b1}"
        );

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 7;
        let mut rng = StdRng::seed_from_u64(0x5601_BBBB);
        let mut history = prompt;
        history.extend_from_slice(&path_tokens);
        history.push(42);

        let _ = take_muse_solo_tree_commit_settle_counts();
        let cycle_b1 = with_muse_verify_tree_fixed_rows(Some(4), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 701,
                    anchor: 42,
                    first_position: 49,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("Part B1 solo verify tree");
        let keep_b1 = &cycle_b1.tree.accepted_nodes[..1];
        let emit_b1 = &cycle_b1.tree.emitted_tokens[..1];
        tree_inner
            .commit_scheduled_solo_verify_tree(701, keep_b1, true, emit_b1)
            .unwrap();
        assert_eq!(
            take_muse_solo_tree_commit_settle_counts(),
            (1, 0, 0),
            "active_seqs == 2 with ample SWA headroom (>= needed_headroom) must skip synchronous SWA prune"
        );
        assert_eq!(
            tree_inner
                .swa_block_telemetry_for_test()
                .unwrap()
                .free_blocks,
            swa_free_before_b1,
            "async skip must leave expired block 0 unpruned while SWA headroom is ample"
        );
        let ref_tok_b1 = argmax_of(&step_1d_decode_logits(&mut ref_inner, 701, 42));
        assert_eq!(emit_b1[0], ref_tok_b1);
        history.push(ref_tok_b1);

        // Part B2: Tighten SWA free headroom strictly below `needed_headroom = 6` (`free = 4`)
        // while seq 701 still holds unpruned expired block 0 (`anchor_pos == 50`, where
        // `(50 - 32) / 16 == 1`). Pre-Step-1 zero-sync SWA pre-prune MUST free expired
        // block 0 BEFORE Step 1 queues lazy compaction writes, keeping commit on the
        // fully-async path `(1, 0, 0)` while still returning block 0 to Group 1's free list.
        pin_swa_free_blocks_down_to(&mut tree_inner, 4, 790);
        tree_inner.activate_paged_seq(701).unwrap();
        let swa_free_before = tree_inner
            .swa_block_telemetry_for_test()
            .unwrap()
            .free_blocks;
        assert_eq!(swa_free_before, 4);

        let _ = take_muse_solo_tree_commit_settle_counts();
        // Fixed 8-row tree at pos=50 (`50 + 8 = 58 <= 64`) allocates 0 new blocks in block 3.
        let cycle_b = with_muse_verify_tree_fixed_rows(Some(8), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 701,
                    anchor: ref_tok_b1,
                    first_position: 50,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("Part B2 solo verify tree");
        tree_inner
            .commit_scheduled_solo_verify_tree(
                701,
                &cycle_b.tree.accepted_nodes,
                cycle_b.tree.is_contiguous_prefix,
                &cycle_b.tree.emitted_tokens,
            )
            .unwrap();
        assert_eq!(
            take_muse_solo_tree_commit_settle_counts(),
            (1, 0, 0),
            "when expired block 0 is already older than anchor_pos=50, pre-Step-1 zero-sync SWA pre-prune must avoid a blocking Step 3 GPU drain"
        );
        let swa_free_after = tree_inner
            .swa_block_telemetry_for_test()
            .unwrap()
            .free_blocks;
        assert_eq!(
            swa_free_after,
            swa_free_before + 1,
            "pre-Step-1 zero-sync SWA pre-prune must still free expired block 0 back to Group 1 free list"
        );

        let mut ref_anchor = ref_tok_b1;
        for &tok in &cycle_b.tree.emitted_tokens {
            let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, 701, ref_anchor));
            assert_eq!(tok, ref_tok);
            ref_anchor = ref_tok;
        }
        history.extend_from_slice(&cycle_b.tree.emitted_tokens);

        // Part B3: When `anchor_pos == 47` (`(47 - 32) / 16 == 0`, so block 0 is NOT yet
        // expired before Step 1) and the SWA boundary (`48`) is crossed ONLY during commit
        // (`47 -> 48`, `(48 - 32) / 16 == 1`) under tight SWA free headroom (`4 < 6`),
        // pre-Step-1 pre-prune cannot fire, so Step 3 MUST still take the SWA-only sync
        // settle path `(0, 1, 0)` (never blocking Group 0 Full) and free block 0.
        if let Some((mut tree_b3, mut ref_b3)) = make_d128_tree_pair(5602, true, false) {
            let prompt_b3: Vec<u32> = (0..47).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
            let anchor_b3 = argmax_of(&seed_d128(&mut tree_b3, 711, &prompt_b3, true));
            let _ = seed_d128(&mut ref_b3, 711, &prompt_b3, false);
            tree_b3
                .reserve_swa_blocks_for_peer_for_test(712, &[5u32; 16])
                .unwrap();
            tree_b3.activate_paged_seq(711).unwrap();
            tree_b3.set_active_scheduled_seqs(&[711, 712]);
            // Pin free blocks to 5 before verify: the 4-row verify at pos=47 (`47..51`)
            // allocates block 3, leaving `free_blocks == 4 < needed_headroom (6)`.
            pin_swa_free_blocks_down_to(&mut tree_b3, 5, 795);
            tree_b3.activate_paged_seq(711).unwrap();

            let mut hist_b3 = prompt_b3;
            hist_b3.push(anchor_b3);
            let mut rng_b3 = StdRng::seed_from_u64(0x5602_B3B3);
            let _ = take_muse_solo_tree_commit_settle_counts();
            let cycle_b3 = with_muse_verify_tree_fixed_rows(Some(4), || {
                tree_b3
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: 711,
                        anchor: anchor_b3,
                        first_position: 47,
                        max_nodes: 16,
                        max_depth: 15,
                        token_history: &hist_b3,
                        params: &greedy_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng_b3,
                    })
                    .unwrap()
            })
            .expect("Part B3 solo verify tree");
            let swa_free_after_verify_b3 =
                tree_b3.swa_block_telemetry_for_test().unwrap().free_blocks;
            assert_eq!(swa_free_after_verify_b3, 4);
            let keep_b3 = &cycle_b3.tree.accepted_nodes[..1];
            let emit_b3 = &cycle_b3.tree.emitted_tokens[..1];
            tree_b3
                .commit_scheduled_solo_verify_tree(711, keep_b3, true, emit_b3)
                .unwrap();
            assert_eq!(
                take_muse_solo_tree_commit_settle_counts(),
                (0, 1, 0),
                "when SWA boundary is crossed only during commit (anchor_pos=47 -> committed=48), Step 3 must still take SWA-only sync settle (0, 1, 0)"
            );
            assert_eq!(
                tree_b3.swa_block_telemetry_for_test().unwrap().free_blocks,
                swa_free_after_verify_b3 + 1,
                "Step 3 SWA-only settle must free newly expired block 0 back to Group 1 free list"
            );
            let ref_tok_b3 = argmax_of(&step_1d_decode_logits(&mut ref_b3, 711, anchor_b3));
            assert_eq!(emit_b3[0], ref_tok_b3);
            let post_b3 = step_1d_decode_logits(&mut tree_b3, 711, ref_tok_b3);
            let ref_post_b3 = step_1d_decode_logits(&mut ref_b3, 711, ref_tok_b3);
            let err_b3 = post_b3
                .iter()
                .zip(&ref_post_b3)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err_b3 < 1e-2, "Part B3 post-prune parity drifted: {err_b3}");
        }

        // Part C: Once block 0 is already pruned (and `committed < 64` so `first_live_block`
        // remains 1), exact O(1) `has_prunable_sliding_blocks` returns `false`, so the next
        // commit goes straight back to fully-async `(1, 0, 0)` even with `active_seqs == 2`!
        let pos_c = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(701)
            .unwrap();
        if pos_c < 62 {
            let max_rows_c = (63 - pos_c).min(6) as usize;
            if max_rows_c >= 2 {
                let _ = take_muse_solo_tree_commit_settle_counts();
                let cycle_c = with_muse_verify_tree_fixed_rows(Some(max_rows_c), || {
                    tree_inner
                        .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                            seq_id: 701,
                            anchor: ref_anchor,
                            first_position: pos_c,
                            max_nodes: 16,
                            max_depth: 15,
                            token_history: &history,
                            params: &greedy_params,
                            suppressed_open_token: None,
                            stop_tokens: &[63],
                            rng: &mut rng,
                        })
                        .unwrap()
                })
                .expect("Part C solo verify tree");
                let keep_c = &cycle_c.tree.accepted_nodes[..1];
                let emit_c = &cycle_c.tree.emitted_tokens[..1];
                tree_inner
                    .commit_scheduled_solo_verify_tree(701, keep_c, true, emit_c)
                    .unwrap();
                assert_eq!(
                    take_muse_solo_tree_commit_settle_counts(),
                    (1, 0, 0),
                    "already-pruned SWA prefix must return false from has_prunable_sliding_blocks"
                );
                let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, 701, ref_anchor));
                assert_eq!(emit_c[0], ref_tok);
                ref_anchor = ref_tok;
            }
        }

        // Follow-up 1D decode confirms Group 0 Full INT8 + Group 1 SWA BF16 parity.
        let post_tree_logits = step_1d_decode_logits(&mut tree_inner, 701, ref_anchor);
        let post_ref_logits = step_1d_decode_logits(&mut ref_inner, 701, ref_anchor);
        let post_err = post_tree_logits
            .iter()
            .zip(&post_ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            post_err < 0.05,
            "post-async/SWA-only settle decode max err {post_err} exceeds tolerance"
        );
    }

    #[test]
    fn solo_verify_tree_metal_gpu_zero_sync_matches_1d_decode_and_patches_tokens() {
        use mlx_core::accelerator::{ActiveBackend, active_backend};
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            take_muse_decode_ahead_counts, take_muse_gpu_tree_select_count,
            with_muse_gpu_tree_override, with_muse_verify_tree_fixed_rows,
        };
        use rand::{SeedableRng, rngs::StdRng};

        if active_backend() != ActiveBackend::MetalGpu {
            return;
        }
        let Some((mut tree_inner, mut ref_inner)) =
            make_d128_tree_pair_with_top_k(5701, true, false, 16)
        else {
            return;
        };

        // Repeated 8-token span triggers SAM `LookupIndex` (`match_len >= 8`),
        // and `selector_top_k == 16` unlocks Metal `select_tree_gpu_metal`.
        let mut prompt: Vec<u32> = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let seq = 801u32;
        let first_logits_tree = seed_d128(&mut tree_inner, seq, &prompt, true);
        let first_logits_ref = seed_d128(&mut ref_inner, seq, &prompt, false);
        let mut anchor = argmax_of(&first_logits_tree);
        assert_eq!(anchor, argmax_of(&first_logits_ref));
        prompt.push(anchor);

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 7;
        let mut rng = StdRng::seed_from_u64(0x5701_CAFE);
        let mut history = prompt;
        let async_overlap = mlx_core::accelerator::supports_async_overlap();

        // 1. Run 4 consecutive greedy Metal zero-sync solo verify-tree cycles
        //    (covering cold cycle 0 + DecodeAhead hits on cycles 1..3 + SAM lookup
        //    + stop_tokens.len() > MAX_GPU_STOP_TOKENS on cycle 2).
        let many_stops: [u32; 10] = [63, 62, 61, 60, 59, 58, 57, 56, 55, 54];
        for cycle in 0..4usize {
            let pos = tree_inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap();
            let stops: &[u32] = if cycle == 2 { &many_stops } else { &[63] };
            let _ = take_muse_gpu_tree_select_count();
            let _ = take_muse_decode_ahead_counts();
            // On DecodeAhead-hit cycles (`cycle >= 1 && async_overlap`), `used_prefetched`
            // is true: `dflash2_select_tree` must stay lazy and fuse directly into the
            // target verify CommandBuffer without calling `async_eval("muse_solo_tree_gpu_select")`.
            let _forbid_standalone_select_cb = (cycle >= 1 && async_overlap).then(|| {
                mlx_core::array::fail_native_call_at(
                    "muse_solo_tree_gpu_select",
                    "used_prefetched cycle must fuse dflash2_select_tree into target verify CB",
                )
            });
            let solo_out = with_muse_gpu_tree_override(Some(true), || {
                with_muse_verify_tree_fixed_rows(Some(16), || {
                    tree_inner
                        .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                            seq_id: seq,
                            anchor,
                            first_position: pos,
                            max_nodes: 16,
                            max_depth: 15,
                            token_history: &history,
                            params: &greedy_params,
                            suppressed_open_token: None,
                            stop_tokens: stops,
                            rng: &mut rng,
                        })
                        .unwrap()
                })
            })
            .expect("greedy Metal zero-sync solo verify tree must run");

            assert_eq!(
                take_muse_gpu_tree_select_count(),
                1,
                "cycle {cycle}: greedy solo verify tree must execute select_tree_gpu_metal"
            );
            if async_overlap {
                let expected_da = if cycle == 0 { (0, 0) } else { (1, 0) };
                assert_eq!(
                    take_muse_decode_ahead_counts(),
                    expected_da,
                    "cycle {cycle}: unexpected DecodeAhead hit/invalidation counts"
                );
            }
            assert!(solo_out.trailing_empty_row_error.is_none());
            let tree_res = solo_out.tree;
            assert!(!tree_res.emitted_tokens.is_empty());
            assert_eq!(tree_res.accepted_nodes.len(), tree_res.emitted_tokens.len());
            assert_eq!(tree_res.accepted_nodes[0], 0);
            assert!(tree_res.tree_nodes >= 1 && tree_res.tree_nodes <= 16);
            assert!(tree_res.accepted_nodes.windows(2).all(|w| w[0] < w[1]));

            // Even BEFORE commit, coordinator tokens across Full + SWA must ALREADY
            // be patched with real token IDs (zero `u32::MAX` placeholders left).
            {
                let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
                let full_open = coord.full_adapter().request_tokens_for(seq).unwrap();
                let swa_open = coord
                    .sliding_adapter()
                    .unwrap()
                    .request_tokens_for(seq)
                    .unwrap();
                assert_eq!(full_open, swa_open);
                assert_eq!(full_open.len(), pos as usize + 16);
                assert_eq!(full_open[pos as usize], anchor);
                assert!(
                    full_open.iter().all(|&tok| tok != u32::MAX),
                    "cycle {cycle}: placeholder u32::MAX leaked into open coordinator tokens"
                );
            }

            tree_inner
                .commit_scheduled_solo_verify_tree(
                    seq,
                    &tree_res.accepted_nodes,
                    tree_res.is_contiguous_prefix,
                    &tree_res.emitted_tokens,
                )
                .unwrap();

            // Verify token-for-token greedy parity against 1D AR decode.
            let mut ref_anchor = anchor;
            for (step_idx, &emitted) in tree_res.emitted_tokens.iter().enumerate() {
                let ref_logits = step_1d_decode_logits(&mut ref_inner, seq, ref_anchor);
                let ref_tok = argmax_of(&ref_logits);
                assert_eq!(
                    emitted, ref_tok,
                    "cycle {cycle} step {step_idx}: GPU zero-sync tree token {emitted} != 1D AR {ref_tok}"
                );
                ref_anchor = ref_tok;
            }
            history.extend_from_slice(&tree_res.emitted_tokens);
            anchor = *tree_res.emitted_tokens.last().unwrap();

            // Verify coordinator prefix tokens in BOTH Full and SWA adapters match
            // clean 1D AR token-for-token (real tokens, never `0` or `u32::MAX` placeholders).
            let ref_recorded = ref_inner
                .paged_adapter()
                .unwrap()
                .request_tokens_for(seq)
                .unwrap();
            let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
            let full_recorded = coord.full_adapter().request_tokens_for(seq).unwrap();
            let swa_recorded = coord
                .sliding_adapter()
                .unwrap()
                .request_tokens_for(seq)
                .unwrap();
            assert_eq!(
                full_recorded, ref_recorded,
                "cycle {cycle}: Full KV recorded prefix tokens diverged from 1D AR"
            );
            assert_eq!(
                swa_recorded, ref_recorded,
                "cycle {cycle}: SWA KV recorded prefix tokens diverged from 1D AR"
            );
            assert_eq!(
                tree_inner.scheduled_dflash_context_len(seq),
                Some(ref_recorded.len() as i32)
            );
        }

        // 2. Verify `suppressed_open_token` on the GPU zero-sync path matches masked 1D AR.
        let pos = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(seq)
            .unwrap();
        let ref_logits = step_1d_decode_logits(&mut ref_inner, seq, anchor);
        let unmasked_top = argmax_of(&ref_logits);
        let mut masked_ref = ref_logits.clone();
        masked_ref[unmasked_top as usize] = f32::NEG_INFINITY;
        let expected_suppressed = argmax_of(&masked_ref);
        assert_ne!(expected_suppressed, unmasked_top);

        let _ = take_muse_gpu_tree_select_count();
        let suppressed_out = with_muse_gpu_tree_override(Some(true), || {
            with_muse_verify_tree_fixed_rows(Some(12), || {
                tree_inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: seq,
                        anchor,
                        first_position: pos,
                        max_nodes: 16,
                        max_depth: 15,
                        token_history: &history,
                        params: &greedy_params,
                        suppressed_open_token: Some(unmasked_top),
                        stop_tokens: &[63],
                        rng: &mut rng,
                    })
                    .unwrap()
            })
        })
        .expect("suppressed GPU zero-sync solo verify tree must run");
        assert_eq!(take_muse_gpu_tree_select_count(), 1);
        assert_eq!(
            suppressed_out.tree.emitted_tokens[0], expected_suppressed,
            "suppressed_open_token={unmasked_top} must be masked on GPU zero-sync row 0"
        );
        tree_inner
            .commit_scheduled_solo_verify_tree(
                seq,
                &suppressed_out.tree.accepted_nodes[..1],
                true,
                &suppressed_out.tree.emitted_tokens[..1],
            )
            .unwrap();
        history.push(expected_suppressed);
        anchor = expected_suppressed;
        {
            let ref_recorded = ref_inner
                .paged_adapter()
                .unwrap()
                .request_tokens_for(seq)
                .unwrap();
            let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(
                coord.full_adapter().request_tokens_for(seq).unwrap(),
                ref_recorded
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .request_tokens_for(seq)
                    .unwrap(),
                ref_recorded
            );
        }

        // 3. Abort rollback must retract all `node_budget` slots cleanly in Full + SWA.
        let pre_abort_pos = tree_inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(seq)
            .unwrap();
        let _ = take_muse_gpu_tree_select_count();
        let opened_for_abort = with_muse_gpu_tree_override(Some(true), || {
            with_muse_verify_tree_fixed_rows(Some(12), || {
                tree_inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: seq,
                        anchor,
                        first_position: pre_abort_pos,
                        max_nodes: 16,
                        max_depth: 15,
                        token_history: &history,
                        params: &greedy_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng,
                    })
                    .unwrap()
            })
        });
        assert!(opened_for_abort.is_some());
        assert_eq!(take_muse_gpu_tree_select_count(), 1);
        tree_inner.abort_scheduled_solo_verify_tree(seq);
        {
            let ref_recorded = ref_inner
                .paged_adapter()
                .unwrap()
                .request_tokens_for(seq)
                .unwrap();
            let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq).unwrap(), pre_abort_pos);
            assert_eq!(
                coord.full_adapter().request_tokens_for(seq).unwrap(),
                ref_recorded
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .request_tokens_for(seq)
                    .unwrap(),
                ref_recorded
            );
        }

        // 4. Disabling GPU tree falls cleanly back to host CPU tree builder with 1D AR parity.
        let _ = take_muse_gpu_tree_select_count();
        let cpu_fallback = with_muse_gpu_tree_override(Some(false), || {
            tree_inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor,
                    first_position: pre_abort_pos,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &greedy_params,
                    suppressed_open_token: None,
                    stop_tokens: &[63],
                    rng: &mut rng,
                })
                .unwrap()
        })
        .expect("CPU fallback solo verify tree must run");
        assert_eq!(take_muse_gpu_tree_select_count(), 0);
        tree_inner
            .commit_scheduled_solo_verify_tree(
                seq,
                &cpu_fallback.tree.accepted_nodes,
                cpu_fallback.tree.is_contiguous_prefix,
                &cpu_fallback.tree.emitted_tokens,
            )
            .unwrap();
        let mut ref_anchor = anchor;
        for &emitted in &cpu_fallback.tree.emitted_tokens {
            let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, seq, ref_anchor));
            assert_eq!(emitted, ref_tok);
            ref_anchor = ref_tok;
        }
        anchor = ref_anchor;

        // 5. Follow-up 1D decode verifies SWA BF16 + Full INT8 KV pool parity after GPU tree cycles.
        let post_tree_logits = step_1d_decode_logits(&mut tree_inner, seq, anchor);
        let post_ref_logits = step_1d_decode_logits(&mut ref_inner, seq, anchor);
        let post_err = post_tree_logits
            .iter()
            .zip(&post_ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            post_err < 0.05,
            "post-GPU-zero-sync-tree decode max err {post_err} exceeds tolerance"
        );
    }

    #[test]
    fn gguf_q8_selector_codebooks_promote_to_dense_bf16_and_match_packed_fallback() {
        use mlx_core::array::{DType, MxArray};
        use mlx_core::models::quant_dispatch::{KQuantLayout, PerLayerMode, PerLayerQuant};
        use mlx_core::models::qwen3_5::dflash2::{
            DFlash2Config, DFlash2TargetShape, expected_tensor_shapes,
            load_dflash2_from_gguf_params, loader::with_dense_selector_codebooks_override,
            tiny_dflash2_config,
        };
        use std::collections::HashMap;

        let vocab = 64usize;
        let rank = 256usize;
        let cfg = DFlash2Config {
            block_size: 4,
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            vocab_size: vocab,
            sliding_window: 16,
            conv_group_size: 16,
            conv_kernel_size: 2,
            selector_rank: rank,
            selector_top_k: 16,
            ..tiny_dflash2_config()
        };
        let target = DFlash2TargetShape::new(cfg.hidden_size, cfg.vocab_size, 1);
        let default_plq = PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: KQuantLayout::RowMajor,
        };

        // Build deterministic symmetric Q8_0 packed tables `[vocab, rank/4]` u32
        // + `[vocab, rank/32]` f16 scales for both selector codebooks.
        let make_sym_q8 = |seed: u32| -> (MxArray, MxArray) {
            let mut s = seed;
            let mut next_u32 = || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                s
            };
            let packed_cols = rank / 4;
            let scale_cols = rank / 32;
            let mut packed = Vec::with_capacity(vocab * packed_cols);
            for _ in 0..(vocab * packed_cols) {
                let b0 = ((next_u32() >> 24) as u8).clamp(64, 192);
                let b1 = ((next_u32() >> 24) as u8).clamp(64, 192);
                let b2 = ((next_u32() >> 24) as u8).clamp(64, 192);
                let b3 = ((next_u32() >> 24) as u8).clamp(64, 192);
                packed.push(u32::from_le_bytes([b0, b1, b2, b3]));
            }
            let mut scales = Vec::with_capacity(vocab * scale_cols);
            for _ in 0..(vocab * scale_cols) {
                let frac = ((next_u32() >> 16) as f32) / 65536.0;
                scales.push(0.002 + frac * 0.008);
            }
            let w = MxArray::from_uint32(&packed, &[vocab as i64, packed_cols as i64]).unwrap();
            let sc = MxArray::from_float32(&scales, &[vocab as i64, scale_cols as i64])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            (w, sc)
        };

        let make_params = || -> HashMap<String, MxArray> {
            let mut params = HashMap::new();
            for (name, shape) in expected_tensor_shapes(&cfg) {
                if name == "candidate_selector.predecessor_codebook" {
                    let (w, sc) = make_sym_q8(0xA11C_E001);
                    params.insert(name.clone(), w);
                    params.insert(format!("{name}.scales"), sc);
                } else if name == "candidate_selector.successor_codebook" {
                    let (w, sc) = make_sym_q8(0xB0B0_0002);
                    params.insert(name.clone(), w);
                    params.insert(format!("{name}.scales"), sc);
                } else {
                    let n = shape.iter().product::<i64>() as usize;
                    let vals: Vec<f32> = (0..n)
                        .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 1e-3)
                        .collect();
                    let arr = MxArray::from_float32(&vals, &shape)
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    params.insert(name, arr);
                }
            }
            params
        };

        let overrides = HashMap::new();
        let (dense_model, _) = with_dense_selector_codebooks_override(None, || {
            load_dflash2_from_gguf_params(
                cfg.clone(),
                make_params(),
                &target,
                default_plq,
                &overrides,
                false,
            )
            .unwrap()
        });
        let (packed_model, _) = with_dense_selector_codebooks_override(Some(false), || {
            load_dflash2_from_gguf_params(
                cfg.clone(),
                make_params(),
                &target,
                default_plq,
                &overrides,
                false,
            )
            .unwrap()
        });

        // Default on macOS promotes packed Q8_0 codebooks to dense BF16; opt-out keeps packed.
        assert!(
            !dense_model.selector.predecessor_codebook.is_quantized()
                && !dense_model.selector.successor_codebook.is_quantized(),
            "GGUF Q8_0 selector codebooks must promote to dense BF16 on macOS"
        );
        assert!(
            packed_model.selector.predecessor_codebook.is_quantized()
                && packed_model.selector.successor_codebook.is_quantized(),
            "opt-out must retain packed Q8_0 selector codebooks"
        );

        // Lookup rows must be bit-exact between dense BF16 and packed Q8_0 `dequantize_sym_q8_g32`.
        let probe_ids = MxArray::from_int32(&[0, 1, 17, 42, 63], &[5]).unwrap();
        let dense_rows = dense_model
            .selector
            .predecessor_codebook
            .forward(&probe_ids)
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let packed_rows = packed_model
            .selector
            .predecessor_codebook
            .forward(&probe_ids)
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        MxArray::eval_arrays(&[&dense_rows, &packed_rows]).unwrap();
        assert_eq!(
            dense_rows.to_float32().unwrap().as_ref(),
            packed_rows.to_float32().unwrap().as_ref(),
            "promoted dense BF16 codebook rows must be bit-identical to packed Q8_0 gather+dequant"
        );

        // Edge scoring on dense BF16 (fires 1-kernel native `DFlash2SelectorEdges` with 0-budget
        // codebook bindings) must match packed Q8_0 fallback scores within BF16 vs FP32 dot noise.
        let length = 4usize;
        let cand_ids: Vec<i32> = (0..(length * 16))
            .map(|i| ((i * 7 + 3) % vocab) as i32)
            .collect();
        let candidates = MxArray::from_int32(&cand_ids, &[1, length as i64, 16]).unwrap();
        let unary_vals: Vec<f32> = (0..(length * 16))
            .map(|i| ((i as f32) * 0.13).sin() * 2.0)
            .collect();
        let unary = MxArray::from_float32(&unary_vals, &[1, length as i64, 16])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let proj_vals: Vec<f32> = (0..(length * rank))
            .map(|i| (((i * 29 + 5) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let projected = MxArray::from_float32(&proj_vals, &[length as i64, 1, rank as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let anchor = MxArray::from_int32(&[11], &[1]).unwrap();

        let dense_scores = dense_model
            .selector
            .edge_scores(&candidates, &unary, &projected, &anchor, length)
            .unwrap();
        let packed_scores = packed_model
            .selector
            .edge_scores(&candidates, &unary, &projected, &anchor, length)
            .unwrap();
        MxArray::eval_arrays(&[&dense_scores, &packed_scores]).unwrap();
        let ds = dense_scores.to_float32().unwrap();
        let ps = packed_scores.to_float32().unwrap();
        assert_eq!(ds.len(), ps.len());
        let max_err = ds
            .iter()
            .zip(ps.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 0.05,
            "fused DFlash2SelectorEdges vs packed Q8_0 fallback max_err={max_err}"
        );
    }

    #[test]
    fn decode_draft_window_skips_intermediate_snapshots_and_captures_rolling_and_turn_end() {
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::models::muse_glimmer::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;
        use std::time::{Duration, Instant};

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: Option<u32>) -> Self {
                let prev = CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.replace(interval));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        let Some(mut inner) = seeded_dflash2_inner(5702) else {
            return;
        };
        // `seeded_dflash2_inner` uses `bs = 8`. Set rolling checkpoint step to `32` so
        // intermediate 8-token boundaries (`16`, `24`) must skip `detach_snapshot()`,
        // rolling boundary `32` must detach + capture, and turn-end `40` must pack lazily!
        let _cp_guard = CheckpointIntervalGuard::set(Some(32));
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-p7-lazy-snapshot-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let draft_dir = work.join("draft");
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        let json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": 256,
            "intermediate_size": 256,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 64,
            "vocab_size": 64
        });
        write_test_checkpoint(&draft_dir, &json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&draft_dir, &inner.config).unwrap();
        inner.attach_dflash2_for_test(draft);
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let seq = 901u32;
        let prompt: Vec<u32> = (1..=10).collect();
        let pfx = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 8)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => panic!("expected Ready"),
        };
        assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());
        inner.activate_paged_seq(seq).unwrap();
        inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &pfx,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
        // Prefill junction `8` detached cleanly.
        assert_eq!(inner.draft_window_bounds_for_test(seq), Some((0, 10)));
        assert_eq!(
            inner.block_boundary_draft_window_bounds_for_test(seq),
            Some((8, 0, 8))
        );

        // Decode across intermediate 8-token boundaries `16` and `24` (below rolling step `32`):
        // live `draft_windows` must advance continuously, while `block_boundary_draft_window`
        // must NOT detach intermediate snapshots (`16` / `24`).
        let mut pos = 10u32;
        for step_tokens in [
            &[11u32, 12, 13, 14, 15, 16, 17][..],
            &[18, 19, 20, 21, 22, 23, 24, 25][..],
        ] {
            let wave = [ScheduledVerifyRow {
                seq_id: seq,
                first_position: pos,
                tokens: step_tokens.to_vec(),
                speculative: true,
            }];
            inner.verify_scheduled_dflash(&wave).unwrap().eval();
            let res = inner
                .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: step_tokens.len(),
                }])
                .unwrap();
            assert!(res[0].is_ok());
            pos += step_tokens.len() as u32;
        }
        assert_eq!(pos, 25);
        assert_eq!(inner.draft_window_bounds_for_test(seq), Some((0, 25)));
        assert_eq!(
            inner.block_boundary_draft_window_bounds_for_test(seq),
            Some((8, 0, 8)),
            "intermediate decode block boundaries (16, 24) must skip detach_snapshot()"
        );

        // Decode straddling rolling checkpoint boundary `32` (`25..33`): MUST detach at `32`
        // and capture StateDisk checkpoint `32` with a complete DraftContextWindow.
        let cross_ckpt: Vec<u32> = (26..=33).collect();
        inner
            .verify_scheduled_dflash(&[ScheduledVerifyRow {
                seq_id: seq,
                first_position: pos,
                tokens: cross_ckpt.clone(),
                speculative: true,
            }])
            .unwrap()
            .eval();
        let res = inner
            .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                seq_id: seq,
                keep: cross_ckpt.len(),
            }])
            .unwrap();
        assert!(res[0].is_ok());
        pos += cross_ckpt.len() as u32;
        assert_eq!(pos, 33);
        assert_eq!(inner.draft_window_bounds_for_test(seq), Some((0, 33)));
        assert_eq!(
            inner.block_boundary_draft_window_bounds_for_test(seq),
            Some((32, 0, 32)),
            "rolling checkpoint boundary 32 must detach exact [0..32) DraftContextWindow"
        );
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(32),
            Some(true),
            "StateDisk rolling checkpoint 32 must hold complete DraftContextWindow"
        );

        // Decode past `40` to `41` (intermediate boundary `40`, skipping `detach_snapshot()`),
        // then finalize the turn: turn-end capture at `boundary = 40` must pack `[0..40)`
        // lazily from live `draft_windows` into StateDisk!
        let tail_tokens: Vec<u32> = (34..=41).collect();
        inner
            .verify_scheduled_dflash(&[ScheduledVerifyRow {
                seq_id: seq,
                first_position: pos,
                tokens: tail_tokens.clone(),
                speculative: true,
            }])
            .unwrap()
            .eval();
        let res = inner
            .commit_scheduled_dflash(&[ScheduledVerifyCommit {
                seq_id: seq,
                keep: tail_tokens.len(),
            }])
            .unwrap();
        assert!(res[0].is_ok());
        assert_eq!(inner.draft_window_bounds_for_test(seq), Some((0, 41)));
        assert_eq!(
            inner.block_boundary_draft_window_bounds_for_test(seq),
            Some((32, 0, 32)),
            "intermediate boundary 40 during decode must not trigger detach_snapshot()"
        );

        inner.activate_paged_seq(seq).unwrap();
        inner.finalize_paged_turn(true, 0);
        assert_eq!(
            inner.state_store_entry_has_draft_window_for_test(40),
            Some(true),
            "turn-end finalize at boundary 40 must lazily pack complete DraftContextWindow"
        );

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn solo_verify_tree_commit_append_taps_path_failure_invalidates_draft_and_settles_target_kv() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::take_muse_solo_tree_commit_settle_counts;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::{
            clear_open_solo_tree_taps_for_test, open_custom_solo_tree_for_test,
        };
        use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
        use std::time::{Duration, Instant};

        let Some((mut tree_inner, mut ref_inner)) = make_d128_tree_pair(5710, true, false) else {
            return;
        };

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-solo-append-err-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            tree_inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let seq = 905u32;
        let prompt: Vec<u32> = (0..32).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
        let pfx = match tree_inner
            .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        tree_inner.activate_paged_seq(seq).unwrap();
        assert!(tree_inner.begin_scheduled_dflash(seq, 0).unwrap());
        tree_inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &pfx,
                0,
                prompt.len(),
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap()
            .eval();
        let _ = seed_d128(&mut ref_inner, seq, &prompt, false);
        assert!(tree_inner.has_scheduled_dflash_state(seq));
        assert_eq!(tree_inner.draft_window_bounds_for_test(seq), Some((0, 32)));

        // Non-contiguous Tile-1 verify tree (`keep_nodes = [0, 1, 9, 10]`) forces real
        // SWA BF16 + Full INT8 KV path compaction and rejected-row rollback in Step 1.
        let tokens: Vec<u32> = vec![7, 11, 21, 22, 23, 24, 25, 26, 27, 31, 32, 33];
        let parent: Vec<i32> = vec![-1, 0, 1, 2, 3, 4, 5, 6, 7, 1, 9, 10];
        let depth: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4];
        let mut ancestors_mask = vec![0u32; tokens.len()];
        for i in 0..tokens.len() {
            ancestors_mask[i] = if i == 0 {
                1u32
            } else {
                ancestors_mask[parent[i] as usize] | (1u32 << i)
            };
        }
        let custom_tree = VerifyTree {
            tokens: tokens.clone(),
            parent,
            depth,
            ancestors_mask,
            conv_taps: vec![[0; 4]; tokens.len()],
            draft_probs: vec![1.0; tokens.len()],
            estimates: vec![1.0; tokens.len()],
            caps: vec![1.0; tokens.len()],
            on_chain: vec![false; tokens.len()],
        };
        let keep_nodes = [0usize, 1, 9, 10];
        let path_tokens = [7u32, 11, 31, 32];
        let emitted = [11u32, 31, 32, 42];

        let tree_argmax =
            open_custom_solo_tree_for_test(&mut tree_inner, seq, &custom_tree, None).unwrap();
        // Force `ctx.append_taps_path(...)` to return `Err(...)` AFTER target KV
        // compaction + rollback have already committed in Step 1.
        clear_open_solo_tree_taps_for_test(&mut tree_inner, seq);

        let _ = take_muse_solo_tree_commit_settle_counts();
        tree_inner
            .commit_scheduled_solo_verify_tree(seq, &keep_nodes, false, &emitted)
            .expect(
                "append_taps_path failure after target KV commit must recover cleanly and return Ok",
            );

        // Draft state & optional draft window must be invalidated, DecodeAhead skipped,
        // and Step 3 target KV settlement MUST have executed!
        assert!(!tree_inner.has_scheduled_dflash_state(seq));
        assert_eq!(tree_inner.draft_window_bounds_for_test(seq), None);
        assert_eq!(tree_inner.prefetched_tree_lattice_key(seq), None);
        let (async_cnt, swa_sync_cnt, full_sync_cnt) = take_muse_solo_tree_commit_settle_counts();
        assert_eq!(
            async_cnt + swa_sync_cnt + full_sync_cnt,
            1,
            "Step 3 target KV settlement must run even when append_taps_path fails"
        );

        // Step reference 1D AR over the committed non-contiguous path and verify
        // Full + SWA token provenance and follow-up 1D AR decode logits match!
        for (&node_idx, &tok) in keep_nodes.iter().zip(&path_tokens) {
            let ref_top = argmax_of(&step_1d_decode_logits(&mut ref_inner, seq, tok));
            assert_eq!(tree_argmax[node_idx], ref_top);
        }
        {
            let ref_recorded = ref_inner
                .paged_adapter()
                .unwrap()
                .request_tokens_for(seq)
                .unwrap();
            let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq).unwrap(), 36);
            assert_eq!(
                coord.full_adapter().request_tokens_for(seq).unwrap(),
                ref_recorded
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .request_tokens_for(seq)
                    .unwrap(),
                ref_recorded
            );
        }

        // Subsequent 1D AR turns remain intact and match 1D AR reference logits.
        let mut next_tok = 42u32;
        for step in 0..2 {
            let tree_logits = step_1d_decode_logits(&mut tree_inner, seq, next_tok);
            let ref_logits = step_1d_decode_logits(&mut ref_inner, seq, next_tok);
            let err = tree_logits
                .iter()
                .zip(&ref_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                err < 0.05,
                "follow-up AR decode step {step} after append_taps_path failure diverged: err={err}"
            );
            next_tok = argmax_of(&ref_logits);
        }

        let _ = tree_inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(tree_inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn prefill_subslice_async_and_draft_flush_failures_preserve_live_swa_pages() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_d128_tree_inner;
        use mlx_core::models::muse_glimmer::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
        use std::time::{Duration, Instant};

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: Option<u32>) -> Self {
                let prev = CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.replace(interval));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        // Part A: StateDisk + async GPU + `need_prune == true`:
        // Failure on `"muse_prefill_subslice_full_async"` rewinds `[48..64)` back to `48`.
        // SWA pruning MUST be deferred until after that async submission succeeds so live
        // SWA blocks at `sub_start = 48` (block 1 = `[16..32)` and block 2 = `[32..48)`)
        // are NEVER replaced with `null_block` or freed!
        if mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available()
        {
            let Some(mut inner) = seeded_d128_tree_inner(5711, true, false) else {
                return;
            };
            let Some(mut ref_inner) = seeded_d128_tree_inner(5711, true, false) else {
                return;
            };
            let _cp_guard = CheckpointIntervalGuard::set(Some(1024));
            let work = std::env::temp_dir().join(format!(
                "mlx-muse-prefill-swa-defer-{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4()
            ));
            let cache_dir = work.join("cache");
            let model_dir = work.join("model");
            std::fs::create_dir_all(&model_dir).unwrap();
            assert_eq!(
                inner
                    .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                    .unwrap(),
                0
            );

            let seq_ample = 910u32;
            let seq = 911u32;
            let peer_seq = 912u32;
            let prompt: Vec<u32> = (0..96).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();

            // First verify ample headroom (`free_blocks >= remaining_blocks * active_seqs`)
            // skips synchronous SWA pruning on `active_seqs == 2` (`seq_ample` + `peer_seq`):
            // chunk `[0..48)` leaves expired block 0 unpruned until headroom becomes tight.
            inner
                .reserve_swa_blocks_for_peer_for_test(peer_seq, &[3u32; 16])
                .unwrap();
            let prefix_ample = match inner
                .prepare_scheduled_prefix(seq_ample, &prompt, &[], true, 0, 16)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq_ample).unwrap();
            inner.set_active_scheduled_seqs(&[seq_ample, peer_seq]);
            assert!(
                inner
                    .run_scheduled_prefill_slice(
                        seq_ample,
                        &prompt,
                        &prefix_ample,
                        0,
                        48,
                        Stream::default(DeviceType::Gpu),
                        false,
                    )
                    .unwrap()
                    .is_none()
            );
            {
                let swa = inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .sliding_adapter()
                    .unwrap();
                let null_id = swa.null_block_for_test().unwrap().block_id;
                let table = swa.block_table_for(seq_ample).unwrap();
                assert_ne!(
                    table.blocks()[0].block_id,
                    null_id,
                    "ample SWA headroom with active_seqs == 2 must take async skip without pruning block 0"
                );
            }
            inner
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .release_request_all(seq_ample)
                .unwrap();

            // Now pin SWA free blocks down to 6 with `active_seqs == 2` so:
            //   - Chunk 0 `[0..48)` allocates 3 blocks -> free=3 < needed_headroom (3*2=6)
            //     -> `need_prune == true`, prunes expired block 0 -> free=4.
            //   - Chunk 1 `[48..64)` allocates 1 block -> free=3 < needed_headroom (2*2=4)
            //     -> `need_prune == true`, submits `"muse_prefill_subslice_full_async"`.
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 16)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq).unwrap();
            inner.set_active_scheduled_seqs(&[seq, peer_seq]);
            pin_swa_free_blocks_down_to(&mut inner, 6, 990);
            inner.activate_paged_seq(seq).unwrap();

            // Chunk 0 `[0..48)`: succeeds cleanly, pruning block 0 (`[0..16)`), keeping
            // live blocks 1 (`[16..32)`) and 2 (`[32..48)`).
            assert!(
                inner
                    .run_scheduled_prefill_slice(
                        seq,
                        &prompt,
                        &prefix,
                        0,
                        48,
                        Stream::default(DeviceType::Gpu),
                        false,
                    )
                    .unwrap()
                    .is_none()
            );

            // Chunk 1 `[48..64)`: inject failure on `"muse_prefill_subslice_full_async"`.
            let chunk1_err = {
                let _fail_async = mlx_core::array::fail_native_call_at(
                    "muse_prefill_subslice_full_async",
                    "simulated Group 0 async submission failure",
                );
                inner.run_scheduled_prefill_slice(
                    seq,
                    &prompt,
                    &prefix,
                    48,
                    64,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
            };
            assert!(
                chunk1_err.is_err(),
                "expected injected muse_prefill_subslice_full_async failure"
            );

            // Verify rewind to `sub_start = 48` left EVERY live SWA block intact (not null).
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                assert_eq!(coord.request_token_count_all(seq).unwrap(), 48);
                let swa = coord.sliding_adapter().unwrap();
                let null_id = swa.null_block_for_test().unwrap().block_id;
                let table = swa.block_table_for(seq).unwrap();
                assert_eq!(table.num_blocks(), 3);
                assert_eq!(
                    table.blocks()[0].block_id,
                    null_id,
                    "expired block 0 from chunk 0 should already be pruned"
                );
                assert_ne!(
                    table.blocks()[1].block_id,
                    null_id,
                    "live SWA block 1 ([16..32)) must NOT be pruned when async_eval fails and rewinds to 48"
                );
                assert_ne!(
                    table.blocks()[2].block_id,
                    null_id,
                    "live SWA block 2 ([32..48)) must NOT be pruned on rewind to 48"
                );
            }

            // Retry `[48..64)` and finish `[64..96)` cleanly; logits must match a fresh reference!
            assert!(
                inner
                    .run_scheduled_prefill_slice(
                        seq,
                        &prompt,
                        &prefix,
                        48,
                        64,
                        Stream::default(DeviceType::Gpu),
                        false,
                    )
                    .unwrap()
                    .is_none()
            );
            let retry_logits = inner
                .run_scheduled_prefill_slice(
                    seq,
                    &prompt,
                    &prefix,
                    64,
                    96,
                    Stream::default(DeviceType::Gpu),
                    true,
                )
                .unwrap()
                .unwrap();
            retry_logits.eval();
            let retry_vals = retry_logits.to_float32().unwrap();
            let ref_vals = seed_d128(&mut ref_inner, seq, &prompt, false);
            let max_err = retry_vals
                .iter()
                .zip(&ref_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_err < 0.05,
                "retried prefill after deferred-prune rewind diverged from clean ref: max_err={max_err}"
            );

            let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
            drop(inner);
            let _ = std::fs::remove_dir_all(&work);
        }

        // Part B: Non-StateDisk `else` branch (`settle_paged_kv_step` + best-effort draft flush):
        // Failure on `"muse_dflash2_prefill_subslice"` AFTER `settle_paged_kv_step` already
        // pruned expired SWA block 1 (`[16..32)`) MUST invalidate draft state and preserve the
        // settled target prefill progress (never returning `Err` and rewinding into pruned SWA).
        let Some((mut inner, mut ref_inner)) = make_d128_tree_pair(5712, true, false) else {
            return;
        };
        let seq = 913u32;
        let prompt: Vec<u32> = (0..80).map(|i| ((i * 11 + 3) % 58) as u32 + 1).collect();
        let prefix = match inner
            .prepare_scheduled_prefix(seq, &prompt, &[], false, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(seq).unwrap();
        assert!(inner.begin_scheduled_dflash(seq, 0).unwrap());

        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq,
                    &prompt,
                    &prefix,
                    0,
                    48,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        assert!(inner.has_scheduled_dflash_state(seq));

        // `[48..64)` lies inside DFlash2's 32-token decode window (`[48..80)`), so
        // `flush_dflash2_prefill_arrays_best_effort` submits lazy draft arrays under
        // `"muse_dflash2_prefill_subslice"`.
        let chunk1_res = {
            let _fail_draft_flush = mlx_core::array::fail_native_call_at(
                "muse_dflash2_prefill_subslice",
                "simulated draft prefill flush failure",
            );
            inner.run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                48,
                64,
                Stream::default(DeviceType::Gpu),
                false,
            )
        };
        assert!(
            chunk1_res
                .expect("draft flush failure after settle must preserve target progress")
                .is_none()
        );
        assert!(
            !inner.has_scheduled_dflash_state(seq),
            "injected muse_dflash2_prefill_subslice failure must invalidate draft state"
        );
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq).unwrap(), 64);
            let swa = coord.sliding_adapter().unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            let table = swa.block_table_for(seq).unwrap();
            assert_eq!(table.num_blocks(), 4);
            assert_ne!(table.blocks()[2].block_id, null_id);
            assert_ne!(table.blocks()[3].block_id, null_id);
        }

        // Final slice `[64..80)` finishes cleanly as AR and matches clean reference logits.
        let final_logits = inner
            .run_scheduled_prefill_slice(
                seq,
                &prompt,
                &prefix,
                64,
                80,
                Stream::default(DeviceType::Gpu),
                true,
            )
            .unwrap()
            .unwrap();
        final_logits.eval();
        let final_vals = final_logits.to_float32().unwrap();
        let ref_vals = seed_d128(&mut ref_inner, seq, &prompt, false);
        let max_err = final_vals
            .iter()
            .zip(&ref_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 0.05,
            "final prefill after best-effort draft flush invalidation diverged: max_err={max_err}"
        );
    }

    #[test]
    fn scheduler_downgrades_to_ar_after_solo_tree_commit_and_prefill_draft_loss() {
        use mlx_core::decode_profiler::DecodeProfiler;
        use mlx_core::engine;
        use mlx_core::engine::backend::{ChatBackend, PagedPrefix};
        use mlx_core::engine::hybrid_scheduler::{
            HybridStepExecutor, ScheduledReply, ScheduledTurn,
        };
        use mlx_core::engine::scheduler::{Scheduler, SchedulerAction, StepKind, TurnState};
        use mlx_core::models::gemma4::dspark_decode::tests::{
            tiny_qwen_tokenizer, tiny_turn_config,
        };
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            fail_next_solo_tree_append_taps_for_test, with_muse_verify_tree_override,
        };
        use rand::SeedableRng;
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        struct SoloAppendHookReset;
        impl Drop for SoloAppendHookReset {
            fn drop(&mut self) {
                fail_next_solo_tree_append_taps_for_test(false);
            }
        }
        let _reset = SoloAppendHookReset;

        fn build_d128_spec_turn(
            inner: &mut MuseGlimmerInner,
            seq: u32,
            prompt: Vec<u32>,
            max_new_tokens: i32,
            reuse_cache: bool,
        ) -> TurnState<
            ScheduledTurn<<MuseGlimmerInner as engine::backend::PagedBackend>::PrefixState>,
        > {
            let mut config = tiny_turn_config(Some(8), max_new_tokens);
            config.reuse_cache = Some(reuse_cache);
            let mut params = inner.resolve_params(&config);
            params.mtp_adaptive_depth = false;
            params.mtp_depth = 8;
            params.max_consecutive_tokens = 0;
            params.max_ngram_repeats = 0;
            params.extra_eos_ids.clear();
            let thinking = inner.thinking_setup(&config);
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &prompt, &[], reuse_cache, 0, 16)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(prefix) => prefix,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            let (reply, _rx) = tokio::sync::oneshot::channel();
            let requested_tokens = engine::scheduler::scheduled_materialized_tokens(
                prompt.len() as u32,
                params.max_new_tokens.max(0) as u32,
            );
            let payload = ScheduledTurn::new_for_test(
                format!("muse-downgrade-owner-{seq}"),
                Some(rand::rngs::StdRng::seed_from_u64(u64::from(seq))),
                tiny_qwen_tokenizer(),
                999,
                config,
                params,
                thinking,
                prompt.clone(),
                prefix,
                reuse_cache,
                ScheduledReply::Sync(reply),
                engine::penalties::ReasoningTracker::new(thinking.enabled, thinking.budget, &[]),
                Stream::default(DeviceType::Gpu),
                DecodeProfiler::new("muse-r2b-downgrade-test", "MuseGlimmer"),
                requested_tokens,
            );
            let cached = payload.prefix.effective_cached_prefix_len() as u32;
            let mut turn = TurnState::new(
                seq,
                prompt,
                cached,
                Vec::new(),
                Some(Arc::new(AtomicBool::new(false))),
                payload,
            )
            .unwrap();
            turn.decode_draft_allowance = 8;
            turn
        }

        // Part (a): End-to-end through `Scheduler` + `HybridStepExecutor`:
        // Inject solo-tree `append_taps_path` failure on wave 1 -> verify the solo-tree
        // commit preserves accepted target tokens, immediately downgrades the turn to AR
        // (`scheduled_speculation == None`, `decode_draft_allowance == 0`), and all
        // subsequent decode steps succeed in AR mode without `"DFlash owner context missing"`.
        with_muse_verify_tree_override(Some(true), || {
            let Some((mut inner, mut ref_inner)) = make_d128_tree_pair(5720, true, false) else {
                return;
            };
            let seq = 921u32;
            let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
            let max_new = 12usize;
            let mut scheduler = Scheduler::<_, (), ()>::new(1, 64).unwrap();
            scheduler
                .enqueue_turn(build_d128_spec_turn(
                    &mut inner,
                    seq,
                    prompt.clone(),
                    max_new as i32,
                    false,
                ))
                .unwrap();

            let mut prefill_done = false;
            let mut decode_waves = 0usize;
            let mut ar_waves_after_tree_loss = 0usize;
            let mut completed_turn = None;

            for _ in 0..80 {
                if prefill_done && decode_waves == 0 {
                    fail_next_solo_tree_append_taps_for_test(true);
                }
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                match action {
                    SchedulerAction::Idle => break,
                    SchedulerAction::Stepped {
                        plan,
                        completed: done,
                        ..
                    } => {
                        let has_prefill = plan.rows.iter().any(|r| r.kind == StepKind::Prefill);
                        let decode_rows: Vec<_> = plan
                            .rows
                            .iter()
                            .filter(|r| r.kind == StepKind::Decode)
                            .collect();
                        if has_prefill {
                            prefill_done = true;
                            assert!(
                                inner.has_scheduled_draft_owner(seq),
                                "draft owner must be active after clean prefill"
                            );
                        }
                        if !decode_rows.is_empty() {
                            decode_waves += 1;
                            if decode_waves == 1 {
                                assert_eq!(decode_rows.len(), 1);
                                assert!(
                                    decode_rows[0].num_tokens > 1,
                                    "wave 1 must plan speculative decode before solo-tree loss"
                                );
                                assert!(
                                    !inner.has_scheduled_draft_owner(seq),
                                    "injected solo-tree append_taps_path failure must drop draft owner"
                                );
                                if let Some(turn) = scheduler.turns().find(|t| t.seq_id == seq) {
                                    assert!(
                                        turn.payload.scheduled_speculation.is_none(),
                                        "scheduler must clear scheduled_speculation right after solo-tree draft loss"
                                    );
                                    assert_eq!(
                                        turn.decode_draft_allowance, 0,
                                        "scheduler must clear decode_draft_allowance right after solo-tree draft loss"
                                    );
                                    assert!(
                                        turn.payload.generated_tokens.len() >= 2,
                                        "solo-tree wave 1 must emit seed + accepted tokens"
                                    );
                                }
                            } else {
                                assert_eq!(
                                    decode_rows[0].num_tokens, 1,
                                    "every decode wave after solo-tree draft loss must plan AR (num_tokens=1)"
                                );
                                ar_waves_after_tree_loss += 1;
                            }
                        }
                        for turn in done {
                            assert!(
                                turn.payload.failure.is_none(),
                                "solo-tree draft loss must downgrade cleanly to AR instead of failing: {:?}",
                                turn.payload.failure
                            );
                            completed_turn = Some(turn);
                        }
                    }
                    _ => {}
                }
            }
            fail_next_solo_tree_append_taps_for_test(false);

            let turn =
                completed_turn.expect("turn must complete cleanly after solo-tree downgrade");
            assert!(
                ar_waves_after_tree_loss >= 2,
                "expected >= 2 AR decode waves after solo-tree draft loss, got {ar_waves_after_tree_loss}"
            );
            assert_eq!(turn.payload.generated_tokens.len(), max_new);
            assert_eq!(turn.payload.finish_reason, "length");
            assert!(
                turn.payload.generated_tokens.iter().all(|&tok| tok < 64),
                "all emitted tokens must be valid vocab IDs: {:?}",
                turn.payload.generated_tokens
            );
            let mut expected_kv = prompt.clone();
            expected_kv.extend_from_slice(&turn.payload.generated_tokens[..max_new - 1]);
            assert_eq!(
                inner.paged_adapter().unwrap().request_tokens_for(seq),
                Some(expected_kv.as_slice()),
                "target KV frontier must match committed prompt + generated[..max_new-1]"
            );

            // Verify against a clean 1D AR reference run that every emitted token matches
            // greedy target argmax on the clean reference model.
            let mut ref_logits = seed_d128(&mut ref_inner, seq, &prompt, false);
            for (step, &emitted) in turn.payload.generated_tokens.iter().enumerate() {
                let expected_tok = argmax_of(&ref_logits);
                assert_eq!(
                    emitted, expected_tok,
                    "solo-tree downgraded token mismatch at step {step}"
                );
                if step + 1 < max_new {
                    ref_logits = step_1d_decode_logits(&mut ref_inner, seq, emitted);
                }
            }
        });

        // Part (b): End-to-end through `Scheduler` + `HybridStepExecutor`:
        // Inject prefill post-prune draft flush failure (`"muse_dflash2_prefill_subslice"`)
        // on chunk `[48..64)` of an 80-token prompt -> verify prefill preserves target KV,
        // first decode step downgrades cleanly to AR (never hitting `"DFlash owner context missing"`),
        // and all emitted tokens match clean 1D AR reference!
        with_muse_verify_tree_override(Some(true), || {
            let Some((mut inner, mut ref_inner)) = make_d128_tree_pair(5721, true, false) else {
                return;
            };
            let seq = 922u32;
            let prompt: Vec<u32> = (0..80).map(|i| ((i * 11 + 3) % 58) as u32 + 1).collect();
            let max_new = 10usize;
            // Token budget 16 slices `[0..80)` into 5 chunks: `[0..16)`, `[16..32)`,
            // `[32..48)`, `[48..64)`, `[64..80)`. Chunk `[48..64)` is non-final and inside
            // DFlash2's 32-token decode window, so it calls `flush_dflash2_prefill_arrays_best_effort`
            // with context `"muse_dflash2_prefill_subslice"`.
            let mut scheduler = Scheduler::<_, (), ()>::new(1, 16).unwrap();
            scheduler
                .enqueue_turn(build_d128_spec_turn(
                    &mut inner,
                    seq,
                    prompt.clone(),
                    max_new as i32,
                    false,
                ))
                .unwrap();

            let mut decode_waves = 0usize;
            let mut ar_waves_after_first = 0usize;
            let mut saw_prefill_draft_loss = false;
            let mut completed_turn = None;

            for _ in 0..80 {
                let arm_prefill_flush_fail = !saw_prefill_draft_loss
                    && scheduler
                        .turns()
                        .find(|t| t.seq_id == seq)
                        .is_some_and(|t| t.num_computed_tokens == 48);
                let _fail_guard = arm_prefill_flush_fail.then(|| {
                    mlx_core::array::fail_native_call_at(
                        "muse_dflash2_prefill_subslice",
                        "simulated prefill post-prune draft flush failure",
                    )
                });
                let action = scheduler
                    .drive_once(&mut HybridStepExecutor::new(&mut inner))
                    .unwrap();
                drop(_fail_guard);

                match action {
                    SchedulerAction::Idle => break,
                    SchedulerAction::Stepped {
                        plan,
                        completed: done,
                        ..
                    } => {
                        if arm_prefill_flush_fail {
                            assert!(
                                !inner.has_scheduled_draft_owner(seq),
                                "prefill post-prune draft flush failure must drop draft owner"
                            );
                            let turn = scheduler
                                .turns()
                                .find(|t| t.seq_id == seq)
                                .expect("turn still running after prefill draft loss");
                            assert!(
                                turn.payload.scheduled_speculation.is_none(),
                                "prefill draft loss must immediately clear scheduled_speculation"
                            );
                            assert_eq!(
                                turn.decode_draft_allowance, 0,
                                "prefill draft loss must immediately clear decode_draft_allowance"
                            );
                            assert_eq!(
                                turn.scheduled_state_bytes, 0,
                                "prefill draft loss must immediately clear scheduled_state_bytes"
                            );
                            saw_prefill_draft_loss = true;
                        }
                        let decode_rows: Vec<_> = plan
                            .rows
                            .iter()
                            .filter(|r| r.kind == StepKind::Decode)
                            .collect();
                        if !decode_rows.is_empty() {
                            assert_eq!(
                                decode_rows[0].num_tokens, 1,
                                "every decode wave after prefill draft loss must plan num_tokens=1"
                            );
                            decode_waves += 1;
                            if decode_waves == 1 {
                                let turn = scheduler
                                    .turns()
                                    .find(|t| t.seq_id == seq)
                                    .expect("turn still running after first AR decode step");
                                assert!(
                                    turn.payload.scheduled_speculation.is_none(),
                                    "first decode step after prefill draft loss must keep scheduled_speculation cleared"
                                );
                                assert_eq!(
                                    turn.decode_draft_allowance, 0,
                                    "first decode step after prefill draft loss must keep decode_draft_allowance cleared"
                                );
                                assert_eq!(
                                    turn.payload.generated_tokens.len(),
                                    1,
                                    "first standard AR decode step must emit prefill seed and queue next AR token"
                                );
                            } else {
                                ar_waves_after_first += 1;
                            }
                        }
                        for turn in done {
                            assert!(
                                turn.payload.failure.is_none(),
                                "prefill draft flush loss must downgrade cleanly to AR instead of failing: {:?}",
                                turn.payload.failure
                            );
                            completed_turn = Some(turn);
                        }
                    }
                    _ => {}
                }
            }

            assert!(
                saw_prefill_draft_loss,
                "test must trigger prefill draft flush failure"
            );
            let turn = completed_turn.expect("turn must complete cleanly after prefill draft loss");
            assert!(
                ar_waves_after_first >= 2,
                "expected >= 2 AR decode waves after wave-1 downgrade, got {ar_waves_after_first}"
            );
            assert_eq!(turn.payload.generated_tokens.len(), max_new);
            assert_eq!(turn.payload.finish_reason, "length");
            let mut expected_kv = prompt.clone();
            expected_kv.extend_from_slice(&turn.payload.generated_tokens[..max_new - 1]);
            assert_eq!(
                inner.paged_adapter().unwrap().request_tokens_for(seq),
                Some(expected_kv.as_slice()),
                "target KV frontier must match prompt + generated[..max_new-1]"
            );

            let mut ref_logits = seed_d128(&mut ref_inner, seq, &prompt, false);
            for (step, &emitted) in turn.payload.generated_tokens.iter().enumerate() {
                let expected_tok = argmax_of(&ref_logits);
                assert_eq!(
                    emitted, expected_tok,
                    "prefill-draft-loss downgraded token mismatch at step {step}"
                );
                if step + 1 < max_new {
                    ref_logits = step_1d_decode_logits(&mut ref_inner, seq, emitted);
                }
            }
        });
    }

    #[test]
    fn prefill_abort_discards_uncommitted_lazy_kv_writes_before_peer_reuses_tail_blocks() {
        use mlx_core::models::muse_glimmer::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
        use std::time::{Duration, Instant};

        if !(mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available())
        {
            return;
        }

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: Option<u32>) -> Self {
                let prev = CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.replace(interval));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        let Some((mut inner, mut ref_inner)) = make_d128_tree_pair(5722, true, false) else {
            return;
        };
        let _cp_guard = CheckpointIntervalGuard::set(Some(1024));
        let work = std::env::temp_dir().join(format!(
            "mlx-muse-prefill-abort-reuse-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let seq_a = 931u32;
        let peer_hold = 932u32;
        let full_filler = 933u32;
        let seq_b = 934u32;
        let prompt_a: Vec<u32> = (0..96).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();
        let prompt_b: Vec<u32> = (0..16).map(|i| ((i * 13 + 19) % 58) as u32 + 1).collect();

        // Compute clean reference KV blocks + follow-up decode logits for `seq_b`.
        let _ = seed_d128(&mut ref_inner, seq_b, &prompt_b, false);
        let (ref_full_block_bytes, ref_swa_block_bytes) = {
            let coord = &mut ref_inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let b_full = full.block_table_for(seq_b).unwrap().blocks()[0].block_id;
            let b_swa = swa.block_table_for(seq_b).unwrap().blocks()[0].block_id;
            (
                full.layer_kv_pool().read_block_all_layers(b_full).unwrap(),
                swa.layer_kv_pool().read_block_all_layers(b_swa).unwrap(),
            )
        };
        let ref_decode_logits = step_1d_decode_logits(&mut ref_inner, seq_b, 5);

        // Pin 60 of Group 0 (Full)'s 64 blocks (1 via `peer_hold` on both groups + 59 via
        // `full_filler` on Full only), leaving EXACTLY 4 free Full blocks: 3 for `seq_a`
        // chunk 0 `[0..48)` and EXACTLY 1 sole free Full block for `seq_a` chunk 1 `[48..64)`.
        // Also pin Group 1 (SWA) down to 6 free blocks below so chunk 0 (`free=3 < 3*2=6`)
        // and chunk 1 (`free=3 < 2*2=4`) satisfy `!swa_has_free_headroom(needed_headroom)`
        // and route through `"muse_prefill_subslice_full_async"`.
        inner
            .reserve_swa_blocks_for_peer_for_test(peer_hold, &[3u32; 16])
            .unwrap();
        {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            full.begin_request(full_filler).unwrap();
            let filler_tokens = vec![4u32; 59 * 16];
            full.record_tokens_for(full_filler, &filler_tokens).unwrap();
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 4);
        }

        let prefix_a = match inner
            .prepare_scheduled_prefix(seq_a, &prompt_a, &[], true, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(seq_a).unwrap();
        assert!(inner.begin_scheduled_dflash(seq_a, 0).unwrap());
        inner.set_active_scheduled_seqs(&[seq_a, peer_hold]);
        pin_swa_free_blocks_down_to(&mut inner, 6, 995);
        inner.activate_paged_seq(seq_a).unwrap();

        // Chunk 0 `[0..48)` consumes 3 Full blocks, leaving EXACTLY 1 free Full block!
        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq_a,
                    &prompt_a,
                    &prefix_a,
                    0,
                    48,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        {
            let full = inner.paged.as_ref().unwrap().coordinator.full_adapter();
            assert_eq!(
                full.block_telemetry().unwrap().free_blocks,
                1,
                "exactly one free Full physical block must remain before chunk 1"
            );
        }

        // Chunk 1 `[48..64)` MUST allocate that sole free Full block, build uncommitted
        // lazy Full KV writes targeting it, fail on `"muse_prefill_subslice_full_async"`,
        // and abort + restore pre-subslice pending writes BEFORE freeing that block!
        let chunk1_err = {
            let _fail_async = mlx_core::array::fail_native_call_at(
                "muse_prefill_subslice_full_async",
                "simulated Group 0 async submission failure",
            );
            inner.run_scheduled_prefill_slice(
                seq_a,
                &prompt_a,
                &prefix_a,
                48,
                64,
                Stream::default(DeviceType::Gpu),
                false,
            )
        };
        assert!(
            chunk1_err.is_err(),
            "expected injected muse_prefill_subslice_full_async failure"
        );

        // Verify zero abandoned lazy KV writes remain, draft state tainted by chunk 1
        // was invalidated, cursor rewound to 48, and the sole Full tail block is free again.
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_a).unwrap(), 48);
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert_eq!(
                full.block_telemetry().unwrap().free_blocks,
                1,
                "aborted chunk 1 must return its sole Full tail block to the free pool"
            );
            assert!(
                full.pending_pool_write_arrays_for_eval().is_empty(),
                "abort_prefill_run must discard uncommitted lazy Full KV writes before freeing tail blocks"
            );
            assert!(
                swa.pending_pool_write_arrays_for_eval().is_empty(),
                "abort_prefill_run must leave no uncommitted lazy SWA KV writes"
            );
        }
        assert!(
            !inner.has_scheduled_draft_owner(seq_a),
            "abort_prefill_run must invalidate draft state updated by failed sub-slice"
        );
        assert_eq!(inner.draft_window_bounds_for_test(seq_a), None);

        // Peer `seq_b` allocates that EXACT sole freed Full physical block (0 free blocks
        // remaining proves exact physical reuse!) and restores clean reference KV bytes
        // into it (simulating StateDisk host-to-pool restore).
        let (reused_full_block_id, reused_swa_block_id) = {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.reset_scheduled_request(seq_b).unwrap();
            coord.record_tokens_all(seq_b, &prompt_b).unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert_eq!(
                full.block_telemetry().unwrap().free_blocks,
                0,
                "seq_b must have reused the exact sole Full physical block freed by seq_a's abort"
            );
            let b_full = full.block_table_for(seq_b).unwrap().blocks()[0].block_id;
            let b_swa = swa.block_table_for(seq_b).unwrap().blocks()[0].block_id;
            let full_refs: Vec<(&[u8], &[u8])> = ref_full_block_bytes
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            let swa_refs: Vec<(&[u8], &[u8])> = ref_swa_block_bytes
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            full.layer_kv_pool()
                .write_block_all_layers(b_full, &full_refs)
                .unwrap();
            swa.layer_kv_pool()
                .write_block_all_layers(b_swa, &swa_refs)
                .unwrap();
            (b_full, b_swa)
        };

        // Evaluate all pending pool writes across both groups and synchronize: if any
        // abandoned lazy write from `seq_a`'s failed chunk 1 survived, it would overwrite
        // `reused_full_block_id` right here!
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
            let actual_full = coord
                .full_adapter()
                .layer_kv_pool()
                .read_block_all_layers(reused_full_block_id)
                .unwrap();
            let actual_swa = coord
                .sliding_adapter()
                .unwrap()
                .layer_kv_pool()
                .read_block_all_layers(reused_swa_block_id)
                .unwrap();
            assert_eq!(
                actual_full, ref_full_block_bytes,
                "reused Full KV physical block must be 100% bit-exact after eval_pending_pool_writes_all"
            );
            assert_eq!(
                actual_swa, ref_swa_block_bytes,
                "reused SWA KV physical block must be 100% bit-exact after eval_pending_pool_writes_all"
            );
        }

        // Release `full_filler` so `seq_b` has a fresh block for token 16, then run a real
        // decode step on `seq_b` (exercising `native_pool_arrays_for_layer` + paged attention
        // against `reused_full_block_id`) and verify both decode logits AND block 0 bytes!
        {
            inner
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .full_adapter_mut()
                .release_request_for(full_filler)
                .unwrap();
        }
        let actual_decode_logits = step_1d_decode_logits(&mut inner, seq_b, 5);
        let max_err = actual_decode_logits
            .iter()
            .zip(&ref_decode_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 0.01,
            "seq_b decode logits on reused Full KV block diverged from clean reference: max_err={max_err}"
        );
        let post_decode_full = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .layer_kv_pool()
            .read_block_all_layers(reused_full_block_id)
            .unwrap();
        assert_eq!(
            post_decode_full, ref_full_block_bytes,
            "reused Full KV block 0 must remain 100% bit-exact after live paged decode"
        );

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn ffi_shape_and_index_ops_return_err_instead_of_aborting_on_invalid_inputs() {
        use mlx_core::array::MxArray;

        // Exact crash reproducers from unequal-budget / mixed spec+AR VerifyTree:
        // `[1, 11]` + `[1, 10]` on axis 0 and `[1, 8]` + `[1]` on axis 0 MUST return Err
        // rather than throwing an uncaught C++ `std::invalid_argument` across `extern "C"`.
        let a_1_11 = MxArray::from_uint32(&[1u32; 11], &[1, 11]).unwrap();
        let b_1_10 = MxArray::from_uint32(&[2u32; 10], &[1, 10]).unwrap();
        assert!(MxArray::concatenate_many(vec![&a_1_11, &b_1_10], Some(0)).is_err());

        let a_1_8 = MxArray::from_uint32(&[3u32; 8], &[1, 8]).unwrap();
        let ar_1 = MxArray::from_uint32(&[4u32], &[1]).unwrap();
        assert!(MxArray::concatenate_many(vec![&a_1_8, &ar_1], Some(0)).is_err());

        // Reshape element-count mismatch, out-of-range slice_axis / take / split_sections.
        assert!(a_1_8.reshape(&[3, 3]).is_err());
        assert!(a_1_8.slice_axis(5, 0, 1).is_err());
        let bad_idx = MxArray::from_int32(&[0], &[1]).unwrap();
        assert!(a_1_8.take(&bad_idx, 5).is_err());
        assert!(a_1_8.split_sections(&[4], 5).is_err());
    }

    #[test]
    fn multi_lane_verify_tree_three_lane_unequal_and_four_lane_greedy_match_1d_decode() {
        use mlx_core::accelerator::{ActiveBackend, active_backend};
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::{
            ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
        };
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            take_muse_decode_ahead_counts, take_muse_gpu_tree_select_count,
            with_muse_gpu_tree_override, with_muse_verify_tree_fixed_rows,
            with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};

        let async_overlap = mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available();
        let gpu_tree_backend = matches!(
            active_backend(),
            ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
        );

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;

        // Part A: 3-lane unequal-budget greedy (`11 + 11 + 10 = 32`), covering:
        //   - Wave 0 (cold): `select_tree_gpu_v2` emits `[1, 11], [1, 11], [1, 10]` ->
        //     flattened to `[11], [11], [10]` before `concatenate_many`, matching 1D AR.
        //   - Wave 1 (hot): 3-lane `MultiLaneDecodeAhead` hit (`(3, 0)` on async hosts).
        //   - Wave 2 (suppressed): `suppressed_open_token` on lane 1 only (`use_fused_argmax == false`),
        //     verifying unequal `[11, V], [11, V], [10, V]` slicing + masked 2nd-best parity.
        {
            let Some((mut tree_inner, mut ref_inner)) =
                make_d128_tree_pair_with_top_k(5801, true, false, 16)
            else {
                return;
            };
            let seqs = [1001u32, 1002, 1003];
            let prompts: [Vec<u32>; 3] = [
                vec![
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8,
                ],
                vec![
                    5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 5, 6, 7, 8,
                    9, 10, 11, 12, 13, 14,
                ],
                vec![
                    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
                    30, 31, 32, 33, 10, 11, 12, 13, 14, 15, 16, 17,
                ],
            ];
            let mut histories: Vec<Vec<u32>> = Vec::with_capacity(3);
            let mut anchors: Vec<u32> = Vec::with_capacity(3);
            for (i, &seq) in seqs.iter().enumerate() {
                let t_logits = seed_d128(&mut tree_inner, seq, &prompts[i], true);
                let r_logits = seed_d128(&mut ref_inner, seq, &prompts[i], false);
                let a = argmax_of(&t_logits);
                assert_eq!(a, argmax_of(&r_logits));
                let mut h = prompts[i].clone();
                h.push(a);
                histories.push(h);
                anchors.push(a);
            }
            let mut rngs: Vec<StdRng> = (0..3)
                .map(|i| StdRng::seed_from_u64(0x5801_0000 + i as u64))
                .collect();

            for wave in 0..3usize {
                let positions: Vec<u32> = seqs
                    .iter()
                    .map(|&seq| {
                        tree_inner
                            .paged
                            .as_ref()
                            .unwrap()
                            .coordinator
                            .request_token_count_all(seq)
                            .unwrap()
                    })
                    .collect();

                // On wave 2, suppress lane 1's unmasked 1D argmax so `any_suppressed == true`.
                let suppressed_lane1 = if wave == 2 {
                    let ref_l1 = step_1d_decode_logits(&mut ref_inner, seqs[1], anchors[1]);
                    let top = argmax_of(&ref_l1);
                    let mut masked = ref_l1;
                    masked[top as usize] = f32::NEG_INFINITY;
                    let second = argmax_of(&masked);
                    assert_ne!(second, top);
                    Some((top, second))
                } else {
                    None
                };

                let _ = take_muse_gpu_tree_select_count();
                let _ = take_muse_decode_ahead_counts();
                let wave_out = with_muse_verify_tree_override(Some(true), || {
                    with_muse_gpu_tree_override(Some(true), || {
                        with_muse_verify_tree_fixed_rows(None, || {
                            let mut rng_iter = rngs.iter_mut();
                            let mut reqs = vec![
                                ScheduledMultiLaneTreeLaneRequest {
                                    seq_id: seqs[0],
                                    anchor: anchors[0],
                                    first_position: positions[0],
                                    max_nodes: 16,
                                    max_depth: 15,
                                    speculative: true,
                                    token_history: &histories[0],
                                    params: &greedy_params,
                                    suppressed_open_token: None,
                                    stop_tokens: &[63],
                                    rng: Some(rng_iter.next().unwrap() as &mut dyn rand::Rng),
                                },
                                ScheduledMultiLaneTreeLaneRequest {
                                    seq_id: seqs[1],
                                    anchor: anchors[1],
                                    first_position: positions[1],
                                    max_nodes: 16,
                                    max_depth: 15,
                                    speculative: true,
                                    token_history: &histories[1],
                                    params: &greedy_params,
                                    suppressed_open_token: suppressed_lane1.map(|(top, _)| top),
                                    stop_tokens: &[63],
                                    rng: Some(rng_iter.next().unwrap() as &mut dyn rand::Rng),
                                },
                                ScheduledMultiLaneTreeLaneRequest {
                                    seq_id: seqs[2],
                                    anchor: anchors[2],
                                    first_position: positions[2],
                                    max_nodes: 16,
                                    max_depth: 15,
                                    speculative: true,
                                    token_history: &histories[2],
                                    params: &greedy_params,
                                    suppressed_open_token: None,
                                    stop_tokens: &[63],
                                    rng: Some(rng_iter.next().unwrap() as &mut dyn rand::Rng),
                                },
                            ];
                            tree_inner
                                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                                .unwrap()
                        })
                    })
                })
                .expect("3-lane unequal-budget (11+11+10) greedy multi-lane VerifyTree must run");

                if gpu_tree_backend {
                    assert_eq!(take_muse_gpu_tree_select_count(), 1);
                    // Verify exact unequal `gpu_budgets = [11, 11, 10]` booked & patched cleanly.
                    let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
                    for (i, (&seq, &expected_budget)) in
                        seqs.iter().zip(&[11usize, 11, 10]).enumerate()
                    {
                        let full_open = coord.full_adapter().request_tokens_for(seq).unwrap();
                        let swa_open = coord
                            .sliding_adapter()
                            .unwrap()
                            .request_tokens_for(seq)
                            .unwrap();
                        assert_eq!(full_open, swa_open);
                        assert_eq!(
                            full_open.len(),
                            positions[i] as usize + expected_budget,
                            "wave {wave} lane {i} must book exact unequal budget {expected_budget}"
                        );
                        assert!(full_open.iter().all(|&tok| tok != u32::MAX));
                    }
                }
                if async_overlap && wave >= 1 {
                    assert_eq!(
                        take_muse_decode_ahead_counts(),
                        (3, 0),
                        "wave {wave}: 3-lane MultiLaneDecodeAhead must hit all 3 lanes"
                    );
                }

                let lane_res: Vec<_> = wave_out.into_iter().map(|r| r.unwrap().tree).collect();
                if let Some((_, expected_second)) = suppressed_lane1 {
                    assert_eq!(
                        lane_res[1].emitted_tokens[0], expected_second,
                        "suppressed_open_token on unequal 3-lane wave must emit exact 2nd-best token"
                    );
                }
                let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = seqs
                    .iter()
                    .enumerate()
                    .map(|(i, &seq)| {
                        if i == 1 && suppressed_lane1.is_some() {
                            ScheduledMultiLaneTreeCommit {
                                seq_id: seq,
                                keep_nodes: &lane_res[i].accepted_nodes[..1],
                                is_contiguous_prefix: true,
                                emitted_tokens: &lane_res[i].emitted_tokens[..1],
                            }
                        } else {
                            ScheduledMultiLaneTreeCommit {
                                seq_id: seq,
                                keep_nodes: &lane_res[i].accepted_nodes,
                                is_contiguous_prefix: lane_res[i].is_contiguous_prefix,
                                emitted_tokens: &lane_res[i].emitted_tokens,
                            }
                        }
                    })
                    .collect();
                let commit_out = tree_inner
                    .commit_scheduled_multi_lane_verify_tree_with_continue(
                        &commits,
                        &[true, true, true],
                    )
                    .unwrap();
                for (i, r) in commit_out.into_iter().enumerate() {
                    assert!(r.is_ok(), "wave {wave} lane {i} commit failed: {r:?}");
                }

                for (i, &seq) in seqs.iter().enumerate() {
                    if i == 1
                        && let Some((_, expected_second)) = suppressed_lane1
                    {
                        histories[i].push(expected_second);
                        anchors[i] = expected_second;
                    } else {
                        let mut ref_anchor = anchors[i];
                        for (step_idx, &emitted) in lane_res[i].emitted_tokens.iter().enumerate() {
                            let ref_tok =
                                argmax_of(&step_1d_decode_logits(&mut ref_inner, seq, ref_anchor));
                            assert_eq!(
                                emitted, ref_tok,
                                "3-lane wave {wave} lane {i} step {step_idx}: {emitted} != 1D AR {ref_tok}"
                            );
                            ref_anchor = ref_tok;
                        }
                        histories[i].extend_from_slice(&lane_res[i].emitted_tokens);
                        anchors[i] = ref_anchor;
                    }
                    let ref_recorded = ref_inner
                        .paged_adapter()
                        .unwrap()
                        .request_tokens_for(seq)
                        .unwrap();
                    let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
                    assert_eq!(
                        coord.full_adapter().request_tokens_for(seq).unwrap(),
                        ref_recorded
                    );
                    assert_eq!(
                        coord
                            .sliding_adapter()
                            .unwrap()
                            .request_tokens_for(seq)
                            .unwrap(),
                        ref_recorded
                    );
                    assert_eq!(
                        tree_inner.scheduled_dflash_context_len(seq),
                        Some(ref_recorded.len() as i32)
                    );
                }
            }

            // Follow-up 1D decode verifies Full INT8 + SWA BF16 parity across all 3 lanes.
            for (i, &seq) in seqs.iter().enumerate() {
                let t_logits = step_1d_decode_logits(&mut tree_inner, seq, anchors[i]);
                let r_logits = step_1d_decode_logits(&mut ref_inner, seq, anchors[i]);
                let err = t_logits
                    .iter()
                    .zip(&r_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(err < 0.05, "3-lane post-tree decode lane {i} err={err}");
            }
        }

        // Part B: 4-lane concurrent greedy covering:
        //   - Wave 0 & 1: equal `8 + 8 + 8 + 8 = 32` (`uniform_8_lanes` + 4-lane DecodeAhead hit)
        //   - Wave 2: unequal 4-lane caps (`8 + 8 + 8 + 5 = 29`)
        //   - Wave 3: mixed 3 spec + 1 AR peer (`11 + 10 + 10 + 1 = 32`, `will_continue = [true, false, true, false]`)
        //   - Wave 4: 4-lane `abort_scheduled_multi_lane_verify_tree` rollback parity
        {
            let Some((mut tree_inner, mut ref_inner)) =
                make_d128_tree_pair_with_top_k(5802, true, false, 16)
            else {
                return;
            };
            let seqs = [1011u32, 1012, 1013, 1014];
            let prompts: [Vec<u32>; 4] = [
                (0..20).map(|i| ((i * 3 + 1) % 58) as u32 + 1).collect(),
                (0..22).map(|i| ((i * 5 + 7) % 58) as u32 + 1).collect(),
                (0..24).map(|i| ((i * 7 + 11) % 58) as u32 + 1).collect(),
                (0..26).map(|i| ((i * 11 + 13) % 58) as u32 + 1).collect(),
            ];
            let mut histories: Vec<Vec<u32>> = Vec::with_capacity(4);
            let mut anchors: Vec<u32> = Vec::with_capacity(4);
            for (i, &seq) in seqs.iter().enumerate() {
                let t_logits = seed_d128(&mut tree_inner, seq, &prompts[i], true);
                let r_logits = seed_d128(&mut ref_inner, seq, &prompts[i], false);
                let a = argmax_of(&t_logits);
                assert_eq!(a, argmax_of(&r_logits));
                let mut h = prompts[i].clone();
                h.push(a);
                histories.push(h);
                anchors.push(a);
            }
            let mut rngs: Vec<StdRng> = (0..4)
                .map(|i| StdRng::seed_from_u64(0x5802_0000 + i as u64))
                .collect();

            for wave in 0..4usize {
                if wave == 3 {
                    // Downgrade lane 3 (`1014`) to an AR peer so wave 3 tests 3 spec + 1 AR (`11+10+10+1`).
                    tree_inner.release_scheduled_speculation(seqs[3]);
                }
                let positions: Vec<u32> = seqs
                    .iter()
                    .map(|&seq| {
                        tree_inner
                            .paged
                            .as_ref()
                            .unwrap()
                            .coordinator
                            .request_token_count_all(seq)
                            .unwrap()
                    })
                    .collect();
                let lane_caps: [usize; 4] = match wave {
                    0 | 1 => [16, 16, 16, 16],
                    2 => [16, 16, 16, 5],
                    3 => [16, 16, 16, 1],
                    _ => unreachable!(),
                };
                let lane_spec: [bool; 4] = [true, true, true, wave < 3];
                let expected_budgets: [usize; 4] = match wave {
                    0 | 1 => [8, 8, 8, 8],
                    2 => [8, 8, 8, 5],
                    3 => [11, 10, 10, 1],
                    _ => unreachable!(),
                };

                let _ = take_muse_gpu_tree_select_count();
                let _ = take_muse_decode_ahead_counts();
                let wave_out = with_muse_verify_tree_override(Some(true), || {
                    with_muse_gpu_tree_override(Some(true), || {
                        with_muse_verify_tree_fixed_rows(None, || {
                            let mut rng_iter = rngs.iter_mut();
                            let mut reqs = Vec::with_capacity(4);
                            for i in 0..4 {
                                let r = rng_iter.next().unwrap();
                                reqs.push(ScheduledMultiLaneTreeLaneRequest {
                                    seq_id: seqs[i],
                                    anchor: anchors[i],
                                    first_position: positions[i],
                                    max_nodes: lane_caps[i],
                                    max_depth: lane_caps[i].saturating_sub(1),
                                    speculative: lane_spec[i],
                                    token_history: &histories[i],
                                    params: &greedy_params,
                                    suppressed_open_token: None,
                                    stop_tokens: &[63],
                                    rng: lane_spec[i].then_some(r as &mut dyn rand::Rng),
                                });
                            }
                            tree_inner
                                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                                .unwrap()
                        })
                    })
                })
                .expect("4-lane greedy multi-lane VerifyTree must run");

                if gpu_tree_backend {
                    assert_eq!(take_muse_gpu_tree_select_count(), 1);
                    let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
                    for i in 0..4 {
                        let full_open = coord.full_adapter().request_tokens_for(seqs[i]).unwrap();
                        assert_eq!(
                            full_open.len(),
                            positions[i] as usize + expected_budgets[i],
                            "4-lane wave {wave} lane {i} must book exact budget {}",
                            expected_budgets[i]
                        );
                        assert!(full_open.iter().all(|&tok| tok != u32::MAX));
                    }
                }
                if async_overlap && wave == 1 {
                    assert_eq!(take_muse_decode_ahead_counts(), (4, 0));
                } else if async_overlap && wave == 3 {
                    assert_eq!(take_muse_decode_ahead_counts(), (3, 0));
                }

                let lane_res: Vec<_> = wave_out.into_iter().map(|r| r.unwrap().tree).collect();
                if wave == 3 {
                    assert_eq!(lane_res[3].tree_nodes, 1);
                    assert_eq!(lane_res[3].emitted_tokens.len(), 1);
                }
                let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = seqs
                    .iter()
                    .enumerate()
                    .map(|(i, &seq)| ScheduledMultiLaneTreeCommit {
                        seq_id: seq,
                        keep_nodes: &lane_res[i].accepted_nodes,
                        is_contiguous_prefix: lane_res[i].is_contiguous_prefix,
                        emitted_tokens: &lane_res[i].emitted_tokens,
                    })
                    .collect();
                let will_cont = if wave == 3 {
                    [true, false, true, false]
                } else {
                    [true, true, true, true]
                };
                for (i, r) in tree_inner
                    .commit_scheduled_multi_lane_verify_tree_with_continue(&commits, &will_cont)
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    assert!(
                        r.is_ok(),
                        "4-lane wave {wave} lane {i} commit failed: {r:?}"
                    );
                }

                for (i, &seq) in seqs.iter().enumerate() {
                    let mut ref_anchor = anchors[i];
                    for (step_idx, &emitted) in lane_res[i].emitted_tokens.iter().enumerate() {
                        let ref_tok =
                            argmax_of(&step_1d_decode_logits(&mut ref_inner, seq, ref_anchor));
                        assert_eq!(
                            emitted, ref_tok,
                            "4-lane wave {wave} lane {i} step {step_idx}: {emitted} != 1D AR {ref_tok}"
                        );
                        ref_anchor = ref_tok;
                    }
                    histories[i].extend_from_slice(&lane_res[i].emitted_tokens);
                    anchors[i] = ref_anchor;
                    let ref_recorded = ref_inner
                        .paged_adapter()
                        .unwrap()
                        .request_tokens_for(seq)
                        .unwrap();
                    let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
                    assert_eq!(
                        coord.full_adapter().request_tokens_for(seq).unwrap(),
                        ref_recorded
                    );
                    assert_eq!(
                        coord
                            .sliding_adapter()
                            .unwrap()
                            .request_tokens_for(seq)
                            .unwrap(),
                        ref_recorded
                    );
                    if lane_spec[i] {
                        assert_eq!(
                            tree_inner.scheduled_dflash_context_len(seq),
                            Some(ref_recorded.len() as i32)
                        );
                    }
                }
            }

            // Wave 4: Abort an open 4-lane wave and verify clean rollback on all 4 lanes.
            let pre_abort: Vec<u32> = seqs
                .iter()
                .map(|&seq| {
                    tree_inner
                        .paged
                        .as_ref()
                        .unwrap()
                        .coordinator
                        .request_token_count_all(seq)
                        .unwrap()
                })
                .collect();
            let opened = with_muse_verify_tree_override(Some(true), || {
                with_muse_gpu_tree_override(Some(true), || {
                    with_muse_verify_tree_fixed_rows(None, || {
                        let mut rng_iter = rngs.iter_mut();
                        let mut reqs = Vec::with_capacity(4);
                        for i in 0..4 {
                            let r = rng_iter.next().unwrap();
                            let is_spec = i < 3;
                            reqs.push(ScheduledMultiLaneTreeLaneRequest {
                                seq_id: seqs[i],
                                anchor: anchors[i],
                                first_position: pre_abort[i],
                                max_nodes: if is_spec { 16 } else { 1 },
                                max_depth: if is_spec { 15 } else { 0 },
                                speculative: is_spec,
                                token_history: &histories[i],
                                params: &greedy_params,
                                suppressed_open_token: None,
                                stop_tokens: &[63],
                                rng: is_spec.then_some(r as &mut dyn rand::Rng),
                            });
                        }
                        tree_inner
                            .try_verify_scheduled_multi_lane_tree(&mut reqs)
                            .unwrap()
                    })
                })
            });
            assert!(opened.is_some());
            tree_inner.abort_scheduled_multi_lane_verify_tree(&seqs);
            for (i, &seq) in seqs.iter().enumerate() {
                let ref_recorded = ref_inner
                    .paged_adapter()
                    .unwrap()
                    .request_tokens_for(seq)
                    .unwrap();
                let coord = &tree_inner.paged.as_ref().unwrap().coordinator;
                assert_eq!(coord.request_token_count_all(seq).unwrap(), pre_abort[i]);
                assert_eq!(
                    coord.full_adapter().request_tokens_for(seq).unwrap(),
                    ref_recorded
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .request_tokens_for(seq)
                        .unwrap(),
                    ref_recorded
                );
            }
        }
    }

    #[test]
    fn multi_lane_verify_tree_sampled_and_mixed_greedy_ar_three_and_four_lanes() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::{
            ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
        };
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            with_muse_verify_tree_fixed_rows, with_muse_verify_tree_override,
        };
        use mlx_core::models::qwen3_5::verify_tree::sampled::sampled_tree_kernel_supported;
        use rand::{SeedableRng, rngs::StdRng};

        if !sampled_tree_kernel_supported() {
            return;
        }

        let Some((mut tree_inner, mut ref_inner)) =
            make_d128_tree_pair_with_top_k(5803, true, false, 16)
        else {
            return;
        };

        let seqs = [1101u32, 1102, 1103, 1104];
        let prompts: [Vec<u32>; 4] = [
            (0..20).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect(),
            (0..22).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect(),
            (0..24).map(|i| ((i * 3 + 9) % 58) as u32 + 1).collect(),
            (0..26).map(|i| ((i * 11 + 1) % 58) as u32 + 1).collect(),
        ];
        let mut histories: Vec<Vec<u32>> = Vec::with_capacity(4);
        let mut anchors: Vec<u32> = Vec::with_capacity(4);
        for (i, &seq) in seqs.iter().enumerate() {
            let logits = seed_d128(&mut tree_inner, seq, &prompts[i], true);
            if i == 0 {
                let _ = seed_d128(&mut ref_inner, seq, &prompts[i], false);
            }
            let a = argmax_of(&logits);
            let mut h = prompts[i].clone();
            h.push(a);
            histories.push(h);
            anchors.push(a);
        }

        let mut sampled_t1_params = extract_chat_params(&ChatConfig {
            temperature: Some(1.0),
            top_k: Some(16),
            top_p: Some(0.95),
            ..Default::default()
        });
        sampled_t1_params.mtp_depth = 8;

        let mut sampled_t08_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.8),
            top_k: Some(16),
            top_p: Some(0.95),
            ..Default::default()
        });
        sampled_t08_params.mtp_depth = 8;

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;

        let mut rngs: Vec<StdRng> = (0..4)
            .map(|i| StdRng::seed_from_u64(0x5803_0000 + i as u64))
            .collect();

        // Part A: 4-lane homogeneous sampled (`temperature = 1.0`, Path 4B
        // `submit_sampled_tree_rows_batched`), 2 consecutive waves (`total_rows <= 32`).
        for wave in 0..2usize {
            let positions: Vec<u32> = seqs
                .iter()
                .map(|&seq| {
                    tree_inner
                        .paged
                        .as_ref()
                        .unwrap()
                        .coordinator
                        .request_token_count_all(seq)
                        .unwrap()
                })
                .collect();
            let wave_out = with_muse_verify_tree_override(Some(true), || {
                with_muse_verify_tree_fixed_rows(Some(8), || {
                    let mut rng_iter = rngs.iter_mut();
                    let mut reqs = Vec::with_capacity(4);
                    for i in 0..4 {
                        reqs.push(ScheduledMultiLaneTreeLaneRequest {
                            seq_id: seqs[i],
                            anchor: anchors[i],
                            first_position: positions[i],
                            max_nodes: 16,
                            max_depth: 15,
                            speculative: true,
                            token_history: &histories[i],
                            params: &sampled_t1_params,
                            suppressed_open_token: None,
                            stop_tokens: &[63],
                            rng: Some(rng_iter.next().unwrap() as &mut dyn rand::Rng),
                        });
                    }
                    tree_inner
                        .try_verify_scheduled_multi_lane_tree(&mut reqs)
                        .unwrap()
                })
            })
            .expect("4-lane homogeneous sampled (T=1.0) multi-lane VerifyTree must run");

            let lane_res: Vec<_> = wave_out
                .into_iter()
                .map(|r| {
                    let out = r.unwrap();
                    assert!(out.trailing_empty_row_error.is_none());
                    out.tree
                })
                .collect();
            let total_nodes: usize = lane_res.iter().map(|t| t.tree_nodes).sum();
            assert!(
                total_nodes > 4 && total_nodes <= 32,
                "wave {wave}: expected 4 < total_nodes <= 32, got {total_nodes}"
            );
            for (i, t) in lane_res.iter().enumerate() {
                assert!(!t.emitted_tokens.is_empty());
                assert_eq!(t.accepted_nodes.len(), t.emitted_tokens.len());
                assert_eq!(t.accepted_nodes[0], 0);
                assert!(t.accepted_nodes.windows(2).all(|w| w[0] < w[1]));
                assert!(
                    t.emitted_tokens.iter().all(|&tok| tok < 64),
                    "4-lane sampled wave {wave} lane {i} emitted out-of-vocab token: {:?}",
                    t.emitted_tokens
                );
            }
            let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = seqs
                .iter()
                .enumerate()
                .map(|(i, &seq)| ScheduledMultiLaneTreeCommit {
                    seq_id: seq,
                    keep_nodes: &lane_res[i].accepted_nodes,
                    is_contiguous_prefix: lane_res[i].is_contiguous_prefix,
                    emitted_tokens: &lane_res[i].emitted_tokens,
                })
                .collect();
            for (i, r) in tree_inner
                .commit_scheduled_multi_lane_verify_tree_with_continue(
                    &commits,
                    &[true, true, true, true],
                )
                .unwrap()
                .into_iter()
                .enumerate()
            {
                assert!(
                    r.is_ok(),
                    "4-lane sampled wave {wave} lane {i} commit failed: {r:?}"
                );
            }
            for (i, &seq) in seqs.iter().enumerate() {
                if i == 0 {
                    // Keep `ref_inner` in lockstep for lane 0 so Part B can check exact greedy parity.
                    let mut ref_a = anchors[0];
                    for &tok in &lane_res[0].emitted_tokens {
                        let _ = step_1d_decode_logits(&mut ref_inner, seq, ref_a);
                        ref_a = tok;
                    }
                }
                histories[i].extend_from_slice(&lane_res[i].emitted_tokens);
                anchors[i] = *lane_res[i].emitted_tokens.last().unwrap();
                let expected_committed = positions[i] + lane_res[i].accepted_nodes.len() as u32;
                assert_eq!(
                    tree_inner
                        .paged
                        .as_ref()
                        .unwrap()
                        .coordinator
                        .request_token_count_all(seq)
                        .unwrap(),
                    expected_committed
                );
                assert_eq!(
                    tree_inner.scheduled_dflash_context_len(seq),
                    Some(expected_committed as i32)
                );
            }
        }

        // Part B: 3-lane heterogeneous Path 4B wave:
        //   - Lane 0 (`1101`): greedy speculative (`T=0.0`)
        //   - Lane 1 (`1102`): sampled speculative (`T=0.8`)
        //   - Lane 2 (`1103`): sampled AR peer (`T=1.0`, `speculative = false`, `rng = None`)
        tree_inner.release_scheduled_speculation(seqs[2]);
        let pos_b: Vec<u32> = seqs[..3]
            .iter()
            .map(|&seq| {
                tree_inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(seq)
                    .unwrap()
            })
            .collect();
        let mixed_out = with_muse_verify_tree_override(Some(true), || {
            with_muse_verify_tree_fixed_rows(Some(12), || {
                let mut rng_iter = rngs.iter_mut();
                let r0 = rng_iter.next().unwrap();
                let r1 = rng_iter.next().unwrap();
                let mut reqs = vec![
                    ScheduledMultiLaneTreeLaneRequest {
                        seq_id: seqs[0],
                        anchor: anchors[0],
                        first_position: pos_b[0],
                        max_nodes: 12,
                        max_depth: 11,
                        speculative: true,
                        token_history: &histories[0],
                        params: &greedy_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: Some(r0 as &mut dyn rand::Rng),
                    },
                    ScheduledMultiLaneTreeLaneRequest {
                        seq_id: seqs[1],
                        anchor: anchors[1],
                        first_position: pos_b[1],
                        max_nodes: 12,
                        max_depth: 11,
                        speculative: true,
                        token_history: &histories[1],
                        params: &sampled_t08_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: Some(r1 as &mut dyn rand::Rng),
                    },
                    ScheduledMultiLaneTreeLaneRequest {
                        seq_id: seqs[2],
                        anchor: anchors[2],
                        first_position: pos_b[2],
                        max_nodes: 1,
                        max_depth: 0,
                        speculative: false,
                        token_history: &histories[2],
                        params: &sampled_t1_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: None,
                    },
                ];
                tree_inner
                    .try_verify_scheduled_multi_lane_tree(&mut reqs)
                    .unwrap()
            })
        })
        .expect("3-lane mixed greedy+sampled+AR Path 4B multi-lane VerifyTree must run");

        let mixed_res: Vec<_> = mixed_out
            .into_iter()
            .map(|r| {
                let out = r.unwrap();
                assert!(out.trailing_empty_row_error.is_none());
                out.tree
            })
            .collect();
        assert_eq!(mixed_res[2].tree_nodes, 1);
        assert_eq!(mixed_res[2].emitted_tokens.len(), 1);
        assert!(mixed_res[2].emitted_tokens[0] < 64);

        let mixed_commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
            .map(|i| ScheduledMultiLaneTreeCommit {
                seq_id: seqs[i],
                keep_nodes: &mixed_res[i].accepted_nodes,
                is_contiguous_prefix: mixed_res[i].is_contiguous_prefix,
                emitted_tokens: &mixed_res[i].emitted_tokens,
            })
            .collect();
        for (i, r) in tree_inner
            .commit_scheduled_multi_lane_verify_tree_with_continue(
                &mixed_commits,
                &[true, true, false],
            )
            .unwrap()
            .into_iter()
            .enumerate()
        {
            assert!(r.is_ok(), "3-lane mixed commit lane {i} failed: {r:?}");
        }

        // Verify greedy lane 0 matches 1D AR reference argmax token-for-token!
        let mut ref_a0 = anchors[0];
        for (step_idx, &emitted) in mixed_res[0].emitted_tokens.iter().enumerate() {
            let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, seqs[0], ref_a0));
            assert_eq!(
                emitted, ref_tok,
                "3-lane mixed greedy lane 0 step {step_idx}: {emitted} != 1D AR {ref_tok}"
            );
            ref_a0 = ref_tok;
        }

        // Follow-up 1D decode produces finite logits on all 3 lanes.
        for i in 0..3 {
            let next_a = *mixed_res[i].emitted_tokens.last().unwrap();
            let logits = step_1d_decode_logits(&mut tree_inner, seqs[i], next_a);
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "3-lane mixed post-tree decode lane {i} returned non-finite logits"
            );
        }
    }

    #[test]
    fn multi_lane_verify_tree_mid_wave_failure_discards_lazy_writes_before_peer_reuses_tail_blocks()
    {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledMultiLaneTreeLaneRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            fail_next_multi_lane_verify_tree_after_layer_for_test, with_muse_gpu_tree_override,
            with_muse_verify_tree_fixed_rows, with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};

        struct FailLayerGuard;
        impl Drop for FailLayerGuard {
            fn drop(&mut self) {
                fail_next_multi_lane_verify_tree_after_layer_for_test(None);
            }
        }

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;

        // Exercise BOTH Path 4A (`use_gpu_tree = true`) and Path 4B (`use_gpu_tree = false`).
        for (case_idx, &use_gpu_tree) in [true, false].iter().enumerate() {
            let Some((mut inner, mut ref_inner)) =
                make_d128_tree_pair_with_top_k(5901 + case_idx as u64, true, false, 16)
            else {
                return;
            };

            let seq_a1 = 1201u32;
            let seq_a2 = 1202u32;
            let seq_peer1 = 1203u32;
            let seq_peer2 = 1204u32;
            // Exact block-boundary prompts (16 tokens = 1 full block) so a multi-lane
            // VerifyTree wave MUST allocate 1 fresh physical tail block per lane on BOTH
            // Group 0 (Full INT8) and Group 1 (SWA BF16).
            let prompt_a1: Vec<u32> = (0..16).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
            let prompt_a2: Vec<u32> = (0..16).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();
            let prompt_peer: Vec<u32> = (0..16).map(|i| ((i * 11 + 9) % 58) as u32 + 1).collect();

            // Clean reference KV blocks + follow-up decode logits for `seq_peer1`.
            let _ = seed_d128(&mut ref_inner, seq_peer1, &prompt_peer, false);
            let (ref_full_block_bytes, ref_swa_block_bytes) = {
                let coord = &mut ref_inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                let b_full = full.block_table_for(seq_peer1).unwrap().blocks()[0].block_id;
                let b_swa = swa.block_table_for(seq_peer1).unwrap().blocks()[0].block_id;
                (
                    full.layer_kv_pool().read_block_all_layers(b_full).unwrap(),
                    swa.layer_kv_pool().read_block_all_layers(b_swa).unwrap(),
                )
            };
            let ref_decode_logits = step_1d_decode_logits(&mut ref_inner, seq_peer1, 5);

            // Seed the two active speculative lanes at exact position 16.
            let logits_a1 = seed_d128(&mut inner, seq_a1, &prompt_a1, true);
            let logits_a2 = seed_d128(&mut inner, seq_a2, &prompt_a2, true);
            let anchor_a1 = argmax_of(&logits_a1);
            let anchor_a2 = argmax_of(&logits_a2);
            let mut hist_a1 = prompt_a1.clone();
            hist_a1.push(anchor_a1);
            let mut hist_a2 = prompt_a2.clone();
            hist_a2.push(anchor_a2);
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
            }

            // Pin BOTH Group 0 (Full) and Group 1 (SWA) down to EXACTLY 2 free blocks:
            // the exact 2 physical tail blocks the multi-lane wave must reserve for
            // `seq_a1` and `seq_a2`!
            {
                let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
                let bs = full.block_size() as usize;
                let mut filler_seq = 1280u32;
                loop {
                    let free = full.block_telemetry().unwrap().free_blocks;
                    if free <= 2 {
                        break;
                    }
                    let take = (free - 2).min(24);
                    full.begin_request(filler_seq).unwrap();
                    full.record_tokens_for(filler_seq, &vec![4u32; take as usize * bs])
                        .unwrap();
                    filler_seq += 1;
                }
                assert_eq!(full.block_telemetry().unwrap().free_blocks, 2);
            }
            pin_swa_free_blocks_down_to(&mut inner, 2, 1290);

            // Fail mid-wave right after layer 3 (all 3 SWA layers + 1 Full layer have
            // built lazy QKV pool writes targeting the 2 reserved tail blocks AND lazy
            // `prefill_workspaces`, BEFORE early submission / eval).
            let mut rng1 = StdRng::seed_from_u64(0x5901_0001 + case_idx as u64);
            let mut rng2 = StdRng::seed_from_u64(0x5901_0002 + case_idx as u64);
            let wave_res = {
                let _fail_guard = FailLayerGuard;
                fail_next_multi_lane_verify_tree_after_layer_for_test(Some(3));
                with_muse_verify_tree_override(Some(true), || {
                    with_muse_gpu_tree_override(Some(use_gpu_tree), || {
                        with_muse_verify_tree_fixed_rows(Some(8), || {
                            let mut reqs = vec![
                                ScheduledMultiLaneTreeLaneRequest {
                                    seq_id: seq_a1,
                                    anchor: anchor_a1,
                                    first_position: 16,
                                    max_nodes: 8,
                                    max_depth: 7,
                                    speculative: true,
                                    token_history: &hist_a1,
                                    params: &greedy_params,
                                    suppressed_open_token: None,
                                    stop_tokens: &[63],
                                    rng: Some(&mut rng1 as &mut dyn rand::Rng),
                                },
                                ScheduledMultiLaneTreeLaneRequest {
                                    seq_id: seq_a2,
                                    anchor: anchor_a2,
                                    first_position: 16,
                                    max_nodes: 8,
                                    max_depth: 7,
                                    speculative: true,
                                    token_history: &hist_a2,
                                    params: &greedy_params,
                                    suppressed_open_token: None,
                                    stop_tokens: &[63],
                                    rng: Some(&mut rng2 as &mut dyn rand::Rng),
                                },
                            ];
                            inner.try_verify_scheduled_multi_lane_tree(&mut reqs)
                        })
                    })
                })
            };
            assert!(
                wave_res.is_err(),
                "use_gpu_tree={use_gpu_tree}: expected injected mid-wave failure after layer 3"
            );

            // Verify token counts rewound, BOTH tail blocks returned to the allocator,
            // AND zero abandoned lazy pool writes or prefill workspaces survived!
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                assert_eq!(coord.request_token_count_all(seq_a1).unwrap(), 16);
                assert_eq!(coord.request_token_count_all(seq_a2).unwrap(), 16);
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                assert_eq!(
                    full.block_telemetry().unwrap().free_blocks,
                    2,
                    "use_gpu_tree={use_gpu_tree}: rolled-back Full tail blocks must be freed after clean GPU fence"
                );
                assert_eq!(
                    swa.block_telemetry().unwrap().free_blocks,
                    2,
                    "use_gpu_tree={use_gpu_tree}: rolled-back SWA tail blocks must be freed after clean GPU fence"
                );
                assert!(
                    full.pending_pool_write_arrays_for_eval().is_empty(),
                    "use_gpu_tree={use_gpu_tree}: multi-lane rollback must discard abandoned lazy Full KV writes"
                );
                assert!(
                    swa.pending_pool_write_arrays_for_eval().is_empty(),
                    "use_gpu_tree={use_gpu_tree}: multi-lane rollback must discard abandoned lazy SWA KV writes"
                );
                assert!(
                    !full.has_prefill_workspace_for_test(),
                    "use_gpu_tree={use_gpu_tree}: multi-lane rollback must clear Full prefill_workspaces"
                );
                assert!(
                    !swa.has_prefill_workspace_for_test(),
                    "use_gpu_tree={use_gpu_tree}: multi-lane rollback must clear SWA prefill_workspaces"
                );
            }

            // Peers `seq_peer1` & `seq_peer2` allocate those EXACT 2 freed Full + 2 freed SWA
            // physical tail blocks (`free_blocks == 0` proves exact physical block reuse!)
            // and populate them with clean reference KV bytes.
            let reused_blocks = {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                let mut ids = Vec::with_capacity(2);
                for peer in [seq_peer1, seq_peer2] {
                    coord.reset_scheduled_request(peer).unwrap();
                    coord.record_tokens_all(peer, &prompt_peer).unwrap();
                    let full = coord.full_adapter();
                    let swa = coord.sliding_adapter().unwrap();
                    let b_full = full.block_table_for(peer).unwrap().blocks()[0].block_id;
                    let b_swa = swa.block_table_for(peer).unwrap().blocks()[0].block_id;
                    let full_refs: Vec<(&[u8], &[u8])> = ref_full_block_bytes
                        .iter()
                        .map(|(k, v)| (k.as_slice(), v.as_slice()))
                        .collect();
                    let swa_refs: Vec<(&[u8], &[u8])> = ref_swa_block_bytes
                        .iter()
                        .map(|(k, v)| (k.as_slice(), v.as_slice()))
                        .collect();
                    full.layer_kv_pool()
                        .write_block_all_layers(b_full, &full_refs)
                        .unwrap();
                    swa.layer_kv_pool()
                        .write_block_all_layers(b_swa, &swa_refs)
                        .unwrap();
                    ids.push((b_full, b_swa));
                }
                assert_eq!(
                    coord.full_adapter().block_telemetry().unwrap().free_blocks,
                    0,
                    "peers must have reused both freed Full physical tail blocks"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .block_telemetry()
                        .unwrap()
                        .free_blocks,
                    0,
                    "peers must have reused both freed SWA physical tail blocks"
                );
                ids
            };

            // Evaluate any pending pool writes and synchronize: if any abandoned lazy write
            // survived rollback, it would clobber the reused physical blocks right here!
            {
                let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                coord.eval_pending_pool_writes_all().unwrap();
                mlx_core::array::synchronize();
                for &(b_full, b_swa) in &reused_blocks {
                    let actual_full = coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(b_full)
                        .unwrap();
                    let actual_swa = coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(b_swa)
                        .unwrap();
                    assert_eq!(
                        actual_full, ref_full_block_bytes,
                        "use_gpu_tree={use_gpu_tree}: reused Full KV block {b_full} must be bit-exact"
                    );
                    assert_eq!(
                        actual_swa, ref_swa_block_bytes,
                        "use_gpu_tree={use_gpu_tree}: reused SWA KV block {b_swa} must be bit-exact"
                    );
                }
            }

            // Release `seq_peer2` to give `seq_peer1` 1 fresh block for decode token 16,
            // then run a live 1D decode step on `seq_peer1` against its reused blocks.
            inner
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .release_request_all(seq_peer2)
                .unwrap();
            let actual_decode_logits = step_1d_decode_logits(&mut inner, seq_peer1, 5);
            let max_err = actual_decode_logits
                .iter()
                .zip(&ref_decode_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_err < 0.01,
                "use_gpu_tree={use_gpu_tree}: seq_peer1 decode logits on reused KV blocks diverged: max_err={max_err}"
            );
            let (reused_full_id, reused_swa_id) = reused_blocks[0];
            {
                let coord = &inner.paged.as_ref().unwrap().coordinator;
                assert_eq!(
                    coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(reused_full_id)
                        .unwrap(),
                    ref_full_block_bytes,
                    "use_gpu_tree={use_gpu_tree}: reused Full KV block must stay bit-exact after live decode"
                );
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(reused_swa_id)
                        .unwrap(),
                    ref_swa_block_bytes,
                    "use_gpu_tree={use_gpu_tree}: reused SWA KV block must stay bit-exact after live decode"
                );
            }
        }
    }

    #[test]
    fn multi_lane_verify_tree_rollback_quarantines_tail_blocks_on_gpu_fence_failure() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledMultiLaneTreeLaneRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            fail_next_multi_lane_verify_tree_after_layer_for_test, with_muse_gpu_tree_override,
            with_muse_verify_tree_fixed_rows, with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};

        struct FailLayerGuard;
        impl Drop for FailLayerGuard {
            fn drop(&mut self) {
                fail_next_multi_lane_verify_tree_after_layer_for_test(None);
            }
        }

        let Some((mut inner, _ref_inner)) = make_d128_tree_pair_with_top_k(5911, true, false, 16)
        else {
            return;
        };

        let seq_a1 = 1211u32;
        let seq_a2 = 1212u32;
        let prompt_a1: Vec<u32> = (0..16).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
        let prompt_a2: Vec<u32> = (0..16).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();
        let anchor_a1 = argmax_of(&seed_d128(&mut inner, seq_a1, &prompt_a1, true));
        let anchor_a2 = argmax_of(&seed_d128(&mut inner, seq_a2, &prompt_a2, true));
        let mut hist_a1 = prompt_a1.clone();
        hist_a1.push(anchor_a1);
        let mut hist_a2 = prompt_a2.clone();
        hist_a2.push(anchor_a2);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
        }

        // Pin Full & SWA down to exactly 2 free blocks (1 tail block per lane).
        {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            let bs = full.block_size() as usize;
            let mut filler_seq = 1260u32;
            loop {
                let free = full.block_telemetry().unwrap().free_blocks;
                if free <= 2 {
                    break;
                }
                let take = (free - 2).min(24);
                full.begin_request(filler_seq).unwrap();
                full.record_tokens_for(filler_seq, &vec![4u32; take as usize * bs])
                    .unwrap();
                filler_seq += 1;
            }
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 2);
        }
        pin_swa_free_blocks_down_to(&mut inner, 2, 1270);

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;
        let mut rng1 = StdRng::seed_from_u64(0x5911_0001);
        let mut rng2 = StdRng::seed_from_u64(0x5911_0002);

        // Fail mid-wave after layer 3 AND inject GPU rollback fence failure.
        let wave_res = {
            let _fail_guard = FailLayerGuard;
            fail_next_multi_lane_verify_tree_after_layer_for_test(Some(3));
            let _fail_fence = mlx_core::array::fail_native_call_at(
                "muse_multi_lane_tree_rollback",
                "simulated GPU rollback fence failure",
            );
            with_muse_verify_tree_override(Some(true), || {
                with_muse_gpu_tree_override(Some(true), || {
                    with_muse_verify_tree_fixed_rows(Some(8), || {
                        let mut reqs = vec![
                            ScheduledMultiLaneTreeLaneRequest {
                                seq_id: seq_a1,
                                anchor: anchor_a1,
                                first_position: 16,
                                max_nodes: 8,
                                max_depth: 7,
                                speculative: true,
                                token_history: &hist_a1,
                                params: &greedy_params,
                                suppressed_open_token: None,
                                stop_tokens: &[63],
                                rng: Some(&mut rng1 as &mut dyn rand::Rng),
                            },
                            ScheduledMultiLaneTreeLaneRequest {
                                seq_id: seq_a2,
                                anchor: anchor_a2,
                                first_position: 16,
                                max_nodes: 8,
                                max_depth: 7,
                                speculative: true,
                                token_history: &hist_a2,
                                params: &greedy_params,
                                suppressed_open_token: None,
                                stop_tokens: &[63],
                                rng: Some(&mut rng2 as &mut dyn rand::Rng),
                            },
                        ];
                        inner.try_verify_scheduled_multi_lane_tree(&mut reqs)
                    })
                })
            })
        };
        assert!(wave_res.is_err());

        // Lazy writes and prefill_workspaces MUST still be discarded, token counts
        // rewound, AND the 2 affected tail blocks on each group MUST be quarantined
        // rather than freed back to BlockAllocator!
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_a1).unwrap(), 16);
            assert_eq!(coord.request_token_count_all(seq_a2).unwrap(), 16);
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert!(full.pending_pool_write_arrays_for_eval().is_empty());
            assert!(swa.pending_pool_write_arrays_for_eval().is_empty());
            assert!(!full.has_prefill_workspace_for_test());
            assert!(!swa.has_prefill_workspace_for_test());
            assert!(full.is_gpu_sync_faulted_for_test());
            assert!(swa.is_gpu_sync_faulted_for_test());
            assert_eq!(
                full.quarantined_block_count_for_test(),
                2,
                "failed GPU fence must quarantine both Full tail blocks"
            );
            assert_eq!(
                swa.quarantined_block_count_for_test(),
                2,
                "failed GPU fence must quarantine both SWA tail blocks"
            );
            assert_eq!(
                full.block_telemetry().unwrap().free_blocks,
                0,
                "quarantined Full tail blocks must NOT return to free pool"
            );
            assert_eq!(
                swa.block_telemetry().unwrap().free_blocks,
                0,
                "quarantined SWA tail blocks must NOT return to free pool"
            );
        }

        // Even after releasing both failed lanes, the quarantined tail blocks stay
        // out of the allocator free list (only the 2 pre-wave blocks return).
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_request_all(seq_a1).unwrap();
            coord.release_request_all(seq_a2).unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert_eq!(full.quarantined_block_count_for_test(), 2);
            assert_eq!(swa.quarantined_block_count_for_test(), 2);
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 2);
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 2);
        }

        // A full cache purge once the GPU stream syncs cleanly reclaims the quarantine.
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_all_and_purge().unwrap();
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 0);
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .quarantined_block_count_for_test(),
                0
            );
            assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
        }
    }

    #[test]
    fn multi_lane_verify_tree_commit_swa_settle_failure_drops_full_compaction_before_peer_reuse() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::{
            ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
        };
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            with_muse_gpu_tree_override, with_muse_verify_tree_fixed_rows,
            with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};
        use std::collections::HashSet;

        if !(mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available())
        {
            return;
        }

        let Some((mut inner, mut ref_inner)) =
            make_d128_tree_pair_with_top_k(5921, true, false, 16)
        else {
            return;
        };

        let seq_a1 = 1301u32;
        let seq_a2 = 1302u32;
        let peer_seqs = [1303u32, 1304, 1305, 1306];
        // `anchor_pos = 46` (block_size = 16, sliding_window = 32):
        // - At pre-Step-1 anchor 46: `(46 - 32) / 16 = 0` -> zero prunable SWA blocks,
        //   so the pre-Step-1 zero-sync SWA prune does NOT fire.
        // - After Step 1 non-contiguous commit `[0, 2, 3, 4]` (`keep = 4`, `committed = 50`):
        //   `(50 - 32) / 16 = 1` -> Step 3 MUST call `settle_sliding_kv_only`, AFTER
        //   Step 1 has queued cross-block (`48 -> 47`) and intra-block (`49 -> 48`,
        //   `50 -> 49`) lazy KV compaction writes on BOTH Full INT8 and SWA BF16!
        let prompt_a1: Vec<u32> = (0..46).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
        let prompt_a2: Vec<u32> = (0..46).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();
        // 32 tokens = 2 full blocks (<= sliding_window = 32, so zero SWA pruning on ref).
        let prompt_peer: Vec<u32> = (0..32).map(|i| ((i * 11 + 9) % 58) as u32 + 1).collect();

        // Clean reference 2-block KV bytes + follow-up decode logits for `peer_seqs[0]`.
        let _ = seed_d128(&mut ref_inner, peer_seqs[0], &prompt_peer, false);
        let (ref_full_blocks, ref_swa_blocks) = {
            let coord = &mut ref_inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let full_ids: Vec<u32> = full
                .block_table_for(peer_seqs[0])
                .unwrap()
                .blocks()
                .iter()
                .map(|b| b.block_id)
                .collect();
            let swa_ids: Vec<u32> = swa
                .block_table_for(peer_seqs[0])
                .unwrap()
                .blocks()
                .iter()
                .map(|b| b.block_id)
                .collect();
            assert_eq!(full_ids.len(), 2);
            assert_eq!(swa_ids.len(), 2);
            let full_bytes: Vec<_> = full_ids
                .iter()
                .map(|&id| full.layer_kv_pool().read_block_all_layers(id).unwrap())
                .collect();
            let swa_bytes: Vec<_> = swa_ids
                .iter()
                .map(|&id| swa.layer_kv_pool().read_block_all_layers(id).unwrap())
                .collect();
            (full_bytes, swa_bytes)
        };
        let ref_decode_logits = step_1d_decode_logits(&mut ref_inner, peer_seqs[0], 5);

        let anchor_a1 = argmax_of(&seed_d128(&mut inner, seq_a1, &prompt_a1, true));
        let anchor_a2 = argmax_of(&seed_d128(&mut inner, seq_a2, &prompt_a2, true));
        let mut hist_a1 = prompt_a1.clone();
        hist_a1.push(anchor_a1);
        let mut hist_a2 = prompt_a2.clone();
        hist_a2.push(anchor_a2);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
        }

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;
        let mut rng1 = StdRng::seed_from_u64(0x5921_0001);
        let mut rng2 = StdRng::seed_from_u64(0x5921_0002);

        // Open a 2-lane VerifyTree wave (`tree_len = 8` per lane -> 4 blocks per lane).
        let wave_out = with_muse_verify_tree_override(Some(true), || {
            with_muse_gpu_tree_override(Some(true), || {
                with_muse_verify_tree_fixed_rows(Some(8), || {
                    let mut reqs = vec![
                        ScheduledMultiLaneTreeLaneRequest {
                            seq_id: seq_a1,
                            anchor: anchor_a1,
                            first_position: 46,
                            max_nodes: 8,
                            max_depth: 7,
                            speculative: true,
                            token_history: &hist_a1,
                            params: &greedy_params,
                            suppressed_open_token: None,
                            stop_tokens: &[63],
                            rng: Some(&mut rng1 as &mut dyn rand::Rng),
                        },
                        ScheduledMultiLaneTreeLaneRequest {
                            seq_id: seq_a2,
                            anchor: anchor_a2,
                            first_position: 46,
                            max_nodes: 8,
                            max_depth: 7,
                            speculative: true,
                            token_history: &hist_a2,
                            params: &greedy_params,
                            suppressed_open_token: None,
                            stop_tokens: &[63],
                            rng: Some(&mut rng2 as &mut dyn rand::Rng),
                        },
                    ];
                    inner
                        .try_verify_scheduled_multi_lane_tree(&mut reqs)
                        .unwrap()
                })
            })
        })
        .expect("2-lane VerifyTree wave must run");
        assert_eq!(wave_out.len(), 2);
        assert!(wave_out[0].is_ok());
        assert!(wave_out[1].is_ok());

        // Pin BOTH Full and SWA down to 0 free blocks so:
        // 1. `!swa_has_free_headroom(needed_headroom)` triggers Step 3 `settle_sliding_kv_only`,
        // 2. After releasing `seq_a1` and `seq_a2`, ONLY their 8 physical blocks (including
        //    all 4 compaction-targeted Full & SWA blocks `[2, 3]`) are free for peers!
        {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            let bs = full.block_size() as usize;
            let mut filler_seq = 1380u32;
            loop {
                let free = full.block_telemetry().unwrap().free_blocks;
                if free == 0 {
                    break;
                }
                let take = free.min(24);
                full.begin_request(filler_seq).unwrap();
                full.record_tokens_for(filler_seq, &vec![4u32; take as usize * bs])
                    .unwrap();
                filler_seq += 1;
            }
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 0);
        }
        pin_swa_free_blocks_down_to(&mut inner, 0, 1370);

        let (touched_full_ids, touched_swa_ids): (HashSet<u32>, HashSet<u32>) = {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let mut full_set = HashSet::new();
            let mut swa_set = HashSet::new();
            for seq in [seq_a1, seq_a2] {
                let f_blocks = full.block_table_for(seq).unwrap().blocks();
                let s_blocks = swa.block_table_for(seq).unwrap().blocks();
                assert_eq!(f_blocks.len(), 4);
                assert_eq!(s_blocks.len(), 4);
                full_set.insert(f_blocks[2].block_id);
                full_set.insert(f_blocks[3].block_id);
                swa_set.insert(s_blocks[2].block_id);
                swa_set.insert(s_blocks[3].block_id);
            }
            assert_eq!(full_set.len(), 4);
            assert_eq!(swa_set.len(), 4);
            (full_set, swa_set)
        };

        // Commit non-contiguous `[0, 2, 3, 4]` on both lanes while injecting an SWA
        // settle failure in Step 3 right AFTER Step 1 queued Full + SWA KV compaction!
        let keep_nodes = [0usize, 2, 3, 4];
        let emitted = [1u32, 2, 3, 4];
        let commits = [
            ScheduledMultiLaneTreeCommit {
                seq_id: seq_a1,
                keep_nodes: &keep_nodes,
                is_contiguous_prefix: false,
                emitted_tokens: &emitted,
            },
            ScheduledMultiLaneTreeCommit {
                seq_id: seq_a2,
                keep_nodes: &keep_nodes,
                is_contiguous_prefix: false,
                emitted_tokens: &emitted,
            },
        ];
        let commit_err = {
            let _fail_swa_settle = mlx_core::array::fail_native_call_at(
                "eval_pending_pool_writes",
                "simulated SWA settle failure",
            );
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .expect_err("expected injected Step 3 SWA settle failure")
        };
        assert!(
            commit_err.reason.contains("simulated SWA settle failure"),
            "expected injected SWA settle error, got: {}",
            commit_err.reason
        );

        // Unified commit-abort cleanup MUST have dropped ALL abandoned Full + SWA
        // compaction writes, cleared prefill_workspaces, invalidated draft states,
        // rewound tokens to 46, and released both newly allocated tail blocks!
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_a1).unwrap(), 46);
            assert_eq!(coord.request_token_count_all(seq_a2).unwrap(), 46);
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert!(
                full.pending_pool_write_arrays_for_eval().is_empty(),
                "Step 3 SWA settle failure MUST drop abandoned Full compaction lazy writes"
            );
            assert!(
                swa.pending_pool_write_arrays_for_eval().is_empty(),
                "Step 3 SWA settle failure MUST drop abandoned SWA compaction lazy writes"
            );
            assert!(!full.has_prefill_workspace_for_test());
            assert!(!swa.has_prefill_workspace_for_test());
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 2);
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 2);
        }
        assert!(!inner.has_scheduled_dflash_state(seq_a1));
        assert!(!inner.has_scheduled_dflash_state(seq_a2));

        // Release both failed lanes (scheduler teardown) -> all 8 blocks return.
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_request_all(seq_a1).unwrap();
            coord.release_request_all(seq_a2).unwrap();
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                8
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                8
            );
        }

        // Allocate 4 peers (2 blocks each = 8 blocks total -> `free_blocks == 0`),
        // proving peers reuse EVERY SINGLE physical page targeted by Step 1 compaction!
        let peer_blocks: Vec<(Vec<u32>, Vec<u32>)> = {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            let mut allocated_full = HashSet::new();
            let mut allocated_swa = HashSet::new();
            let mut per_peer = Vec::with_capacity(peer_seqs.len());
            for &peer in &peer_seqs {
                coord.reset_scheduled_request(peer).unwrap();
                coord.record_tokens_all(peer, &prompt_peer).unwrap();
                let full = coord.full_adapter();
                let swa = coord.sliding_adapter().unwrap();
                let f_ids: Vec<u32> = full
                    .block_table_for(peer)
                    .unwrap()
                    .blocks()
                    .iter()
                    .map(|b| b.block_id)
                    .collect();
                let s_ids: Vec<u32> = swa
                    .block_table_for(peer)
                    .unwrap()
                    .blocks()
                    .iter()
                    .map(|b| b.block_id)
                    .collect();
                for (slot_idx, &b_full) in f_ids.iter().enumerate() {
                    let refs: Vec<(&[u8], &[u8])> = ref_full_blocks[slot_idx]
                        .iter()
                        .map(|(k, v)| (k.as_slice(), v.as_slice()))
                        .collect();
                    full.layer_kv_pool()
                        .write_block_all_layers(b_full, &refs)
                        .unwrap();
                    allocated_full.insert(b_full);
                }
                for (slot_idx, &b_swa) in s_ids.iter().enumerate() {
                    let refs: Vec<(&[u8], &[u8])> = ref_swa_blocks[slot_idx]
                        .iter()
                        .map(|(k, v)| (k.as_slice(), v.as_slice()))
                        .collect();
                    swa.layer_kv_pool()
                        .write_block_all_layers(b_swa, &refs)
                        .unwrap();
                    allocated_swa.insert(b_swa);
                }
                per_peer.push((f_ids, s_ids));
            }
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                0
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0
            );
            assert!(
                touched_full_ids.is_subset(&allocated_full),
                "peers must reuse all 4 compaction-targeted Full physical blocks"
            );
            assert!(
                touched_swa_ids.is_subset(&allocated_swa),
                "peers must reuse all 4 compaction-targeted SWA physical blocks"
            );
            per_peer
        };

        // Evaluate pending pool writes & synchronize: any surviving lazy Full/SWA
        // compaction graph would clobber the reused peer physical blocks right here!
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
            for (f_ids, s_ids) in &peer_blocks {
                for (slot_idx, &b_full) in f_ids.iter().enumerate() {
                    let actual = coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(b_full)
                        .unwrap();
                    assert_eq!(
                        actual, ref_full_blocks[slot_idx],
                        "reused Full KV block {b_full} must be bit-exact after Step 3 abort"
                    );
                }
                for (slot_idx, &b_swa) in s_ids.iter().enumerate() {
                    let actual = coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(b_swa)
                        .unwrap();
                    assert_eq!(
                        actual, ref_swa_blocks[slot_idx],
                        "reused SWA KV block {b_swa} must be bit-exact after Step 3 abort"
                    );
                }
            }
        }

        // Release `peer_seqs[3]` so `peer_seqs[0]` has a fresh block for token 32,
        // then verify live 1D decode logit parity and bit-exact KV persistence!
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .release_request_all(peer_seqs[3])
            .unwrap();
        let actual_decode_logits = step_1d_decode_logits(&mut inner, peer_seqs[0], 5);
        let max_err = actual_decode_logits
            .iter()
            .zip(&ref_decode_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 0.01,
            "peer decode logits on reused KV blocks diverged after Step 3 abort: max_err={max_err}"
        );
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let (f_ids, s_ids) = &peer_blocks[0];
            for (slot_idx, &b_full) in f_ids.iter().enumerate() {
                assert_eq!(
                    coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(b_full)
                        .unwrap(),
                    ref_full_blocks[slot_idx],
                    "reused Full KV block {b_full} must remain bit-exact after live decode"
                );
            }
            for (slot_idx, &b_swa) in s_ids.iter().enumerate() {
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(b_swa)
                        .unwrap(),
                    ref_swa_blocks[slot_idx],
                    "reused SWA KV block {b_swa} must remain bit-exact after live decode"
                );
            }
        }
    }

    #[test]
    fn multi_lane_verify_tree_rollback_quarantines_anchor_lookahead_and_tail_blocks_on_gpu_fence_failure()
     {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledMultiLaneTreeLaneRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            fail_next_multi_lane_verify_tree_after_layer_for_test,
            take_muse_multi_lane_early_submit_count, with_muse_gpu_tree_override,
            with_muse_verify_tree_fixed_rows, with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};

        if !(mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available())
        {
            return;
        }

        struct FailLayerGuard;
        impl Drop for FailLayerGuard {
            fn drop(&mut self) {
                fail_next_multi_lane_verify_tree_after_layer_for_test(None);
            }
        }

        // 20-layer fixture (`n_layers = 20 > 16`) triggers REAL production layer-8
        // early submission (`muse_multi_lane_verify_tree_early_submit`) across BOTH
        // Full (layers 3, 7) and SWA (layers 0,1,2,4,5,6) KV pools before layer 10 fails!
        let Some((mut inner, _ref_inner)) =
            make_d128_tree_pair_with_layers(5912, true, false, 16, 20)
        else {
            return;
        };

        let seq_a1 = 1311u32;
        let seq_a2 = 1312u32;
        let seq_peer = 1313u32;
        let seq_peer_oom = 1314u32;
        // Unaligned anchor (`28 = 1 * 16 + 12`, `anchor_pos % 16 == 12 != 0`):
        // - block 0 (`0..16`): untouched full prefix block (MUST free on release)
        // - block 1 (`16..28`): partially filled anchor block (MUST quarantine!)
        // - block 2 (`32..48`):
        //   * on `seq_a1`: newly allocated tail block (`>= prior_blocks`, MUST quarantine!)
        //   * on `seq_a2`: pre-reserved lookahead block (`< prior_blocks`, MUST quarantine!)
        let prompt_a1: Vec<u32> = (0..28).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
        let prompt_a2: Vec<u32> = (0..28).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();
        let anchor_a1 = argmax_of(&seed_d128(&mut inner, seq_a1, &prompt_a1, true));
        let anchor_a2 = argmax_of(&seed_d128(&mut inner, seq_a2, &prompt_a2, true));
        let mut hist_a1 = prompt_a1.clone();
        hist_a1.push(anchor_a1);
        let mut hist_a2 = prompt_a2.clone();
        hist_a2.push(anchor_a2);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
            // Pre-reserve 8 lookahead rows on `seq_a2` (`28 + 8 = 36 -> 3` blocks) so
            // block 2 is already in `seq_a2`'s block table at index `< prior_blocks`!
            assert_eq!(coord.reserve_rows_all(seq_a2, 8).unwrap(), 2);
        }

        // Capture pre-wave physical block IDs for both lanes.
        let (
            a1_prefix_full,
            a1_anchor_full,
            a2_prefix_full,
            a2_anchor_full,
            a2_lookahead_full,
            a1_prefix_swa,
            a1_anchor_swa,
            a2_prefix_swa,
            a2_anchor_swa,
            a2_lookahead_swa,
        ) = {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let a1_f = full.block_table_for(seq_a1).unwrap().blocks();
            let a2_f = full.block_table_for(seq_a2).unwrap().blocks();
            let a1_s = swa.block_table_for(seq_a1).unwrap().blocks();
            let a2_s = swa.block_table_for(seq_a2).unwrap().blocks();
            assert_eq!(a1_f.len(), 2);
            assert_eq!(a2_f.len(), 3);
            assert_eq!(a1_s.len(), 2);
            assert_eq!(a2_s.len(), 3);
            (
                a1_f[0].block_id,
                a1_f[1].block_id,
                a2_f[0].block_id,
                a2_f[1].block_id,
                a2_f[2].block_id,
                a1_s[0].block_id,
                a1_s[1].block_id,
                a2_s[0].block_id,
                a2_s[1].block_id,
                a2_s[2].block_id,
            )
        };

        // Pin Full & SWA down to EXACTLY 1 free block (the single newly allocated tail
        // block `seq_a1` needs for `28 + 8 = 36`; `seq_a2` already has its lookahead block).
        {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            let bs = full.block_size() as usize;
            let mut filler_seq = 1360u32;
            loop {
                let free = full.block_telemetry().unwrap().free_blocks;
                if free <= 1 {
                    break;
                }
                let take = (free - 1).min(24);
                full.begin_request(filler_seq).unwrap();
                full.record_tokens_for(filler_seq, &vec![4u32; take as usize * bs])
                    .unwrap();
                filler_seq += 1;
            }
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 1);
        }
        pin_swa_free_blocks_down_to(&mut inner, 1, 1390);

        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;
        let mut rng1 = StdRng::seed_from_u64(0x5912_0001);
        let mut rng2 = StdRng::seed_from_u64(0x5912_0002);

        let _ = take_muse_multi_lane_early_submit_count();
        let wave_res = {
            let _fail_guard = FailLayerGuard;
            fail_next_multi_lane_verify_tree_after_layer_for_test(Some(10));
            let _fail_fence = mlx_core::array::fail_native_call_at(
                "muse_multi_lane_tree_rollback",
                "simulated GPU rollback fence failure",
            );
            with_muse_verify_tree_override(Some(true), || {
                with_muse_gpu_tree_override(Some(true), || {
                    with_muse_verify_tree_fixed_rows(Some(8), || {
                        let mut reqs = vec![
                            ScheduledMultiLaneTreeLaneRequest {
                                seq_id: seq_a1,
                                anchor: anchor_a1,
                                first_position: 28,
                                max_nodes: 8,
                                max_depth: 7,
                                speculative: true,
                                token_history: &hist_a1,
                                params: &greedy_params,
                                suppressed_open_token: None,
                                stop_tokens: &[63],
                                rng: Some(&mut rng1 as &mut dyn rand::Rng),
                            },
                            ScheduledMultiLaneTreeLaneRequest {
                                seq_id: seq_a2,
                                anchor: anchor_a2,
                                first_position: 28,
                                max_nodes: 8,
                                max_depth: 7,
                                speculative: true,
                                token_history: &hist_a2,
                                params: &greedy_params,
                                suppressed_open_token: None,
                                stop_tokens: &[63],
                                rng: Some(&mut rng2 as &mut dyn rand::Rng),
                            },
                        ];
                        inner.try_verify_scheduled_multi_lane_tree(&mut reqs)
                    })
                })
            })
        };
        assert!(wave_res.is_err());
        assert_eq!(
            take_muse_multi_lane_early_submit_count(),
            1,
            "20-layer fixture must execute real layer-8 early submission before layer-10 failure"
        );

        let (q_full, q_swa) = {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_a1).unwrap(), 28);
            assert_eq!(coord.request_token_count_all(seq_a2).unwrap(), 28);
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert_eq!(full.block_table_for(seq_a1).unwrap().num_blocks(), 2);
            assert_eq!(full.block_table_for(seq_a2).unwrap().num_blocks(), 3);
            assert_eq!(swa.block_table_for(seq_a1).unwrap().num_blocks(), 2);
            assert_eq!(swa.block_table_for(seq_a2).unwrap().num_blocks(), 3);
            assert!(full.is_gpu_sync_faulted_for_test());
            assert!(swa.is_gpu_sync_faulted_for_test());
            assert_eq!(
                full.quarantined_block_count_for_test(),
                4,
                "failed fence must quarantine both partial anchors, pre-reserved lookahead, and tail block on Full"
            );
            assert_eq!(
                swa.quarantined_block_count_for_test(),
                4,
                "failed fence must quarantine both partial anchors, pre-reserved lookahead, and tail block on SWA"
            );
            let q_full = full.quarantined_block_ids_for_test();
            let q_swa = swa.quarantined_block_ids_for_test();
            assert_eq!(q_full.len(), 4);
            assert_eq!(q_swa.len(), 4);
            for id in [a1_anchor_full, a2_anchor_full, a2_lookahead_full] {
                assert!(q_full.contains(&id), "Full quarantine missed block {id}");
            }
            for id in [a1_prefix_full, a2_prefix_full] {
                assert!(
                    !q_full.contains(&id),
                    "untouched Full prefix block {id} must not be quarantined"
                );
            }
            for id in [a1_anchor_swa, a2_anchor_swa, a2_lookahead_swa] {
                assert!(q_swa.contains(&id), "SWA quarantine missed block {id}");
            }
            for id in [a1_prefix_swa, a2_prefix_swa] {
                assert!(
                    !q_swa.contains(&id),
                    "untouched SWA prefix block {id} must not be quarantined"
                );
            }
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 0);
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 0);
            (q_full, q_swa)
        };

        // Request teardown (`release_request_all`) MUST keep ALL 4 anchor/lookahead/tail
        // block IDs out of `BlockAllocator`'s free list (only the 2 untouched prefix blocks
        // return!) and any new peer MUST receive strictly disjoint physical `block_id`s!
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_request_all(seq_a1).unwrap();
            coord.release_request_all(seq_a2).unwrap();
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 4);
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .quarantined_block_count_for_test(),
                4
            );
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                2,
                "release_request_all must return ONLY the 2 untouched Full prefix blocks"
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                2,
                "release_request_all must return ONLY the 2 untouched SWA prefix blocks"
            );

            coord.reset_scheduled_request(seq_peer).unwrap();
            coord.record_tokens_all(seq_peer, &[7u32; 32]).unwrap();
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                0
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0
            );
            for block in coord
                .full_adapter()
                .block_table_for(seq_peer)
                .unwrap()
                .blocks()
            {
                assert!(
                    !q_full.contains(&block.block_id),
                    "new peer allocated quarantined Full block_id {}",
                    block.block_id
                );
            }
            for block in coord
                .sliding_adapter()
                .unwrap()
                .block_table_for(seq_peer)
                .unwrap()
                .blocks()
            {
                assert!(
                    !q_swa.contains(&block.block_id),
                    "new peer allocated quarantined SWA block_id {}",
                    block.block_id
                );
            }
            // No quarantined block may be handed out to another peer.
            coord.reset_scheduled_request(seq_peer_oom).unwrap();
            assert!(
                coord.record_tokens_all(seq_peer_oom, &[9u32; 16]).is_err(),
                "quarantined anchor/lookahead/tail blocks must remain unallocatable"
            );
        }

        // Once the GPU stream fence succeeds, `release_all_and_purge()` cleanly reclaims
        // every quarantined block with zero refcount leak and zero double-free!
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_all_and_purge().unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert_eq!(full.quarantined_block_count_for_test(), 0);
            assert!(full.quarantined_block_ids_for_test().is_empty());
            assert_eq!(swa.quarantined_block_count_for_test(), 0);
            assert!(swa.quarantined_block_ids_for_test().is_empty());
            assert!(!full.is_gpu_sync_faulted_for_test());
            assert!(!swa.is_gpu_sync_faulted_for_test());
            assert_eq!(
                full.block_telemetry().unwrap().free_blocks,
                64,
                "release_all_and_purge must reclaim all 64 Full blocks cleanly"
            );
            assert_eq!(
                swa.block_telemetry().unwrap().free_blocks,
                63,
                "release_all_and_purge must reclaim all 63 non-null SWA blocks cleanly"
            );
        }
    }

    #[test]
    fn solo_verify_tree_commit_submit_and_fallback_failure_rolls_back_before_peer_reuse() {
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            with_muse_verify_tree_fixed_rows, with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};
        use std::collections::HashSet;

        if !(mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available())
        {
            return;
        }

        let Some((mut inner, mut ref_inner)) =
            make_d128_tree_pair_with_top_k(5931, true, false, 16)
        else {
            return;
        };

        let seq_a = 1401u32;
        let seq_peer = 1402u32;
        // `anchor_pos = 14` (`block_size = 16`, `sliding_window = 32`):
        // - Pre-wave `seq_a` owns 1 block (`block 0`: tokens `0..14`).
        // - An 8-row VerifyTree allocates 1 new tail block (`block 1`: tokens `16..22`).
        // - Non-contiguous commit `[0, 2, 3, ...]` copies `16 -> 15` (cross-block:
        //   block 1 -> block 0) and intra-block slots on BOTH Full INT8 & SWA BF16!
        // - Committed length `<= 18 <= sliding_window (32)` so Step 3 skips SWA-only
        //   sync and BOTH Full INT8 and SWA BF16 reach Step 4 with lazy compaction writes.
        let prompt_a: Vec<u32> = (0..14).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
        let prompt_peer: Vec<u32> = (0..32).map(|i| ((i * 11 + 7) % 58) as u32 + 1).collect();

        // Build clean reference 2-block KV bytes + follow-up decode logits for `seq_peer`.
        let _ = seed_d128(&mut ref_inner, seq_peer, &prompt_peer, false);
        let (ref_full_blocks, ref_swa_blocks) = {
            let coord = &mut ref_inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let f_ids: Vec<u32> = full
                .block_table_for(seq_peer)
                .unwrap()
                .blocks()
                .iter()
                .map(|b| b.block_id)
                .collect();
            let s_ids: Vec<u32> = swa
                .block_table_for(seq_peer)
                .unwrap()
                .blocks()
                .iter()
                .map(|b| b.block_id)
                .collect();
            assert_eq!(f_ids.len(), 2);
            assert_eq!(s_ids.len(), 2);
            let f_bytes: Vec<_> = f_ids
                .iter()
                .map(|&id| full.layer_kv_pool().read_block_all_layers(id).unwrap())
                .collect();
            let s_bytes: Vec<_> = s_ids
                .iter()
                .map(|&id| swa.layer_kv_pool().read_block_all_layers(id).unwrap())
                .collect();
            (f_bytes, s_bytes)
        };
        let ref_decode_logits = step_1d_decode_logits(&mut ref_inner, seq_peer, 5);

        // --- Subcase A: Sampled CB A/B path — CB B + KV fallback both fail (clean fence) ---
        let anchor_a = argmax_of(&seed_d128(&mut inner, seq_a, &prompt_a, true));
        let mut hist_a = prompt_a.clone();
        hist_a.push(anchor_a);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
        }

        let mut sampled_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.8),
            ..Default::default()
        });
        sampled_params.mtp_depth = 8;
        let mut rng_a = StdRng::seed_from_u64(0x5931_0001);

        let verify_res = with_muse_verify_tree_override(Some(true), || {
            with_muse_verify_tree_fixed_rows(Some(8), || {
                inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: seq_a,
                        anchor: anchor_a,
                        first_position: 14,
                        max_nodes: 8,
                        max_depth: 7,
                        token_history: &hist_a,
                        params: &sampled_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng_a,
                    })
                    .unwrap()
            })
        })
        .expect("sampled solo VerifyTree must run");
        assert!(
            inner.has_open_solo_tree_for_test(seq_a),
            "open_solo_tree must be present before commit"
        );
        let tree_nodes = verify_res.tree.tree_nodes;
        assert!(
            tree_nodes >= 4,
            "expected sampled solo tree with >= 4 nodes, got {tree_nodes}"
        );
        let keep_nodes: Vec<usize> = std::iter::once(0).chain(2..tree_nodes.min(5)).collect();
        let emitted: Vec<u32> = (1..=keep_nodes.len() as u32).collect();

        // Pin Full & SWA down to 0 free blocks so releasing `seq_a` exposes ONLY
        // `seq_a`'s 2 compaction-touched blocks for exact physical reuse by `seq_peer`.
        let full_filler_last = {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            let bs = full.block_size() as usize;
            let mut filler_seq = 1460u32;
            loop {
                let free = full.block_telemetry().unwrap().free_blocks;
                if free == 0 {
                    break;
                }
                let take = free.min(24);
                full.begin_request(filler_seq).unwrap();
                full.record_tokens_for(filler_seq, &vec![4u32; take as usize * bs])
                    .unwrap();
                filler_seq += 1;
            }
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 0);
            filler_seq - 1
        };
        pin_swa_free_blocks_down_to(&mut inner, 0, 1470);

        let (touched_full_ids, touched_swa_ids): (HashSet<u32>, HashSet<u32>) = {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            let f_blocks = coord
                .full_adapter()
                .block_table_for(seq_a)
                .unwrap()
                .blocks();
            let s_blocks = coord
                .sliding_adapter()
                .unwrap()
                .block_table_for(seq_a)
                .unwrap()
                .blocks();
            assert_eq!(f_blocks.len(), 2);
            assert_eq!(s_blocks.len(), 2);
            (
                f_blocks.iter().map(|b| b.block_id).collect(),
                s_blocks.iter().map(|b| b.block_id).collect(),
            )
        };

        let commit_err = {
            let _fail_both = mlx_core::array::fail_native_calls_at(&[
                (
                    "muse_solo_tree_commit_kv_window",
                    "simulated solo sampled CB B failure",
                ),
                (
                    "muse_scheduled_solo_tree_kv_fallback",
                    "simulated solo KV fallback failure",
                ),
            ]);
            with_muse_verify_tree_override(Some(true), || {
                inner
                    .commit_scheduled_solo_verify_tree_with_continue(
                        seq_a,
                        &keep_nodes,
                        false,
                        &emitted,
                        true,
                    )
                    .expect_err("expected terminal solo KV fallback failure")
            })
        };
        assert!(
            commit_err
                .reason
                .contains("simulated solo KV fallback failure"),
            "unexpected error: {}",
            commit_err.reason
        );

        assert!(
            !inner.has_open_solo_tree_for_test(seq_a),
            "open_solo_tree must be consumed on terminal commit failure"
        );
        assert!(
            !inner.has_scheduled_dflash_state(seq_a),
            "draft state must be cleared on terminal solo commit failure"
        );
        assert_eq!(inner.prefetched_tree_lattice_key(seq_a), None);
        assert_eq!(inner.draft_window_bounds_for_test(seq_a), None);
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_a).unwrap(), 14);
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert!(
                full.pending_pool_write_arrays_for_eval().is_empty(),
                "terminal solo commit failure must drop abandoned Full compaction writes"
            );
            assert!(
                swa.pending_pool_write_arrays_for_eval().is_empty(),
                "terminal solo commit failure must drop abandoned SWA compaction writes"
            );
            assert!(!full.has_prefill_workspace_for_test());
            assert!(!swa.has_prefill_workspace_for_test());
            assert_eq!(full.block_table_for(seq_a).unwrap().num_blocks(), 1);
            assert_eq!(swa.block_table_for(seq_a).unwrap().num_blocks(), 1);
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 1);
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 1);
        }

        // Release `seq_a` -> ONLY its 2 compaction-touched blocks are free; `seq_peer`
        // MUST allocate both exact physical pages and keep reference KV bit-exact!
        let (peer_full_ids, peer_swa_ids) = {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_request_all(seq_a).unwrap();
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                2
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                2
            );
            coord.reset_scheduled_request(seq_peer).unwrap();
            coord.record_tokens_all(seq_peer, &prompt_peer).unwrap();
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            let f_ids: Vec<u32> = full
                .block_table_for(seq_peer)
                .unwrap()
                .blocks()
                .iter()
                .map(|b| b.block_id)
                .collect();
            let s_ids: Vec<u32> = swa
                .block_table_for(seq_peer)
                .unwrap()
                .blocks()
                .iter()
                .map(|b| b.block_id)
                .collect();
            let f_set: HashSet<u32> = f_ids.iter().copied().collect();
            let s_set: HashSet<u32> = s_ids.iter().copied().collect();
            assert_eq!(
                f_set, touched_full_ids,
                "peer must reuse both compaction-touched Full physical blocks"
            );
            assert_eq!(
                s_set, touched_swa_ids,
                "peer must reuse both compaction-touched SWA physical blocks"
            );
            for (slot_idx, &b_full) in f_ids.iter().enumerate() {
                let refs: Vec<(&[u8], &[u8])> = ref_full_blocks[slot_idx]
                    .iter()
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect();
                full.layer_kv_pool()
                    .write_block_all_layers(b_full, &refs)
                    .unwrap();
            }
            for (slot_idx, &b_swa) in s_ids.iter().enumerate() {
                let refs: Vec<(&[u8], &[u8])> = ref_swa_blocks[slot_idx]
                    .iter()
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect();
                swa.layer_kv_pool()
                    .write_block_all_layers(b_swa, &refs)
                    .unwrap();
            }
            (f_ids, s_ids)
        };

        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
            for (slot_idx, &b_full) in peer_full_ids.iter().enumerate() {
                assert_eq!(
                    coord
                        .full_adapter()
                        .layer_kv_pool()
                        .read_block_all_layers(b_full)
                        .unwrap(),
                    ref_full_blocks[slot_idx],
                    "reused Full KV block {b_full} must be bit-exact (zero stale compaction replay)"
                );
            }
            for (slot_idx, &b_swa) in peer_swa_ids.iter().enumerate() {
                assert_eq!(
                    coord
                        .sliding_adapter()
                        .unwrap()
                        .layer_kv_pool()
                        .read_block_all_layers(b_swa)
                        .unwrap(),
                    ref_swa_blocks[slot_idx],
                    "reused SWA KV block {b_swa} must be bit-exact (zero stale compaction replay)"
                );
            }
            // Free filler blocks so `seq_peer` has room for decode token 32.
            coord
                .full_adapter_mut()
                .release_request_for(full_filler_last)
                .unwrap();
            coord
                .sliding_adapter_mut()
                .unwrap()
                .release_request_for(1470)
                .unwrap();
        }
        let actual_decode_logits = step_1d_decode_logits(&mut inner, seq_peer, 5);
        let max_err = actual_decode_logits
            .iter()
            .zip(&ref_decode_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 0.01,
            "peer decode logits on reused KV blocks diverged after solo CB B rollback: max_err={max_err}"
        );

        // --- Subcase B: Sampled CB A + KV fallback + rollback fence ALL fail -> quarantine ---
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_all_and_purge().unwrap();
        }
        let seq_b = 1403u32;
        let anchor_b = argmax_of(&seed_d128(&mut inner, seq_b, &prompt_a, true));
        let mut hist_b = prompt_a.clone();
        hist_b.push(anchor_b);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
        }
        let mut rng_b = StdRng::seed_from_u64(0x5931_0002);
        let verify_b = with_muse_verify_tree_override(Some(true), || {
            with_muse_verify_tree_fixed_rows(Some(8), || {
                inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: seq_b,
                        anchor: anchor_b,
                        first_position: 14,
                        max_nodes: 8,
                        max_depth: 7,
                        token_history: &hist_b,
                        params: &sampled_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng_b,
                    })
                    .unwrap()
            })
        })
        .expect("sampled solo VerifyTree B must run");
        let keep_b: Vec<usize> = std::iter::once(0)
            .chain(2..verify_b.tree.tree_nodes.min(5))
            .collect();
        let emit_b: Vec<u32> = (1..=keep_b.len() as u32).collect();
        let (b_full_ids, b_swa_ids): (HashSet<u32>, HashSet<u32>) = {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            (
                coord
                    .full_adapter()
                    .block_table_for(seq_b)
                    .unwrap()
                    .blocks()
                    .iter()
                    .map(|b| b.block_id)
                    .collect(),
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(seq_b)
                    .unwrap()
                    .blocks()
                    .iter()
                    .map(|b| b.block_id)
                    .collect(),
            )
        };
        assert_eq!(b_full_ids.len(), 2);
        assert_eq!(b_swa_ids.len(), 2);

        let commit_b_err = {
            let _fail_all = mlx_core::array::fail_native_calls_at(&[
                (
                    "muse_solo_tree_commit_draft_ahead",
                    "simulated solo sampled CB A failure",
                ),
                (
                    "muse_scheduled_solo_tree_kv_fallback",
                    "simulated solo CB A KV fallback failure",
                ),
                (
                    "muse_solo_tree_commit_rollback",
                    "simulated solo commit rollback fence failure",
                ),
            ]);
            with_muse_verify_tree_override(Some(true), || {
                inner
                    .commit_scheduled_solo_verify_tree_with_continue(
                        seq_b, &keep_b, false, &emit_b, true,
                    )
                    .expect_err("expected terminal CB A KV fallback failure")
            })
        };
        assert!(
            commit_b_err
                .reason
                .contains("simulated solo CB A KV fallback failure"),
            "unexpected error: {}",
            commit_b_err.reason
        );
        assert!(!inner.has_open_solo_tree_for_test(seq_b));
        assert!(!inner.has_scheduled_dflash_state(seq_b));
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_b).unwrap(), 14);
            let full = coord.full_adapter();
            let swa = coord.sliding_adapter().unwrap();
            assert!(full.pending_pool_write_arrays_for_eval().is_empty());
            assert!(swa.pending_pool_write_arrays_for_eval().is_empty());
            assert!(full.is_gpu_sync_faulted_for_test());
            assert!(swa.is_gpu_sync_faulted_for_test());
            assert_eq!(
                full.quarantined_block_ids_for_test(),
                b_full_ids,
                "failed commit rollback fence must quarantine both partial anchor and detached tail on Full"
            );
            assert_eq!(
                swa.quarantined_block_ids_for_test(),
                b_swa_ids,
                "failed commit rollback fence must quarantine both partial anchor and detached tail on SWA"
            );
            coord.release_request_all(seq_b).unwrap();
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                62,
                "quarantined Full blocks must remain pinned out of free list after release_request_all"
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                61,
                "quarantined SWA blocks must remain pinned out of free list after release_request_all"
            );
            coord.release_all_and_purge().unwrap();
        }

        // --- Subcase C: Single-CB merged path (greedy) primary + KV fallback both fail ---
        let seq_c = 1404u32;
        let anchor_c = argmax_of(&seed_d128(&mut inner, seq_c, &prompt_a, true));
        let mut hist_c = prompt_a.clone();
        hist_c.push(anchor_c);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.eval_pending_pool_writes_all().unwrap();
            mlx_core::array::synchronize();
        }
        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;
        let mut rng_c = StdRng::seed_from_u64(0x5931_0003);
        let verify_c = with_muse_verify_tree_override(Some(true), || {
            with_muse_verify_tree_fixed_rows(Some(8), || {
                inner
                    .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                        seq_id: seq_c,
                        anchor: anchor_c,
                        first_position: 14,
                        max_nodes: 8,
                        max_depth: 7,
                        token_history: &hist_c,
                        params: &greedy_params,
                        suppressed_open_token: None,
                        stop_tokens: &[63],
                        rng: &mut rng_c,
                    })
                    .unwrap()
            })
        })
        .expect("greedy solo VerifyTree C must run");
        let keep_c: Vec<usize> = std::iter::once(0)
            .chain(2..verify_c.tree.tree_nodes.min(5))
            .collect();
        let emit_c: Vec<u32> = (1..=keep_c.len() as u32).collect();
        let commit_c_err = {
            let _fail_merged = mlx_core::array::fail_native_calls_at(&[
                (
                    "muse_scheduled_solo_tree_commit_async",
                    "simulated solo merged async failure",
                ),
                (
                    "muse_scheduled_solo_tree_kv_fallback",
                    "simulated solo merged KV fallback failure",
                ),
            ]);
            with_muse_verify_tree_override(Some(true), || {
                inner
                    .commit_scheduled_solo_verify_tree_with_continue(
                        seq_c, &keep_c, false, &emit_c, true,
                    )
                    .expect_err("expected terminal merged KV fallback failure")
            })
        };
        assert!(
            commit_c_err
                .reason
                .contains("simulated solo merged KV fallback failure"),
            "unexpected error: {}",
            commit_c_err.reason
        );
        assert!(!inner.has_open_solo_tree_for_test(seq_c));
        assert!(!inner.has_scheduled_dflash_state(seq_c));
        {
            let coord = &inner.paged.as_ref().unwrap().coordinator;
            assert_eq!(coord.request_token_count_all(seq_c).unwrap(), 14);
            assert!(
                coord
                    .full_adapter()
                    .pending_pool_write_arrays_for_eval()
                    .is_empty()
            );
            assert!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .pending_pool_write_arrays_for_eval()
                    .is_empty()
            );
            assert_eq!(
                coord
                    .full_adapter()
                    .block_table_for(seq_c)
                    .unwrap()
                    .num_blocks(),
                1
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(seq_c)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }
    }

    #[test]
    fn transient_rollback_fence_failure_quarantines_blocks_and_recovers_via_scheduler_boundary() {
        use mlx_core::disk_tier::state_disk::Tick;
        use mlx_core::engine::extract_chat_params;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledSoloTreeVerifyRequest,
        };
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            with_muse_verify_tree_fixed_rows, with_muse_verify_tree_override,
        };
        use rand::{SeedableRng, rngs::StdRng};
        use std::sync::Arc;

        // Growable KV pools: initial = 64 blocks, max = 76 blocks (3 grow steps of 4).
        let Some((mut inner, _ref_inner)) =
            make_d128_tree_pair_with_capacity(5941, true, false, 16, 4, 64, 76)
        else {
            return;
        };
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.full_adapter_mut().set_extent_growth(4);
            coord
                .full_adapter_mut()
                .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            let swa = coord.sliding_adapter_mut().unwrap();
            swa.set_extent_growth(4);
            swa.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            assert_eq!(coord.full_adapter().block_capacity(), 64);
            assert_eq!(coord.sliding_adapter().unwrap().block_capacity(), 64);
        }

        let prompt: Vec<u32> = (0..28).map(|i| ((i * 5 + 3) % 58) as u32 + 1).collect();
        let mut greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        greedy_params.mtp_depth = 8;

        let open_and_abort_with_failed_fence =
            |inner: &mut MuseGlimmerInner, seq: u32, seed: u64| {
                let anchor = argmax_of(&seed_d128(inner, seq, &prompt, true));
                let mut hist = prompt.clone();
                hist.push(anchor);
                {
                    let coord = &mut inner.paged.as_mut().unwrap().coordinator;
                    coord.eval_pending_pool_writes_all().unwrap();
                    mlx_core::array::synchronize();
                }
                let mut rng = StdRng::seed_from_u64(seed);
                with_muse_verify_tree_override(Some(true), || {
                    with_muse_verify_tree_fixed_rows(Some(8), || {
                        inner
                            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                                seq_id: seq,
                                anchor,
                                first_position: 28,
                                max_nodes: 8,
                                max_depth: 7,
                                token_history: &hist,
                                params: &greedy_params,
                                suppressed_open_token: None,
                                stop_tokens: &[63],
                                rng: &mut rng,
                            })
                            .unwrap()
                            .expect("solo VerifyTree must open")
                    })
                });
                {
                    let _fail_fence = mlx_core::array::fail_native_call_at(
                        "muse_solo_tree_rollback",
                        "simulated transient rollback fence failure",
                    );
                    inner.abort_scheduled_solo_verify_tree(seq);
                }
            };

        // --- Phase 1: One-shot rollback fence failure quarantines touched blocks and blocks try_grow_pool ---
        let seq_1 = 1501u32;
        open_and_abort_with_failed_fence(&mut inner, seq_1, 0x5941_0001);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            assert!(coord.has_quarantined_blocks_any());
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 2);
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .quarantined_block_count_for_test(),
                2
            );
            assert!(coord.full_adapter().is_gpu_sync_faulted_for_test());
            assert!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .is_gpu_sync_faulted_for_test()
            );
            assert!(
                !coord.full_adapter_mut().try_grow_pool(4),
                "try_grow_pool on Full must stay blocked while quarantined"
            );
            assert!(
                !coord.sliding_adapter_mut().unwrap().try_grow_pool(4),
                "try_grow_pool on SWA must stay blocked while quarantined"
            );
            assert_eq!(coord.full_adapter().block_capacity(), 64);
            assert_eq!(coord.sliding_adapter().unwrap().block_capacity(), 64);

            coord.release_request_all(seq_1).unwrap();
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                62,
                "2 quarantined Full blocks must stay out of free_blocks after release_request_all"
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                61,
                "2 quarantined SWA blocks must stay out of free_blocks after release_request_all"
            );
        }

        // --- Phase 2: Failing `release_request_and_purge_prefix_cache` fence returns Err and retains pins ---
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            let purge_err = {
                let _fail_purge = mlx_core::array::fail_native_call_at(
                    "paged_kv_quarantine_release",
                    "simulated persistent purge fence failure",
                );
                coord
                    .full_adapter_mut()
                    .release_request_and_purge_prefix_cache()
                    .expect_err("failing quarantine release fence must return Err, not false Ok")
            };
            assert!(
                purge_err.contains("simulated persistent purge fence failure"),
                "unexpected purge error: {purge_err}"
            );
            let full = coord.full_adapter_mut();
            assert_eq!(full.quarantined_block_count_for_test(), 2);
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 62);
            assert!(full.is_gpu_sync_faulted_for_test());
            assert!(!full.try_grow_pool(4));
        }

        // --- Phase 3: Failing recovery retains pins; subsequent healthy `try_recover_quarantined_blocks_all` recovers all ---
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            let rec_err = {
                let _fail_rec = mlx_core::array::fail_native_call_at(
                    "paged_kv_quarantine_recovery",
                    "simulated transient recovery fence failure",
                );
                coord
                    .try_recover_quarantined_blocks_all()
                    .expect_err("recovery must propagate first group's fence failure")
            };
            assert!(
                rec_err.contains("simulated transient recovery fence failure"),
                "unexpected recovery error: {rec_err}"
            );
            // Group 0 (Full) retained its pins; Group 1 (SWA) recovered after the one-shot fault.
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 2);
            assert!(coord.full_adapter().is_gpu_sync_faulted_for_test());
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .quarantined_block_count_for_test(),
                0
            );
            assert!(
                !coord
                    .sliding_adapter()
                    .unwrap()
                    .is_gpu_sync_faulted_for_test()
            );

            let freed = coord
                .try_recover_quarantined_blocks_all()
                .expect("healthy fence must release remaining Full quarantine pins");
            assert_eq!(freed, 2);
            assert!(!coord.has_quarantined_blocks_any());
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 0);
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                64
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                63
            );
            assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
            assert!(
                coord.full_adapter_mut().try_grow_pool(4),
                "Full try_grow_pool must succeed after quarantine recovery"
            );
            assert!(
                coord.sliding_adapter_mut().unwrap().try_grow_pool(4),
                "SWA try_grow_pool must succeed after quarantine recovery"
            );
            assert_eq!(coord.full_adapter().block_capacity(), 68);
            assert_eq!(coord.sliding_adapter().unwrap().block_capacity(), 68);

            // Fast path with zero quarantined blocks must not invoke GPU sync.
            let _must_not_sync = mlx_core::array::fail_native_call_at(
                "paged_kv_quarantine_recovery",
                "fast path must not synchronize when no blocks are quarantined",
            );
            assert_eq!(coord.try_recover_quarantined_blocks_all().unwrap(), 0);
        }

        // --- Phase 4: Recovery via Muse-Glimmer scheduler step boundary (`tick_state_disk`) ---
        let seq_2 = 1502u32;
        open_and_abort_with_failed_fence(&mut inner, seq_2, 0x5941_0002);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_request_all(seq_2).unwrap();
            assert!(coord.has_quarantined_blocks_any());
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 2);
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .quarantined_block_count_for_test(),
                2
            );
            assert!(!coord.full_adapter_mut().try_grow_pool(4));
            assert!(!coord.sliding_adapter_mut().unwrap().try_grow_pool(4));
        }

        // Top-of-pass scheduler boundary recovers quarantined pins even without StateDisk!
        <MuseGlimmerInner as HybridSchedulerBackend>::tick_state_disk(
            &mut inner,
            Tick::Full { command_pages: 0 },
        );
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            assert!(
                !coord.has_quarantined_blocks_any(),
                "scheduler boundary must recover quarantined blocks on all groups"
            );
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                68
            );
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                67
            );
            assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
            assert!(
                !coord
                    .sliding_adapter()
                    .unwrap()
                    .is_gpu_sync_faulted_for_test()
            );
            assert!(coord.full_adapter_mut().try_grow_pool(4));
            assert!(coord.sliding_adapter_mut().unwrap().try_grow_pool(4));
            assert_eq!(coord.full_adapter().block_capacity(), 72);
            assert_eq!(coord.sliding_adapter().unwrap().block_capacity(), 72);
        }

        // --- Phase 5: Non-quarantine sync fault stays latched across quarantine recovery ---
        let seq_3 = 1503u32;
        {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            let _fail_grow = mlx_core::array::fail_native_call_at(
                "paged_kv_pool_grow",
                "simulated non-quarantine pool grow sync failure",
            );
            assert!(!full.try_grow_pool(4));
            assert!(full.is_gpu_sync_faulted_for_test());
        }
        open_and_abort_with_failed_fence(&mut inner, seq_3, 0x5941_0003);
        {
            let coord = &mut inner.paged.as_mut().unwrap().coordinator;
            coord.release_request_all(seq_3).unwrap();
            assert_eq!(coord.full_adapter().quarantined_block_count_for_test(), 2);
            assert_eq!(
                coord
                    .sliding_adapter()
                    .unwrap()
                    .quarantined_block_count_for_test(),
                2
            );
            assert_eq!(coord.try_recover_quarantined_blocks_all().unwrap(), 4);
            assert!(!coord.has_quarantined_blocks_any());
            assert_eq!(
                coord.full_adapter().block_telemetry().unwrap().free_blocks,
                72
            );
            // SWA had only a quarantine fault -> cleared; Full also had a non-quarantine fault -> stays latched!
            assert!(
                !coord
                    .sliding_adapter()
                    .unwrap()
                    .is_gpu_sync_faulted_for_test()
            );
            assert!(
                coord.full_adapter().is_gpu_sync_faulted_for_test(),
                "quarantine recovery must NOT clear an unrelated non-quarantine sync fault"
            );
            assert!(!coord.full_adapter_mut().try_grow_pool(4));

            // Full cache purge clears the non-quarantine latch and restores `try_grow_pool`.
            coord.release_all_and_purge().unwrap();
            assert!(!coord.full_adapter().is_gpu_sync_faulted_for_test());
            assert!(coord.full_adapter_mut().try_grow_pool(4));
            assert_eq!(coord.full_adapter().block_capacity(), 76);
        }
    }

    #[test]
    fn need_prune_checks_next_chunk_demand_not_entire_remaining_prompt() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_d128_tree_inner;
        use mlx_core::models::muse_glimmer::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
        use std::time::{Duration, Instant};

        if !(mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available())
        {
            return;
        }

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: Option<u32>) -> Self {
                let prev = CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.replace(interval));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        let Some(mut inner) = seeded_d128_tree_inner(5951, true, false) else {
            return;
        };
        let _cp_guard = CheckpointIntervalGuard::set(Some(4096));
        // Configure chunk_size = 32 tokens (2 blocks at bs = 16) while total prompt is
        // 512 tokens (32 blocks total -> remaining after [0..48) is 29 blocks).
        inner.set_prefill_chunk_size_for_test(32);

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-need-prune-next-chunk-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let prompt: Vec<u32> = (0..512).map(|i| ((i * 7 + 3) % 58) as u32 + 1).collect();

        // 1. Scheduled prefill (`finish_muse_prefill_subslice`):
        // Pin SWA free blocks down to 8 before chunk [0..48):
        // - Chunk [0..48) consumes 3 SWA blocks -> 5 free blocks remain.
        // - Remaining prompt is 464 tokens = 29 blocks (>> 5 free blocks!),
        //   but the NEXT chunk only needs `chunk_size / bs = 32 / 16 = 2` blocks (<= 5 free)!
        // - Therefore `need_prune` MUST be `false` (no synchronous SWA GPU drain;
        //   expired block 0 stays unpruned while headroom covers the next chunk).
        let seq_sched = 1510u32;
        let prefix = match inner
            .prepare_scheduled_prefix(seq_sched, &prompt, &[], true, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(seq_sched).unwrap();
        inner.set_active_scheduled_seqs(&[seq_sched]);
        pin_swa_free_blocks_down_to(&mut inner, 8, 1580);
        inner.activate_paged_seq(seq_sched).unwrap();

        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq_sched,
                    &prompt,
                    &prefix,
                    0,
                    48,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        {
            let swa = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            let table = swa.block_table_for(seq_sched).unwrap();
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 5);
            assert_ne!(
                table.blocks()[0].block_id,
                null_id,
                "SWA with 5 free blocks (>= 2-block next chunk demand) must NOT force sync prune even when total remaining prompt (29 blocks) exceeds free blocks"
            );
        }

        // Next chunks continue cleanly: [48..80) consumes 2 blocks (free=3 >= 2 -> still no prune),
        // then [80..112) consumes 2 blocks (free=1 < 2 -> NOW need_prune fires and reclaims
        // all expired blocks cleanly without OOM or pool growth!).
        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq_sched,
                    &prompt,
                    &prefix,
                    48,
                    80,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        {
            let swa = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 3);
            assert_ne!(
                swa.block_table_for(seq_sched).unwrap().blocks()[0].block_id,
                null_id,
                "free=3 >= next_chunk_blocks=2 must still defer SWA prune"
            );
        }
        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq_sched,
                    &prompt,
                    &prefix,
                    80,
                    112,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        {
            let swa = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            assert_eq!(
                swa.block_table_for(seq_sched).unwrap().blocks()[0].block_id,
                null_id,
                "once free (1) drops below next_chunk_blocks (2), SWA prune must fire and reclaim expired blocks"
            );
            assert!(
                swa.block_telemetry().unwrap().free_blocks >= 5,
                "pruning expired prefix blocks must restore SWA free headroom"
            );
        }
        inner.release_scheduled_cache(seq_sched).unwrap();

        // 2. Solo `run_paged_prefill_slice_opt` (`model.rs`):
        // With ample SWA headroom (`free >= 2`), non-final slice `[0..48)` past
        // `sliding_window = 32` must stay async and NOT prune block 0 synchronously.
        let seq_solo = 1511u32;
        inner.set_active_scheduled_seqs(&[seq_solo]);
        inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .reset_scheduled_request(seq_solo)
            .unwrap();
        assert!(
            inner
                .run_paged_prefill_slice_opt_for_test(seq_solo, &prompt[0..48], 0, false)
                .unwrap()
                .is_none()
        );
        {
            let swa = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            assert_ne!(
                swa.block_table_for(seq_solo).unwrap().blocks()[0].block_id,
                null_id,
                "solo run_paged_prefill_slice_opt with ample SWA headroom must defer SWA prune instead of draining synchronously"
            );
        }
        inner.release_scheduled_cache(seq_solo).unwrap();

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn need_prune_short_tail_with_active_peer_prunes_swa_for_peer_chunk_headroom() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_d128_tree_inner;
        use mlx_core::models::muse_glimmer::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
        use std::time::{Duration, Instant};

        if !(mlx_core::accelerator::supports_async_overlap()
            || mlx_core::accelerator::cuda_ops_available())
        {
            return;
        }

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: Option<u32>) -> Self {
                let prev = CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.replace(interval));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        let Some(mut inner) = seeded_d128_tree_inner(5953, true, false) else {
            return;
        };
        let _cp_guard = CheckpointIntervalGuard::set(Some(4096));
        // `bs = 16`, `sliding_window = 32`, `chunk_size = 64` (`peer_chunk_blocks = 4`).
        // Prompt len = 65 (`junction = 64 != 48`): after non-final slice `[0..48)`,
        // own remaining tail is 17 tokens (`own_next_blocks = 2`), while an active peer
        // can demand a full `peer_chunk_blocks = 4` chunk.
        inner.set_prefill_chunk_size_for_test(64);

        let work = std::env::temp_dir().join(format!(
            "mlx-muse-need-prune-short-tail-peer-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let cache_dir = work.join("cache");
        let model_dir = work.join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        assert_eq!(
            inner
                .attach_persistent_state_disk_for_test(&cache_dir, &model_dir)
                .unwrap(),
            0
        );

        let prompt: Vec<u32> = (0..65).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();

        // 1. Concurrent (`active_scheduled_seqs = [seq_sched, peer_seq]`):
        // Pin SWA free blocks to 8 before `[0..48)`:
        // - `[0..48)` uses 3 SWA blocks -> 5 free blocks remain.
        // - `needed_headroom = own_next_blocks (2) + peer_seqs (1) * peer_chunk_blocks (4) = 6 > 5`!
        //   (Under the buggy `own_next_blocks * active_seqs = 2 * 2 = 4 <= 5`, expired block 0
        //   was left stranded instead of being pruned for the peer!)
        let seq_sched = 1610u32;
        let peer_seq = 1611u32;
        let prefix = match inner
            .prepare_scheduled_prefix(seq_sched, &prompt, &[], true, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(seq_sched).unwrap();
        inner.set_active_scheduled_seqs(&[seq_sched, peer_seq]);
        pin_swa_free_blocks_down_to(&mut inner, 8, 1680);
        inner.activate_paged_seq(seq_sched).unwrap();

        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq_sched,
                    &prompt,
                    &prefix,
                    0,
                    48,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        {
            let swa = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            assert_eq!(
                swa.block_table_for(seq_sched).unwrap().blocks()[0].block_id,
                null_id,
                "short remaining tail with an active peer must prune expired SWA blocks when free (5) < own_next (2) + peer_chunk (4)"
            );
            assert!(
                swa.block_telemetry().unwrap().free_blocks >= 6,
                "pruning expired block 0 must restore SWA free headroom for the active peer"
            );
        }
        inner.release_scheduled_cache(seq_sched).unwrap();

        // 2. Solo (`active_scheduled_seqs = [seq_solo]`) with the exact same 8 free blocks:
        // - `[0..48)` uses 3 SWA blocks -> 5 free blocks remain.
        // - `needed_headroom = own_next_blocks (2) <= 5` -> must stay async and NOT prune!
        let seq_solo = 1612u32;
        let prefix_solo = match inner
            .prepare_scheduled_prefix(seq_solo, &prompt, &[], true, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        inner.activate_paged_seq(seq_solo).unwrap();
        inner.set_active_scheduled_seqs(&[seq_solo]);
        pin_swa_free_blocks_down_to(&mut inner, 8, 1690);
        inner.activate_paged_seq(seq_solo).unwrap();

        assert!(
            inner
                .run_scheduled_prefill_slice(
                    seq_solo,
                    &prompt,
                    &prefix_solo,
                    0,
                    48,
                    Stream::default(DeviceType::Gpu),
                    false,
                )
                .unwrap()
                .is_none()
        );
        {
            let swa = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap();
            let null_id = swa.null_block_for_test().unwrap().block_id;
            assert_eq!(swa.block_telemetry().unwrap().free_blocks, 5);
            assert_ne!(
                swa.block_table_for(seq_solo).unwrap().blocks()[0].block_id,
                null_id,
                "solo sequence with free (5) >= own_next_blocks (2) must defer SWA prune"
            );
        }
        inner.release_scheduled_cache(seq_solo).unwrap();

        let _ = inner.close_state_disk_for_test(Instant::now() + Duration::from_secs(10));
        drop(inner);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn muse_qkv_prep_prefill_hoists_rope_offsets_and_uses_q_shape_carrier_with_exact_parity() {
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
        use mlx_core::models::muse_glimmer::attention::{
            take_muse_qkv_prep_call_count, take_prefill_q_carrier_hit_count,
            take_prefill_rope_offsets_build_count, with_muse_qkv_prep_disabled,
        };

        let Some((mut fused, mut unfused)) = make_d128_tree_pair(5952, true, false) else {
            return;
        };

        // 1. Scheduled prefill (`seed_d128` with draft taps enabled) over 40 tokens (> VERIFY_TREE_ROWS=16):
        //    - All 4 layers run full attention (3 SWA RoPE + 1 Full INT8 NoPE)
        //    - `rope_offsets` MUST be built EXACTLY 1x (not 3x!)
        //    - On macOS Metal, `q_shape_carrier` MUST hit all 4 layers (0 dead slice+transpose+reshape nodes)
        //    - Logits MUST match unfused reference!
        let prompt: Vec<u32> = (0..40).map(|i| ((i * 5 + 7) % 60) as u32 + 1).collect();
        let _ = take_muse_qkv_prep_call_count();
        let _ = take_prefill_rope_offsets_build_count();
        let _ = take_prefill_q_carrier_hit_count();
        let fused_solo = seed_d128(&mut fused, 1520, &prompt, true);
        assert_eq!(take_muse_qkv_prep_call_count(), 4);
        assert_eq!(
            take_prefill_rope_offsets_build_count(),
            1,
            "prefill chunk must build rope_offsets ONCE across all 3 SWA RoPE layers"
        );
        #[cfg(target_os = "macos")]
        assert_eq!(
            take_prefill_q_carrier_hit_count(),
            4,
            "Metal prefill must hit q_shape_carrier on all 4 layers (3 SWA BF16 + 1 Full INT8)"
        );

        let unfused_solo =
            with_muse_qkv_prep_disabled(|| seed_d128(&mut unfused, 1520, &prompt, true));
        assert_eq!(take_prefill_rope_offsets_build_count(), 0);
        assert_eq!(take_prefill_q_carrier_hit_count(), 0);

        let solo_err = fused_solo
            .iter()
            .zip(&unfused_solo)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            solo_err < 0.05,
            "hoisted rope_offsets + q_shape_carrier solo prefill diverged: max_err={solo_err}"
        );

        // 2. Scheduled paused/resumed prefill pass (`run_scheduled_prefill_pass` with budget=0.0):
        //    even when paused across multiple passes within one chunk, `PrefillChunkCache` stored
        //    on `MusePrefillRun` keeps `rope_offsets` built EXACTLY 1x for the entire 4-layer chunk!
        let seq_sched = 1521u32;
        let prefix = match fused
            .prepare_scheduled_prefix(seq_sched, &prompt, &[], false, 0, 16)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
        };
        fused.activate_paged_seq(seq_sched).unwrap();
        let _ = take_muse_qkv_prep_call_count();
        let _ = take_prefill_rope_offsets_build_count();
        let _ = take_prefill_q_carrier_hit_count();
        let gpu_stream = Stream::default(DeviceType::Gpu);
        let mut paused_passes = 0usize;
        let sched_logits = loop {
            match fused
                .run_scheduled_prefill_pass(
                    seq_sched,
                    &prompt,
                    &prefix,
                    0,
                    prompt.len(),
                    gpu_stream,
                    paused_passes == 0,
                    Some(0.0),
                )
                .unwrap()
            {
                ScheduledPrefillPass::Paused => paused_passes += 1,
                ScheduledPrefillPass::Done(Some(logits)) => break logits,
                ScheduledPrefillPass::Done(None) => panic!("expected final logits"),
            }
        };
        sched_logits.eval();
        let sched_vals = sched_logits.to_float32().unwrap().to_vec();
        assert!(
            paused_passes >= 1,
            "expected budget=0.0 to pause across multiple passes"
        );
        assert_eq!(
            take_prefill_rope_offsets_build_count(),
            1,
            "paused/resumed scheduled prefill chunk must STILL build rope_offsets only ONCE"
        );
        #[cfg(target_os = "macos")]
        assert_eq!(
            take_prefill_q_carrier_hit_count(),
            3,
            "scheduled final-chunk Layer-last trim runs muse_qkv_prep on layers 0..2 and hits q_shape_carrier on all 3"
        );
        let sched_vs_solo_err = sched_vals
            .iter()
            .zip(&fused_solo)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            sched_vs_solo_err < 1e-5,
            "paused/resumed hoisted prefill must match single-pass fused prefill bit-for-bit: max_err={sched_vs_solo_err}"
        );
        let sched_err = sched_vals
            .iter()
            .zip(&unfused_solo)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            sched_err < 0.05,
            "scheduled paused/resumed hoisted prefill diverged: max_err={sched_err}"
        );

        // 3. Unaligned INT8 straddle fallback safety:
        //    Configure `Activations::Auto` + `int8_query_threshold = 16`, prefill `[0..10)` then
        //    `[10..74)` (`len = 64`, `chunk_stride = 64`): on Apple10+ where `int8_queries_from()`
        //    is `Some(16)`, Piece 0 is `(10, 6, bf16)` and Piece 1 is `(16, 58, int8)` with
        //    `q_off + align8(58) = 6 + 64 = 70 > 64`, so the Full INT8 layer MUST fall back to
        //    `lazy_q_3d_from_staged` (ONLY the 3 SWA BF16 layers use `q_shape_carrier`) and
        //    preserve exact parity against unfused execution!
        let long_prompt: Vec<u32> = (0..74).map(|i| ((i * 11 + 3) % 60) as u32 + 1).collect();
        for model in [&mut fused, &mut unfused] {
            model.set_activations_for_test(mlx_core::transformer::Activations::Auto);
            model
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .full_adapter_mut()
                .set_int8_query_threshold(16);
            model
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .reset_scheduled_request(1522)
                .unwrap();
        }
        let int8_straddle_active = fused
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .int8_queries_from()
            == Some(16);
        assert!(
            fused
                .run_paged_prefill_slice_opt_for_test(1522, &long_prompt[0..10], 0, false)
                .unwrap()
                .is_none()
        );
        with_muse_qkv_prep_disabled(|| {
            assert!(
                unfused
                    .run_paged_prefill_slice_opt_for_test(1522, &long_prompt[0..10], 0, false)
                    .unwrap()
                    .is_none()
            );
        });
        let _ = take_prefill_q_carrier_hit_count();
        let _ = take_prefill_rope_offsets_build_count();
        let fused_straddle = fused
            .run_paged_prefill_slice_opt_for_test(1522, &long_prompt[10..74], 10, false)
            .unwrap();
        assert!(fused_straddle.is_none());
        assert_eq!(take_prefill_rope_offsets_build_count(), 1);
        #[cfg(target_os = "macos")]
        {
            // Layers 0..2 (SWA BF16, int8_queries_from == None) all hit q_shape_carrier;
            // Layer 3 (Full INT8) is KV-only on non-final `compute_logits=false`.
            assert_eq!(take_prefill_q_carrier_hit_count(), 3);
        }
        with_muse_qkv_prep_disabled(|| {
            assert!(
                unfused
                    .run_paged_prefill_slice_opt_for_test(1522, &long_prompt[10..74], 10, false)
                    .unwrap()
                    .is_none()
            );
        });
        // Follow-up decode validates KV cache + straddled INT8 prefill parity!
        let dec_fused = step_1d_decode_logits(&mut fused, 1522, 19);
        let dec_unfused = step_1d_decode_logits(&mut unfused, 1522, 19);
        let straddle_err = dec_fused
            .iter()
            .zip(&dec_unfused)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            straddle_err < 0.05,
            "post-straddle decode diverged: max_err={straddle_err}"
        );

        // Also test `[10..74)` through `run_paged_layer_loop_for_test` (where Layer 3 runs
        // FULL attention — not KV-only and not last-row-trim) so Layer 3 explicitly exercises
        // the `can_use_pre_staged_prefill_q_carrier == false` fallback to `lazy_q_3d_from_staged`!
        use mlx_core::models::muse_glimmer::model::MusePagedSettle;
        for model in [&mut fused, &mut unfused] {
            model
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .reset_scheduled_request(1523)
                .unwrap();
            model.set_active_paged_owner(1523);
        }
        let _ = fused
            .run_paged_layer_loop_for_test(
                &long_prompt[0..10],
                0,
                true,
                MusePagedSettle::Cursor,
                None,
            )
            .unwrap();
        let _ = with_muse_qkv_prep_disabled(|| {
            unfused
                .run_paged_layer_loop_for_test(
                    &long_prompt[0..10],
                    0,
                    true,
                    MusePagedSettle::Cursor,
                    None,
                )
                .unwrap()
        });
        let _ = take_muse_qkv_prep_call_count();
        let _ = take_prefill_q_carrier_hit_count();
        let _ = take_prefill_rope_offsets_build_count();
        let fused_hidden = fused
            .run_paged_layer_loop_for_test(
                &long_prompt[10..74],
                10,
                true,
                MusePagedSettle::Cursor,
                None,
            )
            .unwrap();
        fused_hidden.eval();
        assert_eq!(take_muse_qkv_prep_call_count(), 4);
        assert_eq!(take_prefill_rope_offsets_build_count(), 1);
        #[cfg(target_os = "macos")]
        {
            let expected_hits = if int8_straddle_active { 3 } else { 4 };
            assert_eq!(
                take_prefill_q_carrier_hit_count(),
                expected_hits,
                "on [10..74) with int8_straddle_active={int8_straddle_active}, expected {expected_hits} q_shape_carrier hits"
            );
        }
        let unfused_hidden = with_muse_qkv_prep_disabled(|| {
            let h = unfused
                .run_paged_layer_loop_for_test(
                    &long_prompt[10..74],
                    10,
                    true,
                    MusePagedSettle::Cursor,
                    None,
                )
                .unwrap();
            h.eval();
            h
        });
        let fh = fused_hidden.to_float32().unwrap();
        let uh = unfused_hidden.to_float32().unwrap();
        let hidden_err = fh
            .iter()
            .zip(uh.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        // Raw pre-final_norm hidden states have magnitude ~8-16 where 1 BF16 ULP is 0.0625.
        assert!(
            hidden_err <= 0.125,
            "Full INT8 unaligned straddle fallback diverged from unfused hidden states: max_err={hidden_err}"
        );
    }

    #[test]
    fn muse_tree_cost_model_and_gpu_cap_scale_with_context_and_kv_format() {
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::{
            allocate_multi_lane_tree_rows, muse_gpu_tree_max_nodes_for_ctx, muse_tree_cost_model,
        };

        // 1. Short context (<= 16K): identical base/slope for BF16 & Int8, min_nodes=4,
        //    naturally fills 12–16 nodes when viable candidates exist.
        for pos in [0u32, 4_096, 16_000] {
            for is_int8 in [false, true] {
                let m = muse_tree_cost_model(pos, 16, is_int8);
                assert!((m.base_ms - 31.0).abs() < 1e-9);
                assert!((m.slope_ms - 0.06).abs() < 1e-9);
                assert_eq!(m.min_nodes, 4);
                assert!(!m.bucketed);
            }
        }
        let moderate_estimates: [f32; 16] = [
            1.0, 0.85, 0.70, 0.55, 0.42, 0.30, 0.22, 0.16, 0.12, 0.09, 0.07, 0.05, 0.04, 0.03,
            0.02, 0.015,
        ];
        let short_t = muse_tree_cost_model(8_000, 16, false).choose_tree_size(&moderate_estimates);
        assert!(
            (12..=16).contains(&short_t),
            "short-ctx cost model should keep 12..=16 nodes, got {short_t}"
        );

        // 2. Mid context (44K): BF16 slope = 0.06 + 0.010 * 28 = 0.34, Int8 = 0.20.
        let m44_bf16 = muse_tree_cost_model(44_000, 16, false);
        let m44_int8 = muse_tree_cost_model(44_000, 16, true);
        assert!((m44_bf16.slope_ms - 0.34).abs() < 1e-9);
        assert!((m44_int8.slope_ms - 0.20).abs() < 1e-9);

        // 3. Very long context (208K BF16): slope = 0.06 + 0.010 * 192 = 1.98;
        //    Cost(8) = 46.84 ms, Cost(16) = 62.68 ms; low-confidence trees shrink to <= 8 nodes.
        let m208_bf16 = muse_tree_cost_model(208_000, 16, false);
        let m208_int8 = muse_tree_cost_model(208_000, 16, true);
        assert!((m208_bf16.slope_ms - 1.98).abs() < 1e-9);
        assert!((m208_int8.slope_ms - 1.02).abs() < 1e-9);
        assert!((m208_bf16.cost_ms(8) - 46.84).abs() < 1e-6);
        assert!((m208_bf16.cost_ms(16) - 62.68).abs() < 1e-6);

        let low_conf_estimates: [f32; 16] = [
            1.0, 0.45, 0.25, 0.15, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02,
            0.01, 0.01,
        ];
        let short_low_t =
            muse_tree_cost_model(8_000, 16, false).choose_tree_size(&low_conf_estimates);
        let long_low_t = m208_bf16.choose_tree_size(&low_conf_estimates);
        assert!(
            (4..=8).contains(&long_low_t),
            "208K BF16 must shrink low-confidence tree to 4..=8 nodes, got {long_low_t}"
        );
        assert!(
            short_low_t > long_low_t,
            "short-ctx ({short_low_t}) must keep strictly more nodes than 208K BF16 ({long_low_t})"
        );
        // Smaller `max_nodes` clamps `min_nodes`.
        assert_eq!(muse_tree_cost_model(8_000, 2, false).min_nodes, 2);

        // 4. GPU-tree max-nodes budget caps scale cleanly with context & KV format.
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(0, 16, false), 16);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(32_767, 16, false), 16);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(32_768, 16, false), 12);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(98_303, 16, false), 12);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(98_304, 16, false), 8);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(208_000, 16, false), 8);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(208_000, 6, false), 6);

        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(0, 16, true), 16);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(65_535, 16, true), 16);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(65_536, 16, true), 12);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(163_839, 16, true), 12);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(163_840, 16, true), 8);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(262_144, 16, true), 8);
        assert_eq!(muse_gpu_tree_max_nodes_for_ctx(262_144, 5, true), 5);

        // 5. Multi-lane host ragged allocator (`E_total / Cost_wave`):
        let low_chances: [f32; 15] = [
            0.45, 0.25, 0.15, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01,
            0.01,
        ];
        // Short-ctx 2 lanes fill deeply; 208K BF16 2 lanes shrink cleanly to <= 8 each.
        let alloc_short = allocate_multi_lane_tree_rows(
            &[&low_chances, &low_chances],
            &[true, true],
            &[16, 16],
            &[8_000, 8_000],
            None,
            false,
        );
        let alloc_long = allocate_multi_lane_tree_rows(
            &[&low_chances, &low_chances],
            &[true, true],
            &[16, 16],
            &[208_000, 208_000],
            None,
            false,
        );
        assert!(
            alloc_short.iter().sum::<usize>() > alloc_long.iter().sum::<usize>(),
            "short-ctx wave ({alloc_short:?}) must allocate more rows than 208K BF16 wave ({alloc_long:?})"
        );
        assert!(
            alloc_long.iter().all(|&n| (4..=8).contains(&n)),
            "208K BF16 low-conf multi-lane wave must shrink each lane to 4..=8, got {alloc_long:?}"
        );

        // Mixed short-ctx (4K) + long-ctx (208K) lanes + 1 AR peer: short-ctx lane gets
        // strictly more nodes than 208K lane, AR peer stays at 1, total <= 32.
        let alloc_mixed = allocate_multi_lane_tree_rows(
            &[&low_chances, &low_chances, &[]],
            &[true, true, false],
            &[16, 16, 1],
            &[4_000, 208_000, 4_000],
            None,
            false,
        );
        assert!(
            alloc_mixed[0] > alloc_mixed[1],
            "short-ctx lane must out-allocate 208K BF16 lane on identical chances: {alloc_mixed:?}"
        );
        assert_eq!(alloc_mixed[2], 1, "AR peer must remain 1 row");
        assert!(alloc_mixed.iter().sum::<usize>() <= 32);

        // 1 long-ctx (208K BF16) speculative lane + 3 short-ctx AR peers:
        // AR peers contribute to both `e_total` and `cost_wave`, keeping the
        // marginal admission threshold (`slope_l * cur_rate ~= 0.246`) tight so
        // low-probability tail candidates (0.10, 0.08, ...) are not admitted.
        let alloc_ar_peers = allocate_multi_lane_tree_rows(
            &[&low_chances, &[], &[], &[]],
            &[true, false, false, false],
            &[16, 1, 1, 1],
            &[208_000, 4_000, 4_000, 4_000],
            None,
            false,
        );
        assert_eq!(
            alloc_ar_peers,
            vec![4, 1, 1, 1],
            "208K BF16 speculative lane with 3 AR peers must not over-allocate low-prob tail rows"
        );

        // `fixed_rows = Some(10)` preserves unconditional filling up to per-lane caps.
        let alloc_fixed = allocate_multi_lane_tree_rows(
            &[&low_chances, &low_chances],
            &[true, true],
            &[10, 10],
            &[208_000, 208_000],
            Some(10),
            false,
        );
        assert_eq!(alloc_fixed, vec![10, 10]);
    }
}
