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

        // Allow `PreEval` to run `eval_arrays_with_context` to completion on GPU, then
        // fail in `PostEval` (completion-time error) on the first Batch flush. This proves:
        //   1. `append_committed_taps_batch` calls `flush_commit_draft_arrays` with
        //      `async_overlap == false` (synchronous checked eval), AND
        //   2. `rollbacks` are still alive at completion time so every lane restores its
        //      pre-append ring state and rebuilds independently via solo `append_taps`.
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
                assert!(
                    !async_overlap,
                    "append_committed_taps_batch must run synchronous checked eval (async_overlap == false) before dropping rollbacks"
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
            .expect("completion-time batch failure must recover via rollback + solo rebuild");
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
                false,
                CommitDraftEvalPhase::PreEval
            ),
            "first batch flush must be synchronous PreEval"
        );
        assert_eq!(
            recorded[1],
            (
                CommitDraftEvalTarget::Batch,
                false,
                CommitDraftEvalPhase::PostEval
            ),
            "first batch flush must hit synchronous PostEval before dropping rollbacks"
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
            let mut failed_batch_once = false;
            set_commit_draft_eval_hook_for_test(Some(Box::new(
                move |target, async_overlap, phase| match (target, phase) {
                    (CommitDraftEvalTarget::Batch, CommitDraftEvalPhase::PostEval)
                        if !failed_batch_once =>
                    {
                        assert!(
                            !async_overlap,
                            "batched commit draft eval must be synchronous"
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
        assert_eq!(
            PagedBackend::admit_paged_speculative_decode(&mut inner, &params).unwrap(),
            false,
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
        //    an injected completion-time batch failure still rolls back both lanes cleanly
        //    and rebuilds them independently via solo `append_taps`.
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

        let mut failed_once = false;
        set_commit_draft_eval_hook_for_test(Some(Box::new(
            move |target, _async_overlap, phase| {
                if target == CommitDraftEvalTarget::Batch
                    && phase == CommitDraftEvalPhase::PostEval
                    && !failed_once
                {
                    failed_once = true;
                    return Err(Error::from_reason(
                        "simulated post-wrap guard-slot batch completion failure",
                    ));
                }
                Ok(())
            },
        )));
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
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_d128_tree_inner;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

        let mut a = seeded_d128_tree_inner(seed, full_int8, rope_traditional)?;
        let mut b = seeded_d128_tree_inner(seed, full_int8, rope_traditional)?;
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-d128-tree-test-{}-{}",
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
                "selector_top_k": selector_top_k,
                "target_layer_ids": [0, 2, 3]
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
            "num_target_layers": 4,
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
                8,
                "2-lane ragged verify must invoke muse_qkv_prep_d128 per lane across all 4 layers"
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

        // Part B: Introduce an active peer sequence (`active_seqs == 2`) while seq 701
        // still holds unpruned expired block 0 (`committed == 49`, `first_live_block == 1`).
        // The next commit MUST run SWA-only Group 1 settle+prune `(0, 1, 0)` (NEVER blocking
        // Group 0 Full INT8!) and return expired block 0 to Group 1's free list.
        tree_inner
            .reserve_swa_blocks_for_peer_for_test(702, &[5u32; 16])
            .unwrap();
        tree_inner.activate_paged_seq(701).unwrap();
        tree_inner.set_active_scheduled_seqs(&[701, 702]);
        let swa_free_before = tree_inner
            .swa_block_telemetry_for_test()
            .unwrap()
            .free_blocks;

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
        // Fixed 8-row tree at pos=49 (`49 + 8 = 57 <= 64`) allocates 0 new blocks in block 3.
        let cycle_b = with_muse_verify_tree_fixed_rows(Some(8), || {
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
        .expect("Part B solo verify tree");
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
            (0, 1, 0),
            "when SWA prune is needed, commit must settle ONLY Group 1 SWA (never Group 0)"
        );
        let swa_free_after = tree_inner
            .swa_block_telemetry_for_test()
            .unwrap()
            .free_blocks;
        assert_eq!(
            swa_free_after,
            swa_free_before + 1,
            "SWA-only settle must free expired block 0 back to Group 1 free list"
        );

        let mut ref_anchor = 42u32;
        for &tok in &cycle_b.tree.emitted_tokens {
            let ref_tok = argmax_of(&step_1d_decode_logits(&mut ref_inner, 701, ref_anchor));
            assert_eq!(tok, ref_tok);
            ref_anchor = ref_tok;
        }
        history.extend_from_slice(&cycle_b.tree.emitted_tokens);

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

            let seq = 911u32;
            let peer_seq = 912u32;
            let prompt: Vec<u32> = (0..96).map(|i| ((i * 7 + 5) % 58) as u32 + 1).collect();

            // Active peer makes `active_seqs == 2 > 1`, so `need_prune` is true whenever
            // `has_prunable_sliding_blocks(seq, sub_end)` is true.
            inner
                .reserve_swa_blocks_for_peer_for_test(peer_seq, &[3u32; 16])
                .unwrap();
            let prefix = match inner
                .prepare_scheduled_prefix(seq, &prompt, &[], true, 0, 16)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                ScheduledPrefixAdmission::Waiting { .. } => unreachable!(),
            };
            inner.activate_paged_seq(seq).unwrap();
            inner.set_active_scheduled_seqs(&[seq, peer_seq]);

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

        // Pin 60 of Group 0 (Full)'s 64 blocks (1 via `peer_hold` on both groups so
        // `active_seqs == 2` triggers `need_prune`, plus 59 via `full_filler` on Full only),
        // leaving EXACTLY 4 free Full blocks: 3 for `seq_a` chunk 0 `[0..48)` and EXACTLY 1
        // sole free Full block for `seq_a` chunk 1 `[48..64)`.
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
}
