#[cfg(target_os = "macos")]
mod tests {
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
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use mlx_core::engine::cmd::ChatCmd;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
        use mlx_core::models::muse_glimmer::model::scheduled_dflash::tests::seeded_dflash2_inner;
        use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;

        let Some(mut inner) = seeded_dflash2_inner(1907) else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "mlx-muse-dflash2-test-{}",
            std::process::id()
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
        inner.seed_restored_draft_window_for_test(seq, 8, 0).unwrap();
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
            CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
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
        for (seq, tokens) in [(61u32, (1..=10).collect::<Vec<u32>>()), (62u32, (5..=16).collect::<Vec<u32>>())] {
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
        set_commit_draft_eval_hook_for_test(Some(Box::new(|target| match target {
            CommitDraftEvalTarget::Batch => {
                Err(Error::from_reason("simulated batched draft eval failure"))
            }
            CommitDraftEvalTarget::DraftContext(62) => {
                Err(Error::from_reason("simulated lane 62 draft ring failure"))
            }
            CommitDraftEvalTarget::DraftContext(_) | CommitDraftEvalTarget::DraftWindow(_) => {
                Ok(())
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
            .expect("commit_scheduled_dflash must preserve per-lane Ok results on draft eval failure");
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
        assert_eq!(
            inner.scheduled_dflash_frontier(61).unwrap().attn_tokens,
            12
        );
        // Failing lane 62's draft state is invalidated while its committed target KV stays intact.
        assert!(!inner.has_scheduled_dflash_state(62));
        assert_eq!(
            inner.scheduled_dflash_frontier(62).unwrap().attn_tokens,
            13
        );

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
        set_commit_draft_eval_hook_for_test(Some(Box::new(|target| match target {
            CommitDraftEvalTarget::Batch => {
                Err(Error::from_reason("simulated batched window eval failure"))
            }
            CommitDraftEvalTarget::DraftWindow(61) => {
                Err(Error::from_reason("simulated lane 61 optional window failure"))
            }
            CommitDraftEvalTarget::DraftWindow(_) | CommitDraftEvalTarget::DraftContext(_) => {
                Ok(())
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
            CommitDraftEvalTarget, set_commit_draft_eval_hook_for_test,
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
            (71u32, (1..=18).map(|t| (t % 60) as u32 + 1).collect::<Vec<_>>()),
            (72u32, (5..=24).map(|t| (t % 60) as u32 + 1).collect::<Vec<_>>()),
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
        assert!(wave1_res[0].is_ok(), "lane 71 must recover via solo rebuild: {:?}", wave1_res[0]);
        assert!(wave1_res[1].is_ok(), "lane 72 must recover via solo rebuild: {:?}", wave1_res[1]);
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
        set_commit_draft_eval_hook_for_test(Some(Box::new(|target| match target {
            CommitDraftEvalTarget::Batch | CommitDraftEvalTarget::DraftContext(_) => {
                Err(Error::from_reason("simulated shared + solo draft OOM"))
            }
            CommitDraftEvalTarget::DraftWindow(_) => Ok(()),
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
        assert!(wave2_res[0].is_ok(), "lane 71 target commit must stay Ok: {:?}", wave2_res[0]);
        assert!(wave2_res[1].is_ok(), "lane 72 target commit must stay Ok: {:?}", wave2_res[1]);
        assert!(!inner.has_scheduled_dflash_state(71));
        assert!(!inner.has_scheduled_dflash_state(72));
        assert_eq!(inner.scheduled_dflash_frontier(71).unwrap().attn_tokens, 21);
        assert_eq!(inner.scheduled_dflash_frontier(72).unwrap().attn_tokens, 23);
    }
}
