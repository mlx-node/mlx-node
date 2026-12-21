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
}
