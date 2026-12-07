mod tests {
    use std::collections::HashMap;

    use mlx_core::array::MxArray;
    use mlx_core::engine::backend::SpecFrontier;
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
    use mlx_core::engine::scheduled_verify::{
        ScheduledDraftVerify, ScheduledVerifyBatch, partition_verify_wave_groups,
    };
    use mlx_core::engine::spec_paged::SpecPagedCache;
    use mlx_core::transformer::paged_kv_cache_adapter::PagedRaggedRow;
    use napi::bindgen_prelude::{Error, Result};

    #[derive(Default)]
    struct FaultModel {
        cursors: HashMap<u32, u64>,
        recorded_tokens: HashMap<u32, Vec<u32>>,
        batch: Option<ScheduledVerifyBatch>,
        events: Vec<String>,
        fault: &'static str,
        forward_sync_count: Option<u32>,
        rollback_sync_counts: Vec<u32>,
    }

    struct Cache<'a>(&'a mut FaultModel);

    impl SpecPagedCache for Cache<'_> {
        fn reserve_lookahead(&mut self, _: u32, _: usize) -> std::result::Result<bool, String> {
            Ok(true)
        }
        fn record_rows(&mut self, seq: u32, tokens: &[u32]) -> std::result::Result<(), String> {
            if seq == 2 && self.0.fault == "record" {
                return Err("injected record failure".into());
            }
            *self.0.cursors.get_mut(&seq).unwrap() += tokens.len() as u64;
            self.0
                .recorded_tokens
                .entry(seq)
                .or_default()
                .extend_from_slice(tokens);
            self.0.events.push(format!("record:{seq}"));
            Ok(())
        }
        fn patch_recorded_tokens(
            &mut self,
            seq: u32,
            tokens: &[u32],
        ) -> std::result::Result<(), String> {
            let entry = self
                .0
                .recorded_tokens
                .get_mut(&seq)
                .ok_or_else(|| format!("missing recorded tokens for {seq}"))?;
            let len = entry.len();
            if tokens.len() > len {
                return Err("patch exceeds recorded tokens".into());
            }
            let tail = &mut entry[len - tokens.len()..];
            if tail.iter().any(|&t| t != u32::MAX) {
                return Err("tail is not placeholder".into());
            }
            tail.copy_from_slice(tokens);
            self.0.events.push(format!("patch:{seq}"));
            Ok(())
        }
        fn rollback_rows(&mut self, seq: u32, rows: usize) -> std::result::Result<(), String> {
            self.0
                .rollback_sync_counts
                .push(mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
            self.0.events.push(format!("rollback:{seq}"));
            if seq == 1 && self.0.fault == "rollback" {
                return Err("injected rollback failure".into());
            }
            *self.0.cursors.get_mut(&seq).unwrap() -= rows as u64;
            if let Some(toks) = self.0.recorded_tokens.get_mut(&seq) {
                let keep = toks.len().saturating_sub(rows);
                toks.truncate(keep);
            }
            Ok(())
        }
        fn settle_committed(&mut self, seq: u32, tokens: u64) -> std::result::Result<(), String> {
            assert_eq!(self.0.cursors[&seq], tokens);
            self.0.events.push(format!("settle:{seq}"));
            if seq == 1 && self.0.fault == "settle" {
                return Err("injected settlement failure".into());
            }
            Ok(())
        }
        fn settle_captures_durable_state(&self) -> bool {
            true
        }
        fn frontier(&self, seq: u32) -> Option<SpecFrontier> {
            self.0.cursors.get(&seq).map(|&attn_tokens| SpecFrontier {
                attn_tokens,
                recurrent_tokens: None,
            })
        }
    }

    impl ScheduledDraftVerify for FaultModel {
        type Cache<'a> = Cache<'a>;
        fn verify_cache(&mut self) -> Self::Cache<'_> {
            Cache(self)
        }
        fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
            self.batch.take()
        }
        fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
            self.batch = Some(batch);
        }
        fn validate_draft_owner(&self, _: &ScheduledVerifyRow) -> Result<()> {
            Ok(())
        }
        fn run_packed_target(
            &mut self,
            rows: &[(PagedRaggedRow, Vec<u32>)],
        ) -> Result<(MxArray, Vec<MxArray>)> {
            self.forward_sync_count =
                Some(mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
            self.events.push("forward".into());
            if self.fault == "forward" {
                return Err(Error::from_reason("injected forward failure"));
            }
            let values = rows
                .iter()
                .flat_map(|(_, tokens)| tokens.iter().map(|&v| v as f32))
                .collect::<Vec<_>>();
            let array = MxArray::from_float32(&values, &[values.len() as i64, 1, 1])?;
            Ok((array.clone(), vec![array]))
        }
        fn run_packed_target_device(
            &mut self,
            rows: &[(PagedRaggedRow, Vec<u32>)],
            device_draft_ids: &[Option<&MxArray>],
            greedy_argmax: bool,
        ) -> Result<(MxArray, Vec<MxArray>)> {
            self.forward_sync_count =
                Some(mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
            self.events
                .push(format!("forward_device:greedy={greedy_argmax}"));
            if self.fault == "forward" {
                return Err(Error::from_reason("injected forward failure"));
            }
            let mut taps_vals = Vec::new();
            let mut argmax_vals = Vec::new();
            for ((_, tokens), dev_ids) in rows.iter().zip(device_draft_ids) {
                taps_vals.push(tokens[0] as f32);
                argmax_vals.push(tokens[0] as i32);
                if let Some(dev_ids) = dev_ids {
                    let host = dev_ids.to_int32()?;
                    for &id in host.as_ref() {
                        taps_vals.push(id as f32);
                        argmax_vals.push(id);
                    }
                } else {
                    for &id in &tokens[1..] {
                        taps_vals.push(id as f32);
                        argmax_vals.push(id as i32);
                    }
                }
            }
            let tapped = MxArray::from_float32(&taps_vals, &[taps_vals.len() as i64, 1, 1])?;
            let out = if greedy_argmax {
                MxArray::from_int32(&argmax_vals, &[argmax_vals.len() as i64])?
            } else {
                tapped.clone()
            };
            Ok((out, vec![tapped]))
        }
        fn on_patch_verify_tokens(&mut self, seq_id: u32, _tokens: &[u32]) -> Result<()> {
            self.events.push(format!("on_patch:{seq_id}"));
            Ok(())
        }
        fn append_committed_taps(&mut self, seq: u32, taps: &[MxArray], keep: usize) -> Result<()> {
            self.events.push(format!("append:{seq}"));
            if seq == 1 && self.fault == "append" {
                return Err(Error::from_reason("injected append failure"));
            }
            // The transaction slices the packed target by owner before the
            // family applies its kept prefix. Peers must never share taps.
            let kept = taps[0].slice_axis(1, 0, keep as i64)?.to_float32()?;
            assert_eq!(
                kept.as_ref(),
                if seq == 1 {
                    &[10.0, 11.0][..keep]
                } else {
                    &[20.0][..keep]
                }
            );
            Ok(())
        }
        fn commit_target_state(&mut self, seq: u32, keep: usize) -> Result<()> {
            self.events.push(format!("target:{seq}:{keep}"));
            if seq == 1 && self.fault == "target" {
                return Err(Error::from_reason("injected target commit failure"));
            }
            Ok(())
        }
        fn abort_target_state(&mut self, seq: u32) {
            self.events.push(format!("abort:{seq}"));
        }
        fn complete_target_states(&mut self, seq_ids: &[u32]) -> Result<()> {
            self.events.push(format!("complete:{seq_ids:?}"));
            if self.fault == "complete" {
                return Err(Error::from_reason("injected target completion failure"));
            }
            Ok(())
        }
        fn discard_draft_owner(&mut self, seq: u32) {
            self.events.push(format!("discard:{seq}"));
        }
    }

    fn fixture(fault: &'static str) -> (FaultModel, Vec<ScheduledVerifyRow>) {
        let model = FaultModel {
            cursors: HashMap::from([(1, 7), (2, 9)]),
            fault,
            ..Default::default()
        };
        let rows = vec![
            ScheduledVerifyRow {
                seq_id: 1,
                first_position: 7,
                tokens: vec![10, 11, 12],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 2,
                first_position: 9,
                tokens: vec![20, 21],
                speculative: true,
            },
        ];
        (model, rows)
    }

    #[test]
    fn failed_record_or_forward_retracts_every_open_ticket_without_publication() {
        for fault in ["record", "forward"] {
            let (mut model, rows) = fixture(fault);
            assert!(model.verify_scheduled_rows(&rows).is_err());
            assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
            assert!(model.batch.is_none());
            assert!(!model.events.iter().any(|event| event.starts_with("settle")));
        }
    }

    #[test]
    fn unequal_prefixes_commit_before_context_or_durable_publication() {
        let (mut model, rows) = fixture("");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(model.cursors, HashMap::from([(1, 9), (2, 10)]));
        assert_eq!(
            &model.events[3..],
            [
                "rollback:1",
                "rollback:2",
                "target:1:2",
                "target:2:1",
                "complete:[1, 2]",
                "append:1",
                "settle:1",
                "append:2",
                "settle:2"
            ]
        );
    }

    #[test]
    fn rejected_commit_order_retracts_the_entire_batch() {
        let (mut model, rows) = fixture("");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        assert!(
            model
                .commit_scheduled_rows(&[
                    ScheduledVerifyCommit { seq_id: 2, keep: 1 },
                    ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ])
                .is_err()
        );
        assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
        assert!(model.batch.is_none());
    }

    #[test]
    fn failed_owner_does_not_block_healthy_peer_commit_or_settlement() {
        for fault in ["rollback", "target", "append", "settle"] {
            let (mut model, rows) = fixture(fault);
            model.verify_scheduled_rows(&rows).unwrap().eval();
            let results = model
                .commit_scheduled_rows(&[
                    ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                    ScheduledVerifyCommit { seq_id: 2, keep: 1 },
                ])
                .unwrap();
            assert!(results[0].is_err(), "{fault}");
            assert!(results[1].is_ok(), "{fault}");
            assert_eq!(model.cursors[&2], 10);
            assert!(model.events.contains(&"discard:1".into()));
            assert!(model.events.contains(&"settle:2".into()));
            if fault != "settle" {
                assert!(!model.events.contains(&"settle:1".into()));
            }
        }
    }

    #[test]
    fn cancelled_owner_keeps_zero_and_never_publishes() {
        let (mut model, rows) = fixture("");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 0 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 10)]));
        assert!(model.events.contains(&"discard:1".into()));
        assert!(!model.events.contains(&"append:1".into()));
        assert!(!model.events.contains(&"settle:1".into()));
    }
    #[test]
    fn failed_target_completion_prevents_all_publication() {
        let (mut model, rows) = fixture("complete");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_err));
        assert!(
            !model
                .events
                .iter()
                .any(|event| event.starts_with("settle:") || event.starts_with("append:"))
        );
        assert!(model.events.contains(&"discard:1".into()));
        assert!(model.events.contains(&"discard:2".into()));
    }

    #[test]
    fn partition_verify_wave_groups_drops_lone_trailing_row_and_small_caps() {
        let rows = [10u32, 20, 30, 40, 50];
        assert!(partition_verify_wave_groups(&rows, 0, |_| true).is_empty());
        assert!(partition_verify_wave_groups(&rows, 1, |_| true).is_empty());
        assert!(partition_verify_wave_groups(&rows[..1], 4, |_| true).is_empty());
        assert_eq!(
            partition_verify_wave_groups(&rows, 4, |_| true),
            vec![vec![0, 1, 2, 3]]
        );
    }

    #[test]
    fn partition_verify_wave_groups_chunks_eligible_rows_preserving_indices() {
        let rows = [true, false, true, true, false, true, true, true];
        assert_eq!(
            partition_verify_wave_groups(&rows, 4, |&ok| ok),
            vec![vec![0, 2, 3, 5], vec![6, 7]]
        );
        assert_eq!(
            partition_verify_wave_groups(&rows, 3, |&ok| ok),
            vec![vec![0, 2, 3], vec![5, 6, 7]]
        );
        assert_eq!(
            partition_verify_wave_groups(&rows, 2, |&ok| ok),
            vec![vec![0, 2], vec![3, 5], vec![6, 7]]
        );
    }

    #[test]
    fn validate_scheduled_verify_row_isolates_mismatched_lane_while_healthy_peer_commits() {
        let (mut model, mut rows) = fixture("");
        // Desync lane 1's target frontier (`first_position` 7 vs actual cursor 5).
        model.cursors.insert(1, 5);

        let err = model
            .validate_scheduled_verify_row(&rows[0])
            .expect_err("mismatched frontier must fail pre-validation");
        assert!(
            err.reason
                .contains("scheduled verifier target frontier mismatch"),
            "{}",
            err.reason
        );
        assert!(
            model.validate_scheduled_verify_row(&rows[1]).is_ok(),
            "healthy peer row must pass pre-validation"
        );

        // Also check empty tokens and missing frontier.
        let mut empty_row = ScheduledVerifyRow {
            seq_id: 2,
            first_position: 9,
            tokens: Vec::new(),
            speculative: true,
        };
        assert!(model.validate_scheduled_verify_row(&empty_row).is_err());
        empty_row.seq_id = 999;
        empty_row.tokens = vec![1];
        assert!(model.validate_scheduled_verify_row(&empty_row).is_err());

        // Filter out the bad lane and verify + commit only the healthy peer.
        rows.retain(|row| model.validate_scheduled_verify_row(row).is_ok());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].seq_id, 2);

        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[ScheduledVerifyCommit { seq_id: 2, keep: 1 }])
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].is_ok());
        assert_eq!(model.cursors[&2], 10);
        assert_eq!(model.cursors[&1], 5, "bad lane was never touched");
        assert!(model.events.contains(&"settle:2".into()));
        assert!(!model.events.contains(&"record:1".into()));
    }

    #[test]
    fn device_verify_records_placeholders_patches_and_commits_cleanly() {
        let (mut model, mut rows) = fixture("");
        // Lane 1 uses device draft IDs [11, 12] with placeholder zeros in `rows[0].tokens[1..]`.
        rows[0].tokens = vec![10, 0, 0];
        let dev1 = MxArray::from_int32(&[11, 12], &[2]).unwrap();
        let argmax = model
            .verify_scheduled_rows_device(&rows, &[Some(&dev1), None], true)
            .unwrap();
        assert_eq!(argmax.to_int32().unwrap().as_ref(), &[10, 11, 12, 20, 21]);
        // Lane 1 must have recorded u32::MAX placeholders; lane 2 recorded real host tokens.
        assert_eq!(
            model.recorded_tokens[&1],
            vec![u32::MAX, u32::MAX, u32::MAX]
        );
        assert_eq!(model.recorded_tokens[&2], vec![20, 21]);
        // Patch lane 1 with real verified tokens before commit.
        model
            .patch_scheduled_verify_tokens(1, &[10, 11, 12])
            .unwrap();
        assert_eq!(model.recorded_tokens[&1], vec![10, 11, 12]);
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(model.recorded_tokens[&1], vec![10, 11]);
        assert_eq!(model.recorded_tokens[&2], vec![20]);
        assert!(model.events.contains(&"forward_device:greedy=true".into()));
        assert!(model.events.contains(&"patch:1".into()));
        assert!(model.events.contains(&"on_patch:1".into()));
    }

    #[test]
    fn device_verify_unpatched_keep_positive_fails_while_keep_zero_rolls_back() {
        let (mut model, mut rows) = fixture("");
        rows[0].tokens = vec![10, 0, 0];
        rows[1].tokens = vec![20, 0];
        let dev1 = MxArray::from_int32(&[11, 12], &[2]).unwrap();
        let dev2 = MxArray::from_int32(&[21], &[1]).unwrap();
        model
            .verify_scheduled_rows_device(&rows, &[Some(&dev1), Some(&dev2)], false)
            .unwrap()
            .eval();
        // Leave lane 1 unpatched with keep=2 (must refuse and rollback to 0!),
        // and leave lane 2 unpatched with keep=0 (must rollback cleanly and return Ok!).
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 0 },
            ])
            .unwrap();
        assert!(
            results[0].is_err(),
            "unpatched device row with keep > 0 must be refused"
        );
        assert!(
            results[1].is_ok(),
            "unpatched device row with keep = 0 must rollback cleanly"
        );
        assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
        assert!(model.recorded_tokens[&1].is_empty());
        assert!(model.recorded_tokens[&2].is_empty());
    }

    #[test]
    fn failed_forward_synchronizes_gpu_before_retracting_kv_tickets() {
        // Host path (`verify_scheduled_rows` delegates to `verify_scheduled_rows_device`).
        {
            mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            let (mut model, rows) = fixture("forward");
            assert!(model.verify_scheduled_rows(&rows).is_err());
            assert_eq!(model.forward_sync_count, Some(0));
            assert_eq!(
                mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "verify_scheduled_rows forward error must call synchronize() once"
            );
            assert_eq!(model.rollback_sync_counts.len(), 2);
            assert!(
                model.rollback_sync_counts.iter().all(|&count| count >= 1),
                "synchronize() must run BEFORE retract_verify_batch rolls back any KV ticket: {:?}",
                model.rollback_sync_counts
            );
            assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
            assert!(model.batch.is_none());
        }

        // Device-ID / greedy-argmax path (`verify_scheduled_rows_device`).
        {
            mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            let (mut model, mut rows) = fixture("forward");
            rows[0].tokens = vec![10, 0, 0];
            let dev1 = MxArray::from_int32(&[11, 12], &[2]).unwrap();
            assert!(
                model
                    .verify_scheduled_rows_device(&rows, &[Some(&dev1), None], true)
                    .is_err()
            );
            assert_eq!(model.forward_sync_count, Some(0));
            assert_eq!(
                mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "verify_scheduled_rows_device forward error must call synchronize() once"
            );
            assert_eq!(model.rollback_sync_counts.len(), 2);
            assert!(
                model.rollback_sync_counts.iter().all(|&count| count >= 1),
                "synchronize() must run BEFORE retract_verify_batch rolls back any KV ticket: {:?}",
                model.rollback_sync_counts
            );
            assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
            assert!(model.batch.is_none());
        }
    }
}
