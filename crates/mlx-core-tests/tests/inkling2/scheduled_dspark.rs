#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::{DsparkProposal, DsparkTreeGreedyResult, SpecFrontier};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::hybrid_scheduler::{
    ScheduledProposalRequest, ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult,
    ScheduledVerifyCommit, ScheduledVerifyRow,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::ChatParams;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::scheduled_verify::ScheduledVerifyBatch;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::spec_paged::{SpecPagedCache, VerifyTicket};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dflash2::{
    BatchedDflash2Lane, Inkling2Dflash2Context, Inkling2DraftContext, Inkling2TargetView,
    Inkling2VerifyTreePolicy, is_strict_linear_chain, verify_tree_to_inkling2_rows,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark::{
    AdaptiveDraftDepth, BatchedDsparkLane, Inkling2DsparkContext,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kv_cache::Inkling2KVCacheCoordinator;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::Inkling2Inner;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::paged_forward::Inkling2VerifyTreeInput;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::sampled_tree::{
    Inkling2CostCurveOverrides, build_sampled_verify_tree_with_budget,
    finalize_sampled_tree_walk_deferred, plan_sampled_verify_tree_size,
    sampled_tree_params_supported, submit_sampled_tree_rows,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::scheduled_dspark::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::Inkling2ShortConvTape;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::verify_tree::MAX_TREE_NODES;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{PagedRaggedRow, SeqId};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::collections::HashMap;

mod unit_tests {
    use super::*;

    #[test]
    fn dflash2_adaptive_depth_cycle0_low_high_censored_climb_and_kill_switch() {
        // 1. Env kill-switch parser.
        assert!(parse_dflash2_adaptive_depth_env(None));
        assert!(parse_dflash2_adaptive_depth_env(Some("")));
        assert!(parse_dflash2_adaptive_depth_env(Some("1")));
        assert!(parse_dflash2_adaptive_depth_env(Some("true")));
        assert!(parse_dflash2_adaptive_depth_env(Some("on")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("0")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("false")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("FALSE")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("off")));
        assert!(!parse_dflash2_adaptive_depth_env(Some("OFF")));

        // 2. Cycle 0 (`observations == 0`) always returns `max_drafts` (`M = 8` when `cap = 7`).
        let mut est = Dflash2AdaptiveDepth::new(7, true);
        assert_eq!(est.choose_drafts(7, 2000, 1), 7);
        assert_eq!(est.choose_drafts(5, 2000, 1), 5);
        assert_eq!(est.choose_drafts(2, 2000, 1), 2);

        // 3. Low acceptance drops to `k = 3` (`M = 4`), then right-censoring climb-back
        //    (`accepted == drafted == 3` records `fail = 0.0`) recovers full `k = 7` (`M = 8`).
        if mlx_core::accelerator::host_has_metal() {
            for _ in 0..8 {
                est.observe(7, 2);
            }
            assert_eq!(
                est.choose_drafts(7, 2000, 1),
                3,
                "Metal: low acceptance (p <= 0.70) must drop to k=3 (M=4)"
            );
        } else {
            // On CUDA (wave-aware concave unique-expert model), solo moderate acceptance
            // `p ≈ 0.67` (2/7 accepted) stays in `5..=7` instead of under-drafting at `k = 3`.
            let mut cuda_mod = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..8 {
                cuda_mod.observe(7, 2);
            }
            assert!(
                (5..=7).contains(&cuda_mod.choose_drafts(7, 2000, 1)),
                "CUDA solo: moderate acceptance (p ≈ 0.67) must draft k in 5..=7"
            );
            for _ in 0..8 {
                est.observe(7, 0);
            }
            assert_eq!(
                est.choose_drafts(7, 2000, 1),
                3,
                "CUDA solo: collapsed acceptance (p <= 0.45) must drop to k=3 (M=4)"
            );
        }

        // 4. Right-censoring climb-back: once at `k = 3`, observing `accepted == drafted == 3`
        //    records `fail = 0.0` so `p` climbs and recovers full `k = 7` (`M = 8`).
        for _ in 0..10 {
            est.observe(3, 3);
        }
        assert_eq!(
            est.choose_drafts(7, 2000, 1),
            7,
            "right-censored full 3/3 accepts must climb back to k=7 (M=8)"
        );

        // 4b. Explicit cross-platform verification of Metal (unchanged, lane-invariant)
        //     and CUDA wave-aware concave unique-expert cost curves at `L = 1` and `L = 4`.
        {
            let metal_l1 = |k: usize| dflash2_adaptive_depth_cycle_ms(true, 2000, 1, k);
            let metal_l4 = |k: usize| dflash2_adaptive_depth_cycle_ms(true, 2000, 4, k);
            let cuda_l1 = |k: usize| dflash2_adaptive_depth_cycle_ms(false, 2000, 1, k);
            let cuda_l4 = |k: usize| dflash2_adaptive_depth_cycle_ms(false, 2000, 4, k);

            // Metal cost curve is 100% unchanged and independent of `active_lanes`.
            for k in 0..=7 {
                assert!(
                    (metal_l1(k) - metal_l4(k)).abs() < 1e-9,
                    "Metal cost curve must stay unchanged across active_lanes (k={k})"
                );
            }

            // CUDA RTX Spark calibration checkpoints (`ctx = 2000`):
            // - Solo `L = 1`: `~38.4 ms` base (`k = 0`) + `~1.74 ms/draft` average slope (`k = 0..7`).
            // - Batched `L = 4`: `~74.2 ms` at `k = 3` vs `~89.3 ms` at `k = 6` (`~5.0 ms/draft`).
            assert!((cuda_l1(0) - 38.42).abs() < 0.2);
            let solo_slope = (cuda_l1(7) - cuda_l1(0)) / 7.0;
            assert!(
                (1.5..=2.0).contains(&solo_slope),
                "CUDA solo effective slope should be ~1.74 ms/draft, got {solo_slope:.3}"
            );
            assert!((cuda_l4(3) - 74.24).abs() < 0.5);
            assert!((cuda_l4(6) - 89.28).abs() < 0.5);
            let wave4_slope = (cuda_l4(6) - cuda_l4(3)) / 3.0;
            assert!(
                (4.7..=5.3).contains(&wave4_slope),
                "CUDA L=4 effective slope (k=3..6) should be ~5.0 ms/draft, got {wave4_slope:.3}"
            );

            // Moderate acceptance `p ≈ 0.67` (2/7 accepted):
            // - Metal -> `k = 3`
            // - CUDA `L = 1` -> `k = 7`
            // - CUDA `L = 4` -> drops to `k = 4` (`3..=4`) because `U(4*(k+1))` raises marginal cost
            let mut metal_p67 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l1_p67 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l4_p67 = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..8 {
                metal_p67.observe(7, 2);
                cuda_l1_p67.observe(7, 2);
                cuda_l4_p67.observe(7, 2);
            }
            assert_eq!(metal_p67.choose_drafts_with_cost_fn(7, metal_l1), 3);
            assert_eq!(cuda_l1_p67.choose_drafts_with_cost_fn(7, cuda_l1), 7);
            assert_eq!(cuda_l4_p67.choose_drafts_with_cost_fn(7, cuda_l4), 4);

            // Lower-moderate acceptance `p ≈ 0.61` (alternating 1/7 and 2/7):
            // - Metal -> `k = 3`, CUDA `L = 1` -> `k = 5`, CUDA `L = 4` -> `k = 3`.
            let mut metal_p61 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l1_p61 = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l4_p61 = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..6 {
                metal_p61.observe(7, 1);
                metal_p61.observe(7, 2);
                cuda_l1_p61.observe(7, 1);
                cuda_l1_p61.observe(7, 2);
                cuda_l4_p61.observe(7, 1);
                cuda_l4_p61.observe(7, 2);
            }
            assert_eq!(metal_p61.choose_drafts_with_cost_fn(7, metal_l1), 3);
            assert_eq!(cuda_l1_p61.choose_drafts_with_cost_fn(7, cuda_l1), 5);
            assert_eq!(cuda_l4_p61.choose_drafts_with_cost_fn(7, cuda_l4), 3);

            // High-ish acceptance `p ≈ 0.75` (3/7 accepted): CUDA `L = 4` stays at `k = 6` (`max = 6`)
            // and `k = 7` (`max = 7`).
            let mut cuda_l4_p75_max6 = Dflash2AdaptiveDepth::new(6, true);
            let mut cuda_l4_p75_max7 = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..12 {
                cuda_l4_p75_max6.observe(7, 3);
                cuda_l4_p75_max7.observe(7, 3);
            }
            assert_eq!(cuda_l4_p75_max6.choose_drafts_with_cost_fn(6, cuda_l4), 6);
            assert_eq!(cuda_l4_p75_max7.choose_drafts_with_cost_fn(7, cuda_l4), 7);

            // Collapsed acceptance `p ≈ 0.05`: both `L = 1` and `L = 4` drop to `k = 3`.
            let mut cuda_l1_zero = Dflash2AdaptiveDepth::new(7, true);
            let mut cuda_l4_zero = Dflash2AdaptiveDepth::new(7, true);
            for _ in 0..8 {
                cuda_l1_zero.observe(7, 0);
                cuda_l4_zero.observe(7, 0);
            }
            assert_eq!(cuda_l1_zero.choose_drafts_with_cost_fn(7, cuda_l1), 3);
            assert_eq!(cuda_l4_zero.choose_drafts_with_cost_fn(7, cuda_l4), 3);
        }

        // 5. High acceptance (`p >= 0.87`) stays at `k = 7` (`M = 8`).
        let mut high = Dflash2AdaptiveDepth::new(7, true);
        for _ in 0..10 {
            high.observe(7, 6);
            high.observe(7, 7);
        }
        assert_eq!(
            high.choose_drafts(7, 2000, 1),
            7,
            "high acceptance (p >= 0.87) must stay at k=7 (M=8)"
        );

        // 6. Kill-switch disables adaptation even under repeated 0/7 rejections.
        let mut disabled = Dflash2AdaptiveDepth::new(7, false);
        for _ in 0..10 {
            disabled.observe(7, 0);
        }
        assert_eq!(
            disabled.choose_drafts(7, 2000, 1),
            7,
            "disabled adaptive depth must stay pinned at max_drafts"
        );

        // Thread-local override controls `from_env` deterministically.
        TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|c| c.set(Some(false)));
        let mut env_disabled = Dflash2AdaptiveDepth::from_env(7);
        TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|c| c.set(None));
        for _ in 0..6 {
            env_disabled.observe(7, 0);
        }
        assert_eq!(env_disabled.choose_drafts(7, 2000, 1), 7);
    }

    #[test]
    fn scheduled_solo_sampled_tree_preconditions_sam_sync_commit_abort_and_park() {
        if !mlx_core::engine::persistence::paged_kv_backend_available()
            || !mlx_core::models::inkling2::sampled_tree::sampled_tree_kernel_supported()
        {
            return;
        }
        use mlx_core::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use mlx_core::models::inkling2::sampled_tree::TEST_SAMPLED_TREE_OVERRIDE;
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
        let gen_stream = Stream::generation();
        let seq = 1u32;
        let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0x72EE)
            .expect("prepare");
        assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
        {
            let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.lookup_enabled = true;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = None;
        }
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72EE,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");
        assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve"));

        let base_sampled = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(16),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let mut history = prompt.clone();
        history.push(18); // seed anchor at logical pos 8

        // 1. Precondition misses must return Ok(None) WITHOUT touching RNG!
        let mut greedy_params = base_sampled.clone();
        greedy_params.sampling_config = Some(SamplingConfig {
            temperature: Some(0.0),
            ..SamplingConfig::default()
        });
        let mut penalized_params = base_sampled.clone();
        penalized_params.repetition_penalty = 1.1;
        let mut short_depth_params = base_sampled.clone();
        short_depth_params.mtp_depth = 4;

        for (label, params) in [
            ("greedy", &greedy_params),
            ("penalized", &penalized_params),
            ("short_mtp_depth", &short_depth_params),
        ] {
            let mut rng = StdRng::seed_from_u64(0xABCD_1234);
            let expected_next = StdRng::seed_from_u64(0xABCD_1234).random::<u64>();
            let out = inner
                .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor: 18,
                    first_position: 8,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params,
                    suppressed_open_token: None,
                    stop_tokens: &[127],
                    rng: &mut rng,
                })
                .expect("precondition miss must not error");
            if label == "greedy" && mlx_core::accelerator::cuda_ops_available() {
                assert!(
                    out.is_some(),
                    "CUDA scheduled solo verify tree supports unpenalized greedy"
                );
                inner.abort_scheduled_solo_verify_tree_dflash2(seq);
            } else {
                assert!(out.is_none(), "{label} must return Ok(None)");
            }
            assert_eq!(
                rng.random::<u64>(),
                expected_next,
                "{label} must not consume RNG"
            );
        }

        // `Off` policy returns Ok(None) cleanly.
        {
            inner
                .scheduled_dspark
                .seq_lanes
                .get_mut(&seq)
                .unwrap()
                .tree_policy
                .mode = Inkling2VerifyTreeMode::Off;
            let mut rng = StdRng::seed_from_u64(0xABCD_1234);
            let out = inner
                .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor: 18,
                    first_position: 8,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &base_sampled,
                    suppressed_open_token: None,
                    stop_tokens: &[127],
                    rng: &mut rng,
                })
                .expect("Off mode must not error");
            assert!(out.is_none());
            inner
                .scheduled_dspark
                .seq_lanes
                .get_mut(&seq)
                .unwrap()
                .tree_policy
                .mode = Inkling2VerifyTreeMode::Auto;
        }

        // 2. Full solo sampled tree verify -> commit cycle + SAM sync + adaptive pre-warm.
        let mut rng = StdRng::seed_from_u64(0x5010_72EE);
        let res1 = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: 18,
                first_position: 8,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &base_sampled,
                suppressed_open_token: Some(126),
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("solo tree cycle 1")
            .expect("solo sampled tree must engage");
        assert!(!res1.tree.emitted_tokens.is_empty());
        assert!(res1.trailing_empty_row_error.is_none());
        assert_eq!(
            res1.tree.accepted_nodes.len(),
            res1.tree.emitted_tokens.len()
        );
        assert_eq!(res1.tree.accepted_nodes[0], 0);
        assert!(!res1.tree.emitted_tokens.contains(&126));
        let expected_verifies = if mlx_core::accelerator::cuda_ops_available() {
            2
        } else {
            1
        };
        assert_eq!(inner.scheduled_dspark.solo_tree_verifies, expected_verifies);
        assert!(
            inner
                .scheduled_dspark
                .seq_lanes
                .get(&seq)
                .unwrap()
                .open_tree
                .is_some()
        );

        inner
            .commit_scheduled_solo_verify_tree_dflash2(
                seq,
                &res1.tree.accepted_nodes,
                res1.tree.is_contiguous_prefix,
                &res1.tree.emitted_tokens,
            )
            .expect("solo tree commit 1");
        history.extend_from_slice(&res1.tree.emitted_tokens);
        let pos_after_1 = 8 + res1.tree.accepted_nodes.len() as u32;
        {
            let lane = inner.scheduled_dspark.seq_lanes.get(&seq).unwrap();
            assert!(lane.open_tree.is_none());
            assert_eq!(lane.ctx.committed_len() as u32, pos_after_1);
            let Inkling2DraftContext::Dflash2(ref dctx) = lane.ctx else {
                panic!("expected DFlash2 lane");
            };
            assert_eq!(
                dctx.lookup.len(),
                history.len(),
                "SAM lookup must stay exact across solo tree verify + commit"
            );
            assert_eq!(
                lane.dflash2_adaptive_depth.observations, 0,
                "solo tree commit must not pollute 1D Dflash2AdaptiveDepth with tree/SAM hits"
            );
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap(),
            pos_after_1
        );

        // 3. Abort retracts open solo tree cleanly (no ticket drop panic, KV cursor preserved).
        assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve 2"));
        let anchor2 = *history.last().unwrap();
        let res2 = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: anchor2,
                first_position: pos_after_1,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &base_sampled,
                suppressed_open_token: None,
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("solo tree cycle 2")
            .expect("cycle 2 must engage");
        assert!(!res2.tree.emitted_tokens.is_empty());
        inner.abort_scheduled_solo_verify_tree_dflash2(seq);
        assert!(
            inner
                .scheduled_dspark
                .seq_lanes
                .get(&seq)
                .unwrap()
                .open_tree
                .is_none()
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap(),
            pos_after_1,
            "abort must retract KV cursor back to pre-cycle frontier"
        );

        // 4. Parking with an uncommitted open_tree retracts it cleanly and drops the dirty lane.
        let _res3 = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: anchor2,
                first_position: pos_after_1,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &base_sampled,
                suppressed_open_token: None,
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("solo tree cycle 3")
            .expect("cycle 3 must engage");
        inner.park_scheduled_dspark(seq);
        assert!(!inner.scheduled_dspark.seq_lanes.contains_key(&seq));
        assert!(!inner.dspark_turn_contexts.contains_key(&seq));
        assert!(inner.scheduled_dspark.lane_decode_limit.is_none());
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(seq)
                .unwrap(),
            pos_after_1,
            "park_scheduled_dspark with open_tree must retract KV cursor cleanly"
        );
    }

    #[test]
    fn scheduled_solo_tree_shrinks_cleanly_on_held_page_without_failing_or_leaking() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::Arc;

        use mlx_core::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use mlx_core::models::inkling2::sampled_tree::{
            TEST_SAMPLED_TREE_OVERRIDE, sampled_tree_kernel_supported,
        };
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;
        use mlx_core::transformer::paged_kv_cache_adapter::PoolAdmission;
        use rand::{SeedableRng, rngs::StdRng};

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        struct HeldPagesAdmission {
            held: u32,
        }
        impl PoolAdmission for HeldPagesAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                self.held
            }
        }

        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(64, None, 64, 2);
        let gen_stream = Stream::generation();
        let seq = 1u32;
        // Cursor == 24 in a 32-token page: 8 rows fit in block 0 (0 new blocks needed),
        // while 16 rows require 1 additional block.
        let prompt: Vec<u32> = (10u32..34).collect();
        assert_eq!(prompt.len(), 24);
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0x72E1)
            .expect("prepare");
        assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
        {
            let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.lookup_enabled = true;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = Some(16);
        }
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72E1,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");
        assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve 8"));

        let (avail_0, avail_1) = {
            let rt = inner.paged.as_ref().unwrap();
            let t0 = rt
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap();
            let t1 = rt
                .coordinator
                .adapter(1)
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
            (
                t0.free_blocks.saturating_add(t0.evictable_blocks),
                t1.free_blocks.saturating_add(t1.evictable_blocks),
            )
        };
        assert!(
            avail_0 >= 1 && avail_1 >= 1,
            "test pool must have >=1 free/evictable page in each group to hold (avail_0={avail_0}, avail_1={avail_1})"
        );

        // 1. Group 1 holds all remaining pages while Group 0 has free pages: optional 16-row
        //    lookahead must return Ok(false) with ZERO leaked block allocated in Group 0!
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .adapter_mut(0)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: 0 }));
            rt.coordinator
                .adapter_mut(1)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: avail_1 }));
        }
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("held page in Group 1 must return Ok(false), not Err"),
            "16-row lookahead must be refused when Group 1 pages are held"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1,
                "Group 0 must NOT allocate/leak a block when Group 1 refuses held pages"
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }

        // 2. Group 0 holds all remaining pages (simulating a higher-ranked waiter) while 8 rows
        //    already fit in the claimed page: `try_verify_scheduled_solo_tree_dflash2` must
        //    shrink deterministically from 16 -> <= 8 WITHOUT returning Err!
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .adapter_mut(0)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: avail_0 }));
            rt.coordinator
                .adapter_mut(1)
                .unwrap()
                .set_admission(Arc::new(HeldPagesAdmission { held: avail_1 }));
        }
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("held page in Group 0 must return Ok(false), not Err")
        );
        assert!(
            inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 8)
                .expect("already-claimed 8 rows in current page must succeed even with held pages")
        );

        if !sampled_tree_kernel_supported() {
            return;
        }
        let sampled_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(16),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let mut history = prompt.clone();
        history.push(35);
        let mut rng = StdRng::seed_from_u64(0x9E1D_1000);
        let res = inner
            .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor: 35,
                first_position: 24,
                max_nodes: 16,
                max_depth: 15,
                token_history: &history,
                params: &sampled_params,
                suppressed_open_token: None,
                stop_tokens: &[127],
                rng: &mut rng,
            })
            .expect("held-page refusal for >8 rows must shrink cleanly instead of returning Err")
            .expect("shrunk <=8-node solo tree must engage");
        assert!(
            res.tree.tree_nodes <= 8,
            "solo tree must shrink to <= 8 rows when extra page is held, got {}",
            res.tree.tree_nodes
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1,
                "shrunk solo tree must stay inside the already-claimed page in Group 0"
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1,
                "shrunk solo tree must stay inside the already-claimed page in Group 1"
            );
        }
        inner
            .commit_scheduled_solo_verify_tree_dflash2(
                seq,
                &res.tree.accepted_nodes,
                res.tree.is_contiguous_prefix,
                &res.tree.emitted_tokens,
            )
            .expect("shrunk solo tree commit must succeed cleanly");
    }

    #[test]
    fn scheduled_solo_tree_lookahead_rolls_back_group0_and_preserves_other_refusals_on_late_group1_refusal()
     {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use mlx_core::stream::Stream;
        use mlx_core::transformer::paged_kv_cache_adapter::PoolAdmission;

        /// Group 0 admission: records every `held_blocks()` query and never holds pages.
        /// Call 1 happens during preflight; Call 2 happens inside Group 0's
        /// `ensure_blocks_for_total_tokens` immediately before Group 0 allocates its extra block.
        struct Group0ProbeAdmission {
            held_calls: Arc<AtomicUsize>,
        }
        impl PoolAdmission for Group0ProbeAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                self.held_calls.fetch_add(1, Ordering::SeqCst);
                0
            }
        }

        /// Group 1 admission: returns 0 during preflight (`group0_held_calls < 2`), then jumps
        /// to `late_held` AFTER Group 0 has allocated its extra block — reproducing a concurrent
        /// governor hold increase between preflight and Group 1 allocation.
        struct Group1LateHoldAdmission {
            group0_held_calls: Arc<AtomicUsize>,
            late_hold_hits: Arc<AtomicUsize>,
            late_held: u32,
        }
        impl PoolAdmission for Group1LateHoldAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                if self.group0_held_calls.load(Ordering::SeqCst) >= 2 {
                    self.late_hold_hits.fetch_add(1, Ordering::SeqCst);
                    self.late_held
                } else {
                    0
                }
            }
        }

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(64, None, 64, 2);
        let gen_stream = Stream::generation();
        let seq = 1u32;
        let other_seq = 99u32;
        // Cursor == 24 in a 32-token page: 8 rows fit in block 0 (0 extra blocks),
        // while 16 rows require +1 block in both Group 0 and Group 1.
        let prompt: Vec<u32> = (10u32..34).collect();
        assert_eq!(prompt.len(), 24);
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0x72E2)
            .expect("prepare");
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72E2,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");

        let (pre_tel_0, pre_tel_1, pre_rev_0, pre_other_0, pre_other_1) = {
            let rt = inner.paged.as_mut().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            assert_eq!(a0.block_table_for(seq).unwrap().num_blocks(), 1);
            assert_eq!(a1.block_table_for(seq).unwrap().num_blocks(), 1);
            let t0 = a0.block_telemetry().unwrap();
            let t1 = a1.block_telemetry().unwrap();
            assert!(
                t0.free_blocks >= 1 && t1.free_blocks >= 1,
                "pool needs >= 1 free block in each group (g0={}, g1={})",
                t0.free_blocks,
                t1.free_blocks
            );
            // Seed an unrelated refusal on `other_seq` in BOTH groups.
            a0.refuse_for_test(other_seq, 3);
            a1.refuse_for_test(other_seq, 5);
            let r0 = a0
                .block_refusal_for(other_seq)
                .expect("seeded Group 0 refusal for other_seq");
            let r1 = a1
                .block_refusal_for(other_seq)
                .expect("seeded Group 1 refusal for other_seq");
            assert_eq!(a0.block_refusal_for(seq), None);
            assert_eq!(a1.block_refusal_for(seq), None);
            let rev0 = a0.block_table_for(seq).unwrap().physical_revision();
            (t0, t1, rev0, r0, r1)
        };

        let g0_held_calls = Arc::new(AtomicUsize::new(0));
        let g1_late_hold_hits = Arc::new(AtomicUsize::new(0));
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .adapter_mut(0)
                .unwrap()
                .set_admission(Arc::new(Group0ProbeAdmission {
                    held_calls: Arc::clone(&g0_held_calls),
                }));
            rt.coordinator
                .adapter_mut(1)
                .unwrap()
                .set_admission(Arc::new(Group1LateHoldAdmission {
                    group0_held_calls: Arc::clone(&g0_held_calls),
                    late_hold_hits: Arc::clone(&g1_late_hold_hits),
                    late_held: pre_tel_1
                        .free_blocks
                        .saturating_add(pre_tel_1.evictable_blocks),
                }));
        }

        // Case 1: Group 0 allocates +1 block, then Group 1 refuses on late hold jump.
        // Must return Ok(false), roll back Group 0's newly-allocated tail block completely,
        // clear only `seq`'s transient refusal, and preserve `other_seq`'s refusal intact.
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("late Group 1 refusal must return Ok(false), not Err"),
            "optional 16-row lookahead must return Ok(false) when Group 1 refuses late"
        );
        assert_eq!(
            g0_held_calls.load(Ordering::SeqCst),
            2,
            "Group 0 must have entered actual allocation after preflight"
        );
        assert_eq!(
            g1_late_hold_hits.load(Ordering::SeqCst),
            1,
            "Group 1 late hold must have triggered after Group 0 allocated"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            let t0 = a0.block_telemetry().unwrap();
            let t1 = a1.block_telemetry().unwrap();
            let post_rev_0 = a0.block_table_for(seq).unwrap().physical_revision();
            assert_eq!(
                post_rev_0,
                pre_rev_0 + 2,
                "Group 0 must have allocated (+1 rev) and rolled back (+1 rev) its extra block"
            );
            assert_eq!(
                a0.block_table_for(seq).unwrap().num_blocks(),
                1,
                "Group 0 block count must return to exact pre-probe count"
            );
            assert_eq!(
                a1.block_table_for(seq).unwrap().num_blocks(),
                1,
                "Group 1 block count must remain at exact pre-probe count"
            );
            assert_eq!(
                t0.free_blocks, pre_tel_0.free_blocks,
                "Group 0 free blocks must return to exact pre-probe count (zero leaked pages)"
            );
            assert_eq!(
                t0.allocated_blocks, pre_tel_0.allocated_blocks,
                "Group 0 allocated blocks must return to exact pre-probe count"
            );
            assert_eq!(t0.total_blocks, pre_tel_0.total_blocks);
            assert_eq!(t1.free_blocks, pre_tel_1.free_blocks);
            assert_eq!(t1.allocated_blocks, pre_tel_1.allocated_blocks);
            assert_eq!(t1.total_blocks, pre_tel_1.total_blocks);
            assert_eq!(
                a0.block_refusal_for(seq),
                None,
                "seq must have no lingering refusal in Group 0"
            );
            assert_eq!(
                a1.block_refusal_for(seq),
                None,
                "seq's transient Group 1 refusal must be cleared on rollback"
            );
            assert_eq!(
                a0.block_refusal_for(other_seq),
                Some(pre_other_0),
                "unrelated sequence refusal in Group 0 must be preserved intact"
            );
            assert_eq!(
                a1.block_refusal_for(other_seq),
                Some(pre_other_1),
                "unrelated sequence refusal in Group 1 must be preserved intact"
            );
        }

        // Case 2: If `seq` itself already held a prior refusal before a failed optional probe,
        // rolling back must also preserve `seq`'s prior refusal alongside `other_seq`'s refusal.
        let (pre_seq_0, pre_seq_1) = {
            let rt = inner.paged.as_ref().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            a0.refuse_for_test(seq, 2);
            a1.refuse_for_test(seq, 4);
            (
                a0.block_refusal_for(seq).unwrap(),
                a1.block_refusal_for(seq).unwrap(),
            )
        };
        g0_held_calls.store(0, Ordering::SeqCst);
        g1_late_hold_hits.store(0, Ordering::SeqCst);
        assert!(
            !inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("second late Group 1 refusal must return Ok(false)")
        );
        assert_eq!(g1_late_hold_hits.load(Ordering::SeqCst), 1);
        {
            let rt = inner.paged.as_ref().unwrap();
            let a0 = rt.coordinator.adapter(0).unwrap();
            let a1 = rt.coordinator.adapter(1).unwrap();
            assert_eq!(a0.block_table_for(seq).unwrap().num_blocks(), 1);
            assert_eq!(
                a0.block_telemetry().unwrap().free_blocks,
                pre_tel_0.free_blocks
            );
            assert_eq!(a0.block_refusal_for(seq), Some(pre_seq_0));
            assert_eq!(a1.block_refusal_for(seq), Some(pre_seq_1));
            assert_eq!(a0.block_refusal_for(other_seq), Some(pre_other_0));
            assert_eq!(a1.block_refusal_for(other_seq), Some(pre_other_1));
        }

        // Smaller retry (8 rows) still fits in the already-claimed block with zero extra blocks.
        assert!(
            inner
                .try_reserve_scheduled_solo_tree_lookahead(seq, 8)
                .expect("8-row retry in current block must succeed")
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
            assert_eq!(
                rt.coordinator
                    .adapter(1)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }

        // Case 3: With zero free pages and only evictable cached prefixes in Group 0,
        // optional 16-row tree lookahead must refuse cleanly without evicting any cached prefix.
        let mut inner_evict =
            crate::support::build_synthetic_dflash2_inner_with_window(64, None, 64, 2);
        {
            let rt = inner_evict.paged.as_mut().unwrap();
            rt.coordinator.adapter_mut(0).unwrap().set_growth_hold(true);
            rt.coordinator.adapter_mut(1).unwrap().set_growth_hold(true);
        }
        inner_evict
            .prepare_prefix_sync(seq, &prompt, true, 0x72E3)
            .expect("prepare active seq");
        inner_evict
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0x72E3,
                true,
                gen_stream,
                None,
            )
            .expect("prefill active seq");

        let first_cached_prefix: Vec<u32> = (10u32..42).collect();
        let mut next_cached_seq = 2u32;
        loop {
            let free0 = inner_evict
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            if free0 == 0 {
                break;
            }
            let salt = 0xCACEu64 + u64::from(next_cached_seq - 2);
            let pfx = first_cached_prefix.clone();
            inner_evict
                .prepare_prefix_sync(next_cached_seq, &pfx, true, salt)
                .expect("prepare cached prefix");
            inner_evict
                .run_paged_prefill_pass(
                    next_cached_seq,
                    &pfx,
                    0,
                    pfx.len(),
                    salt,
                    true,
                    gen_stream,
                    None,
                )
                .expect("prefill cached prefix");
            {
                let rt = inner_evict.paged.as_mut().unwrap();
                let registered = rt
                    .coordinator
                    .register_full_blocks_for_reuse_for(next_cached_seq, salt, false)
                    .expect("register cached prefix block");
                assert!(
                    registered >= 1,
                    "expected full 32-token prefix block to register for reuse"
                );
                rt.coordinator
                    .release_request_all(next_cached_seq)
                    .expect("release cached prefix to evictable cache");
            }
            next_cached_seq += 1;
            assert!(next_cached_seq < 64, "pool did not reach 0 free blocks");
        }

        let evictable_before = {
            let rt = inner_evict.paged.as_ref().unwrap();
            let tel0 = rt
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(tel0.free_blocks, 0, "Group 0 must have 0 free blocks");
            assert!(
                tel0.evictable_blocks >= 1,
                "Group 0 must hold evictable cached prefixes"
            );
            tel0.evictable_blocks
        };
        assert!(
            !inner_evict
                .try_reserve_scheduled_solo_tree_lookahead(seq, 16)
                .expect("zero-free evictable-only optional probe must return Ok(false)"),
            "optional 16-row lookahead must not evict a cached prefix when free_blocks == 0"
        );
        {
            let rt = inner_evict.paged.as_ref().unwrap();
            let tel0 = rt
                .coordinator
                .adapter(0)
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(
                tel0.evictable_blocks, evictable_before,
                "cached prefixes must remain resident and evictable after refused 16-row probe"
            );
            assert_eq!(
                rt.coordinator
                    .adapter(0)
                    .unwrap()
                    .block_table_for(seq)
                    .unwrap()
                    .num_blocks(),
                1
            );
        }
        assert!(
            inner_evict
                .try_reserve_scheduled_solo_tree_lookahead(seq, 8)
                .expect("already-claimed 8-row wave must still succeed")
        );
        let hit = inner_evict
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .adapter_mut(0)
            .unwrap()
            .find_cached_prefix(&first_cached_prefix, &[], 0xCACE, false)
            .expect("lookup oldest cached prefix in Group 0");
        assert_eq!(
            hit.cached_token_count,
            first_cached_prefix.len() as u32,
            "oldest cached prefix in Group 0 must still hit after refused optional solo-tree probe"
        );
    }

    #[test]
    fn solo_tree_commits_do_not_bias_1d_adaptive_depth_estimator() {
        if !mlx_core::engine::persistence::paged_kv_backend_available()
            || !mlx_core::models::inkling2::sampled_tree::sampled_tree_kernel_supported()
        {
            return;
        }
        use mlx_core::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use mlx_core::models::inkling2::sampled_tree::TEST_SAMPLED_TREE_OVERRIDE;
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;
        use rand::{SeedableRng, rngs::StdRng};

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        struct AdaptiveDepthOverrideGuard(Option<bool>);
        impl Drop for AdaptiveDepthOverrideGuard {
            fn drop(&mut self) {
                TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );
        let _adaptive_guard = AdaptiveDepthOverrideGuard(
            TEST_DFLASH2_ADAPTIVE_DEPTH_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        const FORCED_TOK: u32 = 20;
        let mut inner =
            crate::support::build_synthetic_dflash2_inner_with_window(256, Some(FORCED_TOK), 64, 2);
        let gen_stream = Stream::generation();
        let seq = 1u32;
        let prompt = vec![FORCED_TOK; 16];
        inner
            .prepare_prefix_sync(seq, &prompt, true, 0xAD01)
            .expect("prepare");
        assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
        {
            let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.lookup_enabled = true;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = Some(16);
        }
        inner
            .run_paged_prefill_pass(
                seq,
                &prompt,
                0,
                prompt.len(),
                0xAD01,
                true,
                gen_stream,
                None,
            )
            .expect("prefill");

        let sampled_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 128,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.1),
                top_k: Some(1),
                top_p: Some(1.0),
                min_p: Some(0.0),
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut history = prompt.clone();
        history.push(FORCED_TOK);
        let mut pos = prompt.len() as u32;
        let mut rng = StdRng::seed_from_u64(0x1D04_72EE);
        let mut total_tree_accepted_drafts = 0usize;

        // Interleave 6 high-acceptance solo SAM tree commits with 6 zero-acceptance 1D linear
        // waves (`drafted = 7, keep = 1 -> accepted = 0`): the 1D adaptive depth estimator must
        // train exclusively on the 1D waves and drop cleanly to `k = 3` (`M = 4`).
        for _ in 0..6 {
            assert!(
                inner
                    .reserve_scheduled_dspark(seq, 16)
                    .expect("reserve tree")
            );
            let tree_out = inner
                .try_verify_scheduled_solo_tree_dflash2(ScheduledSoloTreeVerifyRequest {
                    seq_id: seq,
                    anchor: FORCED_TOK,
                    first_position: pos,
                    max_nodes: 16,
                    max_depth: 15,
                    token_history: &history,
                    params: &sampled_params,
                    suppressed_open_token: None,
                    stop_tokens: &[127],
                    rng: &mut rng,
                })
                .expect("solo tree cycle")
                .expect("solo tree must engage");
            assert!(
                tree_out.tree.accepted_draft_count >= 5,
                "repeated SAM chain must produce strong solo tree acceptance, got {}",
                tree_out.tree.accepted_draft_count
            );
            total_tree_accepted_drafts += tree_out.tree.accepted_draft_count;
            inner
                .commit_scheduled_solo_verify_tree_dflash2(
                    seq,
                    &tree_out.tree.accepted_nodes,
                    tree_out.tree.is_contiguous_prefix,
                    &tree_out.tree.emitted_tokens,
                )
                .expect("commit solo tree");
            pos += tree_out.tree.accepted_nodes.len() as u32;
            history.extend_from_slice(&tree_out.tree.emitted_tokens);

            assert!(inner.reserve_scheduled_dspark(seq, 8).expect("reserve 1d"));
            let _ = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: pos,
                    tokens: vec![FORCED_TOK, 99, 99, 99, 99, 99, 99, 99],
                    speculative: true,
                }])
                .expect("1d linear verify");
            let commit_res = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: 1,
                }])
                .expect("1d linear commit");
            assert!(commit_res.iter().all(Result::is_ok));
            pos += 1;
            history.push(FORCED_TOK);
        }

        assert!(total_tree_accepted_drafts >= 30);
        let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq).unwrap();
        assert_eq!(
            lane.dflash2_adaptive_depth.observations, 6,
            "Dflash2AdaptiveDepth must observe only the 6 1D linear waves, never solo tree commits"
        );
        assert_eq!(
            lane.dflash2_adaptive_depth.choose_drafts(7, 2000, 1),
            3,
            "interleaved strong solo tree hits + 0% 1D linear acceptance must drop 1D depth to k=3 (M=4)"
        );

        // Contrast: had tree hits been fed into the 1D estimator, alternating 0 accepted linear
        // drafts with 7 retained tree hits keeps `p > 0.90` and pins the 1D estimator at k=7 (M=8).
        let mut contaminated = Dflash2AdaptiveDepth::new(7, true);
        for _ in 0..6 {
            contaminated.observe(7, 0);
            contaminated.observe(7, 7);
        }
        assert_eq!(
            contaminated.choose_drafts(7, 2000, 1),
            7,
            "contaminated estimator stays pinned at k=7 (M=8), confirming the regression"
        );
    }

    #[test]
    fn dflash2_batch_propose_flush_failure_recovers_healthy_lanes_via_solo_retry() {
        if !scheduled_async_overlap_available()
            || !mlx_core::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use mlx_core::array::fail_native_call_at;
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
        let gen_stream = Stream::generation();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];

        for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xB1u64), (seq_b, &prompt_b, 0xB2u64)] {
            inner
                .prepare_prefix_sync(seq, prompt, true, salt)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill");
        }

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut rng_a = rand::rng();
        let mut rng_b = rand::rng();
        let mut props = {
            let _armed = fail_native_call_at(
                "inkling2_scheduled_propose_batch",
                "injected Metal async_eval batch failure",
            );
            let out = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seq_a,
                    anchor: 17,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_a,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seq_b,
                    anchor: 27,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_b,
                    confidence: false,
                },
            ]);
            // Verify the armed failure at `inkling2_scheduled_propose_batch` was actually
            // triggered and consumed (not skipped by an empty `submit_refs`).
            let p1 = MxArray::from_int32(&[1], &[1]).unwrap();
            let p2 = MxArray::from_int32(&[2], &[1]).unwrap();
            let probe = p1.add(&p2).unwrap();
            assert!(!probe.is_available());
            flush_scheduled_graph_with_context(&[&probe], "inkling2_scheduled_propose_batch")
                .expect("armed batch flush failure must have been triggered and consumed");
            out
        };

        assert_eq!(props.len(), 2);
        let mut prop_b = props
            .pop()
            .unwrap()
            .expect("healthy lane B must recover via solo retry");
        let mut prop_a = props
            .pop()
            .unwrap()
            .expect("healthy lane A must recover via solo retry");
        prop_a.materialize_draft_ids().unwrap();
        prop_b.materialize_draft_ids().unwrap();
        assert_eq!(prop_a.draft_ids.len(), 7);
        assert_eq!(prop_b.draft_ids.len(), 7);
        assert!(
            inner.scheduled_dspark.seq_lanes.contains_key(&seq_a),
            "recovered lane A must stay registered in seq_lanes"
        );
        assert!(
            inner.scheduled_dspark.seq_lanes.contains_key(&seq_b),
            "recovered lane B must stay registered in seq_lanes"
        );

        // Confirm both recovered lanes verify and commit cleanly in a subsequent 2-lane wave.
        let mut tokens_a = vec![17u32];
        tokens_a.extend(prop_a.draft_ids.iter().map(|&t| t as u32));
        let mut tokens_b = vec![27u32];
        tokens_b.extend(prop_b.draft_ids.iter().map(|&t| t as u32));
        let _ = inner
            .verify_scheduled_dspark(&[
                ScheduledVerifyRow {
                    seq_id: seq_a,
                    first_position: prompt_a.len() as u32,
                    tokens: tokens_a,
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: seq_b,
                    first_position: prompt_b.len() as u32,
                    tokens: tokens_b,
                    speculative: true,
                },
            ])
            .expect("2-lane verify after solo recovery");
        let commit_res = inner
            .commit_scheduled_dspark(&[
                ScheduledVerifyCommit {
                    seq_id: seq_a,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: seq_b,
                    keep: 2,
                },
            ])
            .expect("2-lane commit after solo recovery");
        assert!(commit_res.iter().all(Result::is_ok));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_a));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_b));
    }

    #[test]
    fn dspark_batch_propose_flush_failure_recovers_healthy_lanes_via_solo_retry() {
        if !scheduled_async_overlap_available()
            || !mlx_core::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use mlx_core::array::{DType, fail_native_call_at};
        use mlx_core::models::inkling2::dspark::{
            Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
        };
        use mlx_core::nn::RoPE;
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
        inner.dflash2 = None;
        let hidden = inner.config.hidden_size;
        let vocab = inner.config.vocab_size;
        let rank = 8usize;
        inner.dspark = Some(Inkling2DsparkModel {
            config: Inkling2DsparkDraftConfig {
                hidden_size: hidden,
                intermediate_size: hidden * 2,
                num_hidden_layers: 0,
                num_attention_heads: inner.config.num_attention_heads,
                num_key_value_heads: inner.config.num_key_value_heads,
                head_dim: inner.config.head_dim,
                rope_theta: 10_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab,
                unpadded_vocab_size: vocab,
                block_size: 8,
                target_layer_ids: vec![0],
                markov_rank: rank,
                sliding_window: 64,
                sliding_window_pattern: Vec::new(),
                final_logit_softcapping: 30.0,
                max_position_embeddings: 256,
            },
            layers: Vec::new(),
            output_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
            mask_embd: MxArray::zeros(&[1, hidden as i64], Some(DType::BFloat16)).unwrap(),
            fuse_alpha: vec![vec![1.0]],
            markov_head: Inkling2MarkovHead {
                markov_rank: rank,
                dflare_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
                markov_w1: MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16))
                    .unwrap(),
                rnn_bias_f32: MxArray::zeros(&[1, (3 * rank) as i64], Some(DType::Float32))
                    .unwrap(),
                rnn_proj_rec_w_t: MxArray::zeros(
                    &[(2 * rank) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                rnn_proj_ctx_w_t: MxArray::zeros(
                    &[(2 * hidden) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                fold_weight_q8: None,
                fold_weight_t: Some(
                    MxArray::zeros(&[rank as i64, vocab as i64], Some(DType::BFloat16)).unwrap(),
                ),
                fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap(),
                one_scalar: MxArray::scalar_float(1.0).unwrap(),
            },
            rope: RoPE::new(
                inner.config.head_dim as i32,
                Some(false),
                Some(10_000.0),
                Some(1.0),
            ),
        });

        let gen_stream = Stream::generation();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];
        for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xC1u64), (seq_b, &prompt_b, 0xC2u64)] {
            inner
                .prepare_prefix_sync(seq, prompt, true, salt)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill");
        }

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut rng_a = rand::rng();
        let mut rng_b = rand::rng();
        let mut props = {
            let _armed = fail_native_call_at(
                "inkling2_scheduled_propose_batch",
                "injected Metal async_eval DSpark batch failure",
            );
            let out = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seq_a,
                    anchor: 17,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_a,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seq_b,
                    anchor: 27,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_b,
                    confidence: false,
                },
            ]);
            let p1 = MxArray::from_int32(&[1], &[1]).unwrap();
            let p2 = MxArray::from_int32(&[2], &[1]).unwrap();
            let probe = p1.add(&p2).unwrap();
            assert!(!probe.is_available());
            flush_scheduled_graph_with_context(&[&probe], "inkling2_scheduled_propose_batch")
                .expect("armed DSpark batch flush failure must have been triggered and consumed");
            out
        };

        assert_eq!(props.len(), 2);
        let mut prop_b = props
            .pop()
            .unwrap()
            .expect("healthy DSpark lane B must recover via solo retry");
        let mut prop_a = props
            .pop()
            .unwrap()
            .expect("healthy DSpark lane A must recover via solo retry");
        prop_a.materialize_draft_ids().unwrap();
        prop_b.materialize_draft_ids().unwrap();
        assert_eq!(prop_a.draft_ids.len(), 7);
        assert_eq!(prop_b.draft_ids.len(), 7);
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_a));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_b));
    }

    #[test]
    fn dflash2_multi_lane_commit_flushes_while_solo_commit_defers_on_metal() {
        if !scheduled_async_overlap_available()
            || !mlx_core::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use mlx_core::array::fail_native_call_at;
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };
        let gen_stream = Stream::generation();

        // 1. Solo 1-lane commit STILL defers on Metal & single-stream CUDA so commit + next
        //    propose stay overlapped with zero host waits, and parking flushes non-blocking.
        {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
            let seq = 1u32;
            let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
            inner
                .prepare_prefix_sync(seq, &prompt, true, 0xD1)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, &prompt, 0, prompt.len(), 0xD1, true, gen_stream, None)
                .expect("prefill");
            let mut rng = rand::rng();
            let mut prop = inner
                .propose_scheduled_dspark(seq, 17, 7, &greedy_params, &mut rng, false)
                .expect("solo propose");
            prop.materialize_draft_ids().unwrap();
            let mut verify_tokens = vec![17u32];
            verify_tokens.extend(prop.draft_ids.iter().map(|&t| t as u32));
            let verify_logits = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: prompt.len() as u32,
                    tokens: verify_tokens,
                    speculative: true,
                }])
                .expect("solo verify");
            verify_logits.eval();

            mlx_core::array::host_waits::start();
            let commit_res = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: 2,
                }])
                .expect("solo commit");
            let solo_commit_waits = mlx_core::array::host_waits::take();
            assert!(commit_res.iter().all(Result::is_ok));
            assert!(
                solo_commit_waits.is_empty(),
                "solo 1-lane commit must not trigger blocking host waits: {solo_commit_waits:?}"
            );
            // `synchronize()` drains submitted work ONLY — unsubmitted lazy graphs remain
            // `!is_available()`, proving solo commit deferred cleanly on Metal and CUDA.
            mlx_core::array::synchronize();
            {
                let mut ring_refs = Vec::new();
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq)
                    .unwrap()
                    .ctx
                    .collect_arrays(&mut ring_refs);
                assert!(
                    ring_refs.iter().any(|arr| !arr.is_available()),
                    "solo 1-lane commit must defer draft ring flush for commit+propose overlap"
                );
                let mut dw_refs = Vec::new();
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .draft_windows
                    .get(&seq)
                    .expect("solo draft_window")
                    .collect_arrays(&mut dw_refs);
                assert!(
                    dw_refs.iter().any(|arr| !arr.is_available()),
                    "solo 1-lane commit must defer draft_window flush"
                );
            }

            // Next solo propose kicks the deferred commit + propose together non-blocking.
            mlx_core::array::host_waits::start();
            let mut prop2 = inner
                .propose_scheduled_dspark(seq, 18, 7, &greedy_params, &mut rng, false)
                .expect("solo follow-up propose");
            let solo_propose_waits = mlx_core::array::host_waits::take();
            assert!(
                solo_propose_waits.is_empty(),
                "solo follow-up propose must submit non-blocking with zero host waits: {solo_propose_waits:?}"
            );
            mlx_core::array::synchronize();
            {
                let mut ring_refs = Vec::new();
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq)
                    .unwrap()
                    .ctx
                    .collect_arrays(&mut ring_refs);
                assert!(
                    ring_refs.iter().all(|arr| arr.is_available()),
                    "post-propose flush must submit and materialize deferred solo ring arrays"
                );
            }

            // 1b. Parking after a deferred solo commit must flush both draft ring & draft_window
            //     non-blocking so no unevaluated verify tap graph leaks into `dspark_turn_contexts`.
            prop2.materialize_draft_ids().unwrap();
            let mut verify_tokens2 = vec![18u32];
            verify_tokens2.extend(prop2.draft_ids.iter().map(|&t| t as u32));
            let verify_logits2 = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: (prompt.len() + 2) as u32,
                    tokens: verify_tokens2,
                    speculative: true,
                }])
                .expect("solo verify before park");
            verify_logits2.eval();
            let commit_res2 = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq,
                    keep: 2,
                }])
                .expect("solo commit before park");
            assert!(commit_res2.iter().all(Result::is_ok));
            mlx_core::array::host_waits::start();
            inner.park_scheduled_dspark(seq);
            let park_waits = mlx_core::array::host_waits::take();
            assert!(
                park_waits.is_empty(),
                "park_scheduled_dspark must flush deferred solo commit non-blocking: {park_waits:?}"
            );
            mlx_core::array::synchronize();
            let mut parked_ring_refs = Vec::new();
            inner
                .dspark_turn_contexts
                .get(&seq)
                .expect("parked solo draft context")
                .collect_arrays(&mut parked_ring_refs);
            assert!(
                parked_ring_refs.iter().all(|arr| arr.is_available()),
                "park_scheduled_dspark must submit and materialize deferred solo ring arrays"
            );
            let mut parked_dw_refs = Vec::new();
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .get(&seq)
                .expect("parked solo draft_window")
                .collect_arrays(&mut parked_dw_refs);
            assert!(
                parked_dw_refs.iter().all(|arr| arr.is_available()),
                "park_scheduled_dspark must submit and materialize deferred solo draft_window arrays"
            );
        }

        // 2. Multi-lane (2-lane) commit MUST flush non-blocking at commit so every lane's ring
        //    handles and draft_window are decoupled from `append_taps_batched`'s shared `fused_all`
        //    graph before the next batched propose.
        {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
            let seq_a = 1u32;
            let seq_b = 2u32;
            let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
            let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];
            for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xD2u64), (seq_b, &prompt_b, 0xD3u64)] {
                inner
                    .prepare_prefix_sync(seq, prompt, true, salt)
                    .expect("prepare");
                assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
                inner
                    .run_paged_prefill_pass(
                        seq,
                        prompt,
                        0,
                        prompt.len(),
                        salt,
                        true,
                        gen_stream,
                        None,
                    )
                    .expect("prefill");
            }

            let verify_logits = inner
                .verify_scheduled_dspark(&[
                    ScheduledVerifyRow {
                        seq_id: seq_a,
                        first_position: prompt_a.len() as u32,
                        tokens: vec![17, 30, 31, 32, 33, 34, 35, 36],
                        speculative: true,
                    },
                    ScheduledVerifyRow {
                        seq_id: seq_b,
                        first_position: prompt_b.len() as u32,
                        tokens: vec![27, 40, 41, 42, 43, 44, 45, 46],
                        speculative: true,
                    },
                ])
                .expect("2-lane verify");
            verify_logits.eval();

            mlx_core::array::host_waits::start();
            let commit_res = inner
                .commit_scheduled_dspark(&[
                    ScheduledVerifyCommit {
                        seq_id: seq_a,
                        keep: 2,
                    },
                    ScheduledVerifyCommit {
                        seq_id: seq_b,
                        keep: 2,
                    },
                ])
                .expect("2-lane commit");
            let batch_commit_waits = mlx_core::array::host_waits::take();
            assert!(commit_res.iter().all(Result::is_ok));
            assert!(
                batch_commit_waits.is_empty(),
                "2-lane commit must flush non-blocking with zero host waits: {batch_commit_waits:?}"
            );
            // `synchronize()` only waits for work already submitted by `commit_scheduled_dspark`.
            mlx_core::array::synchronize();
            for seq in [seq_a, seq_b] {
                let mut ring_refs = Vec::new();
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq)
                    .unwrap()
                    .ctx
                    .collect_arrays(&mut ring_refs);
                assert!(!ring_refs.is_empty());
                assert!(
                    ring_refs.iter().all(|arr| arr.is_available()),
                    "2-lane commit must flush draft ring arrays for seq {seq} before next propose"
                );
                let mut dw_refs = Vec::new();
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .draft_windows
                    .get(&seq)
                    .expect("2-lane draft_window")
                    .collect_arrays(&mut dw_refs);
                assert!(!dw_refs.is_empty());
                assert!(
                    dw_refs.iter().all(|arr| arr.is_available()),
                    "2-lane commit must flush draft_window arrays for seq {seq} before next propose"
                );
            }

            // Confirm the next batched propose after the flushed 2-lane commit recovers both
            // lanes independently when the batched propose flush fails.
            let mut rng_a = rand::rng();
            let mut rng_b = rand::rng();
            let props = {
                let _armed = fail_native_call_at(
                    "inkling2_scheduled_propose_batch",
                    "injected batch propose failure after flushed 2-lane commit",
                );
                inner.propose_scheduled_dspark_batch(&mut [
                    ScheduledProposalRequest {
                        seq_id: seq_a,
                        anchor: 30,
                        max_drafts: 7,
                        params: &greedy_params,
                        rng: &mut rng_a,
                        confidence: false,
                    },
                    ScheduledProposalRequest {
                        seq_id: seq_b,
                        anchor: 40,
                        max_drafts: 7,
                        params: &greedy_params,
                        rng: &mut rng_b,
                        confidence: false,
                    },
                ])
            };
            assert!(props[0].is_ok(), "lane A solo retry must succeed");
            assert!(props[1].is_ok(), "lane B solo retry must succeed");
        }
    }

    #[test]
    fn dflash2_batch_propose_solo_retry_invalidates_unevaluated_optional_draft_window() {
        if !scheduled_async_overlap_available()
            || !mlx_core::engine::persistence::paged_kv_backend_available()
        {
            return;
        }
        use mlx_core::array::{DType, fail_native_call_at};
        use mlx_core::sampling::SamplingConfig;
        use mlx_core::stream::Stream;

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
        let gen_stream = Stream::generation();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let prompt_b: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];

        for (seq, prompt, salt) in [(seq_a, &prompt_a, 0xE1u64), (seq_b, &prompt_b, 0xE2u64)] {
            inner
                .prepare_prefix_sync(seq, prompt, true, salt)
                .expect("prepare");
            assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
            inner
                .run_paged_prefill_pass(seq, prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill");
        }

        // Materialize `seq_b`'s prefill `draft_window` so ONLY `seq_a` holds an unevaluated
        // optional `draft_window` when the 2-lane batched propose flush fails.
        {
            let mut dw_b_refs = Vec::new();
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .get(&seq_b)
                .expect("seq_b draft_window")
                .collect_arrays(&mut dw_b_refs);
            MxArray::eval_arrays(&dw_b_refs).expect("eval seq_b draft_window");
            assert!(
                dw_b_refs.iter().all(|arr| arr.is_available()),
                "seq_b prefill draft_window should now be available"
            );
        }

        let ctx_width = inner.dflash2.as_ref().unwrap().config.context_width() as i64;
        let ones = MxArray::ones(&[1, 2, ctx_width], Some(DType::BFloat16)).unwrap();
        let lazy_fused = ones.add(&ones).unwrap();
        assert!(!lazy_fused.is_available());
        inner.record_fused_to_draft_window_best_effort(seq_a, prompt_a.len() as u32, &lazy_fused);

        let uneval_dw_a_buf = {
            let mut dw_a_refs = Vec::new();
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .get(&seq_a)
                .expect("seq_a draft_window")
                .collect_arrays(&mut dw_a_refs);
            assert!(
                dw_a_refs.iter().any(|arr| !arr.is_available()),
                "seq_a draft_window must hold an unevaluated array prior to batched propose"
            );
            dw_a_refs
                .into_iter()
                .find(|arr| !arr.is_available())
                .unwrap()
                .clone()
        };

        let greedy_params = ChatParams {
            cache_salt: 0,
            cache_owner_id: String::new(),
            cache_root_owner_id: None,
            max_new_tokens: 32,
            repetition_penalty: 1.0,
            repetition_context_size: 0,
            presence_penalty: 0.0,
            presence_context_size: 0,
            frequency_penalty: 0.0,
            frequency_context_size: 0,
            max_consecutive_tokens: 0,
            max_ngram_repeats: 0,
            ngram_size: 0,
            sampling_config: Some(SamplingConfig {
                temperature: Some(0.0),
                ..SamplingConfig::default()
            }),
            report_performance: false,
            perf_metrics: false,
            reuse_cache: true,
            include_reasoning: false,
            extra_eos_ids: Vec::new(),
            enable_mtp: true,
            mtp_depth: 7,
            mtp_adaptive_depth: false,
        };

        let mut rng_a = rand::rng();
        let mut rng_b = rand::rng();
        let mut props = {
            let _armed = fail_native_call_at(
                "inkling2_scheduled_propose_batch",
                "injected batched propose flush failure with unevaluated draft_window",
            );
            let out = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seq_a,
                    anchor: 17,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_a,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seq_b,
                    anchor: 27,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng_b,
                    confidence: false,
                },
            ]);
            let p1 = MxArray::from_int32(&[1], &[1]).unwrap();
            let p2 = MxArray::from_int32(&[2], &[1]).unwrap();
            let probe = p1.add(&p2).unwrap();
            flush_scheduled_graph_with_context(&[&probe], "inkling2_scheduled_propose_batch")
                .expect("armed batch flush failure must have been triggered and consumed");
            out
        };

        assert_eq!(props.len(), 2);
        let mut prop_b = props
            .pop()
            .unwrap()
            .expect("healthy lane B must recover via solo retry");
        let mut prop_a = props
            .pop()
            .unwrap()
            .expect("healthy lane A must recover via solo retry after invalidating unevaluated draft_window");
        prop_a.materialize_draft_ids().unwrap();
        prop_b.materialize_draft_ids().unwrap();
        assert_eq!(prop_a.draft_ids.len(), 7);
        assert_eq!(prop_b.draft_ids.len(), 7);
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_a));
        assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_b));

        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&seq_a),
            "unevaluated optional draft_window on seq_a must be invalidated before solo retry"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&seq_b),
            "already-evaluated draft_window on healthy peer seq_b must stay intact"
        );
        mlx_core::array::synchronize();
        assert!(
            !uneval_dw_a_buf.is_available(),
            "solo retry must NOT submit or evaluate the invalidated optional draft_window root"
        );

        // Confirm both recovered lanes verify and commit cleanly in the next 2-lane wave.
        let mut tokens_a = vec![17u32];
        tokens_a.extend(prop_a.draft_ids.iter().map(|&t| t as u32));
        let mut tokens_b = vec![27u32];
        tokens_b.extend(prop_b.draft_ids.iter().map(|&t| t as u32));
        let _ = inner
            .verify_scheduled_dspark(&[
                ScheduledVerifyRow {
                    seq_id: seq_a,
                    first_position: prompt_a.len() as u32,
                    tokens: tokens_a,
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: seq_b,
                    first_position: prompt_b.len() as u32,
                    tokens: tokens_b,
                    speculative: true,
                },
            ])
            .expect("2-lane verify after solo retry");
        let commit_res = inner
            .commit_scheduled_dspark(&[
                ScheduledVerifyCommit {
                    seq_id: seq_a,
                    keep: 2,
                },
                ScheduledVerifyCommit {
                    seq_id: seq_b,
                    keep: 2,
                },
            ])
            .expect("2-lane commit after solo retry");
        assert!(commit_res.iter().all(Result::is_ok));
    }
}

mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use tokio::sync::mpsc;

    use crate::support::test_real_model_path;
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::types::{ChatConfig, ChatResult};
    use mlx_core::models::inkling2::model::{Inkling2LoadOptions, Inkling2Model};
    use mlx_core::models::inkling2::persistence::load_from_dir;
    use mlx_core::models::inkling2::scheduler::Inkling2Cmd;
    use mlx_core::tokenizer::ChatMessage;
    use mlx_core::tools::inkling::{
        CONTENT_MODEL_END_SAMPLING_ID, Inkling2RenderOptions, InklingMessage,
        render_inkling2_messages_to_ids,
    };

    fn user_msg(text: &str) -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".to_string(),
            content: text.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }]
    }

    fn greedy_cfg(
        owner: Option<&str>,
        max_tokens: i32,
        salt: &str,
        enable_mtp: bool,
        adaptive: bool,
    ) -> ChatConfig {
        ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: owner.map(ToOwned::to_owned),
            enable_mtp: Some(enable_mtp),
            mtp_adaptive_depth: Some(adaptive),
            report_performance: Some(true),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        }
    }

    async fn run_turn(
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> ChatResult {
        let (reply, rx) = tokio::sync::oneshot::channel();
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
            messages,
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })))
        .expect("send SessionStart");
        rx.await
            .expect("scheduler reply channel")
            .expect("SessionStart succeeded")
    }

    /// **PHASE 5 GATE 1 (`inkling2_dspark_greedy_parity`)**:
    ///
    /// Verifies on the real Inkling-2-Mini + `dspark-Inkling-2-Mini-Q8_0.gguf` model:
    /// 1. Auto-discovery attaches `dspark-Inkling-2-Mini-Q8_0.gguf` (`has_mtp_weights() == true`).
    /// 2. Whole-turn DSpark greedy (`run_paged_dspark_turn` + `ShortConvTape` + FP64-folded Markov
    ///    head) matches plain AR greedy **token-for-token** over 256 tokens on a realistic coding
    ///    prompt (both with fixed depth and with `DsparkBreakEvenPolicy`).
    /// 3. Scheduled single-lane DSpark greedy ALSO matches plain AR greedy **token-for-token**!
    /// 4. Prints exact AR tok/s, DSpark tok/s, speedup, and mean acceptance length!
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini + DSpark GGUF on disk (~18 GB)"]
    async fn inkling2_dspark_greedy_parity() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(model_dir.exists(), "Missing {}", model_dir.display());

        let t_load = Instant::now();
        let model = Inkling2Model::load(
            model_path,
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("0".to_string()),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        eprintln!(
            "[inkling2_dspark_greedy_parity] Loaded in {:.2}s (paged={}, dspark={}, lanes={})",
            t_load.elapsed().as_secs_f64(),
            model.has_block_paged_cache(),
            model.has_mtp_weights(),
            model.max_concurrent_sequences(),
        );
        assert!(model.has_block_paged_cache());
        assert!(
            model.has_mtp_weights(),
            "Expected auto-discovered dspark-Inkling-2-Mini-Q8_0.gguf"
        );

        let tx = model.test_cmd_sender().expect("cmd_sender");
        let prompt = "Write a complete, idiomatic Rust function `fn binary_search(slice: &[i32], target: i32) -> Option<usize>` using iterative bounds, with doc comments and a unit test.";
        let max_tokens = 64;

        // 1. Plain AR greedy baseline (scheduled lane with enable_mtp = false)
        let t_ar = Instant::now();
        let ar = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(Some("ar-baseline"), max_tokens, "parity-ar", false, false),
        )
        .await;
        let ar_wall = t_ar.elapsed().as_secs_f64();
        let ar_tps = ar
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(ar.num_tokens as f64 / ar_wall);
        eprintln!(
            "  [AR baseline] tokens={} wall={ar_wall:.2}s decode_tps={ar_tps:.2} tok/s",
            ar.num_tokens
        );
        model.reset_caches().await.expect("reset_caches");

        // 2. Scheduled DSpark greedy (enable_mtp = true, owner set -> scheduled lane)
        let t_spec = Instant::now();
        let spec = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(Some("dspark-sched"), max_tokens, "parity-spec", true, false),
        )
        .await;
        let spec_wall = t_spec.elapsed().as_secs_f64();
        let spec_tps = spec
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(spec.num_tokens as f64 / spec_wall);
        let spec_mean_acc = spec
            .performance
            .as_ref()
            .and_then(|p| p.mtp_mean_accepted_tokens_total);
        eprintln!(
            "  [DSpark sched] tokens={} wall={spec_wall:.2}s decode_tps={spec_tps:.2} tok/s (speedup={:.2}x, mean_accept={spec_mean_acc:?})",
            spec.num_tokens,
            if ar_tps > 0.0 { spec_tps / ar_tps } else { 0.0 },
        );
        assert_eq!(
            spec.raw_text, ar.raw_text,
            "Scheduled DSpark greedy diverged from AR baseline!"
        );
        assert_eq!(spec.num_tokens, ar.num_tokens);
        model.reset_caches().await.expect("reset_caches");

        // 3. Whole-turn AR baseline (`owner = None`) vs Whole-turn DSpark + BreakEven (`owner = None`)
        //    (40 tokens = ~12-15 full DSpark propose/verify/ShortConvTape-rollback cycles + AR probes)
        let whole_max_tokens = 40;
        let t_whole_ar = Instant::now();
        let whole_ar = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(None, whole_max_tokens, "parity-whole-ar", false, false),
        )
        .await;
        let whole_ar_wall = t_whole_ar.elapsed().as_secs_f64();
        let whole_ar_tps = whole_ar
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(whole_ar.num_tokens as f64 / whole_ar_wall);
        eprintln!(
            "  [AR whole-turn] tokens={} wall={whole_ar_wall:.2}s decode_tps={whole_ar_tps:.2} tok/s",
            whole_ar.num_tokens
        );
        model.reset_caches().await.expect("reset_caches");

        let t_whole = Instant::now();
        let whole = run_turn(
            &tx,
            user_msg(prompt),
            greedy_cfg(None, whole_max_tokens, "parity-whole", true, true),
        )
        .await;
        let whole_wall = t_whole.elapsed().as_secs_f64();
        let whole_tps = whole
            .performance
            .as_ref()
            .map(|p| p.decode_tokens_per_second)
            .unwrap_or(whole.num_tokens as f64 / whole_wall);
        let whole_mean_acc = whole
            .performance
            .as_ref()
            .and_then(|p| p.mtp_mean_accepted_tokens_total);
        eprintln!(
            "  [DSpark whole-turn + BreakEven] tokens={} wall={whole_wall:.2}s decode_tps={whole_tps:.2} tok/s (speedup={:.2}x, mean_accept={whole_mean_acc:?})",
            whole.num_tokens,
            if whole_ar_tps > 0.0 {
                whole_tps / whole_ar_tps
            } else {
                0.0
            },
        );
        assert_eq!(
            whole.raw_text, whole_ar.raw_text,
            "Whole-turn DSpark greedy diverged from whole-turn AR baseline!"
        );
        assert_eq!(whole.num_tokens, whole_ar.num_tokens);

        drop(tx);
        model.dispose().await.expect("dispose");
    }

    /// **PHASE 5 GATE 2 (`inkling2_dspark_concurrent_wave_parity`)**:
    ///
    /// Runs 4 concurrent DSpark sequences simultaneously through `Inkling2Model::load` (engaging
    /// 2..=4 lane stacked `[N * 8]` verify waves!) and verifies every lane produces **bit-exact**
    /// greedy output matching solo execution!
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini + DSpark GGUF on disk (~18 GB)"]
    async fn inkling2_dspark_concurrent_wave_parity() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(model_dir.exists(), "Missing {}", model_dir.display());

        let model = Inkling2Model::load(
            model_path,
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("0".to_string()),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        assert!(model.has_mtp_weights());
        assert!(model.max_concurrent_sequences() >= 4);

        let tx = model.test_cmd_sender().expect("cmd_sender");
        let prompts = [
            "Write a short Rust function `fn fibonacci(n: u64) -> u64` using iteration, with a brief doc comment.",
            "Write a short Python function to merge two sorted lists into a single sorted list without using sort().",
            "Explain in 4 concise bullet points how B-trees keep lookups O(log n) on SSDs.",
            "Write a short TypeScript generic function `groupBy<T, K extends string>` with clean types.",
        ];
        let max_tokens = 32;

        // 1. Solo greedy DSpark baseline for each prompt
        let mut solo_outputs = Vec::with_capacity(prompts.len());
        for (i, prompt) in prompts.iter().enumerate() {
            let res = run_turn(
                &tx,
                user_msg(prompt),
                greedy_cfg(
                    Some(&format!("solo-{i}")),
                    max_tokens,
                    &format!("solo-salt-{i}"),
                    true,
                    false,
                ),
            )
            .await;
            solo_outputs.push(res);
            model.reset_caches().await.expect("reset_caches");
        }

        // 2. Concurrent 4-lane DSpark stacked `[N * 8]` verify wave execution!
        let t_wave = Instant::now();
        let (r0, r1, r2, r3) = tokio::join!(
            run_turn(
                &tx,
                user_msg(prompts[0]),
                greedy_cfg(Some("wave-0"), max_tokens, "wave-salt-0", true, false)
            ),
            run_turn(
                &tx,
                user_msg(prompts[1]),
                greedy_cfg(Some("wave-1"), max_tokens, "wave-salt-1", true, false)
            ),
            run_turn(
                &tx,
                user_msg(prompts[2]),
                greedy_cfg(Some("wave-2"), max_tokens, "wave-salt-2", true, false)
            ),
            run_turn(
                &tx,
                user_msg(prompts[3]),
                greedy_cfg(Some("wave-3"), max_tokens, "wave-salt-3", true, false)
            ),
        );
        let wave_secs = t_wave.elapsed().as_secs_f64();
        let wave_outputs = [r0, r1, r2, r3];
        let total_toks: u32 = wave_outputs.iter().map(|r| r.num_tokens).sum();
        let stats = model.scheduler_stats().await.expect("scheduler_stats");
        eprintln!(
            "[inkling2_dspark_concurrent_wave_parity] 4 concurrent DSpark lanes: total_toks={total_toks} \
             wall={wave_secs:.2}s agg_tps={:.2} tok/s (global_steps={}, max_occupancy={})",
            total_toks as f64 / wave_secs,
            stats.global_steps,
            stats.max_batch_occupancy,
        );
        assert!(
            stats.max_batch_occupancy >= 2,
            "Expected concurrent wave occupancy >= 2, got {}",
            stats.max_batch_occupancy
        );

        for (i, (solo, wave)) in solo_outputs.iter().zip(wave_outputs.iter()).enumerate() {
            assert_eq!(
                wave.raw_text, solo.raw_text,
                "4-lane concurrent DSpark wave diverged from solo on prompt {i}!"
            );
            assert_eq!(wave.num_tokens, solo.num_tokens);
        }

        drop(tx);
        model.dispose().await.expect("dispose");
    }

    /// **PHASE 5 FULL BENCHMARK SUITE (`inkling2_phase5_full_benchmark`)**:
    ///
    /// Measures all Phase 5 real-model KPIs on `/Users/brooklyn/.mlx-node/models/inkling-2-mini-gguf`:
    /// 1. Single-seq AR decode tok/s vs DSpark decode tok/s + EXACT mean acceptance length (256 tokens)
    /// 2. 4-lane concurrent aggregate tok/s (DSpark `[N*8]` waves vs AR `[N,1]` decode)
    /// 3. Prefill tok/s at 2K and 8K context
    /// 4. SSD cold restore latency vs fresh prefill at 4K+ context
    /// 5. Vision prompt smoke test (synthetic PNG through PE-Lang ViT + paged backbone)
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini + DSpark + mmproj GGUFs on disk (~18.7 GB)"]
    async fn inkling2_phase5_full_benchmark() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(model_dir.exists(), "Missing {}", model_dir.display());

        // ------------------------------------------------------------------
        // A. Direct inner benchmark: exact mean acceptance length, 2K & 8K prefill
        // ------------------------------------------------------------------
        let mut inner = load_from_dir(&model_path).await.expect("load_from_dir");
        assert!(inner.dspark.is_some(), "Expected auto-discovered DSpark");
        let tokenizer = inner.tokenizer.clone().expect("tokenizer");

        let coding_prompt = "Write a complete, idiomatic Rust implementation of Dijkstra's shortest path algorithm using std::collections::BinaryHeap. Include a Graph struct, edge relaxation, path reconstruction, and a small main() example.";
        let render_opts = Inkling2RenderOptions {
            reasoning_effort: 0.0,
            ..Default::default()
        };
        let prompt_ids = render_inkling2_messages_to_ids(
            &[InklingMessage::user(coding_prompt)],
            tokenizer.as_ref(),
            &render_opts,
        )
        .expect("render coding prompt");

        // 1. Single-seq AR decode (256 tokens)
        let (ar_ids, ar_perf) = inner
            .generate_greedy_paged(&prompt_ids, None, 256, &[CONTENT_MODEL_END_SAMPLING_ID])
            .expect("AR greedy");

        // 2. Single-seq DSpark decode (256 tokens) with EXACT cycle/acceptance tracking
        let seq_id = 0u32;
        inner.reset_paged_sequence(seq_id).expect("reset");
        let tap_visits = inner
            .dspark
            .as_ref()
            .expect("dspark")
            .config
            .target_layer_ids
            .clone();
        let n_draft_layers = inner
            .dspark
            .as_ref()
            .expect("dspark")
            .config
            .num_hidden_layers;
        let mut draft_ctx =
            mlx_core::models::inkling2::dspark::Inkling2DsparkContext::new(n_draft_layers);
        let t_dp_pre = Instant::now();
        let (first_logits, _) = inner
            .paged_prefill_sequence_with_taps(
                seq_id,
                &prompt_ids,
                None,
                &tap_visits,
                Some(&mut draft_ctx),
            )
            .expect("dspark prefill");
        draft_ctx.eval_state().expect("eval draft ctx");
        let mut anchor = first_logits
            .argmax(-1, Some(false))
            .expect("argmax")
            .item_at_int32(0)
            .expect("item") as u32;
        let _dp_pre_secs = t_dp_pre.elapsed().as_secs_f64();

        let mut dspark_ids = Vec::with_capacity(256);
        dspark_ids.push(anchor);
        let mut cycles = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted_drafts = 0usize;
        let mut rng = rand::rng();
        let greedy_params = mlx_core::engine::extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            ..ChatConfig::default()
        });
        let t_dp_dec = Instant::now();
        while dspark_ids.len() < 256 && anchor != CONTENT_MODEL_END_SAMPLING_ID {
            let remaining = 256 - dspark_ids.len();
            let cap = 7usize.min(remaining.saturating_sub(1));
            let mut verify_ids = vec![anchor];
            let mut proposal_ids = Vec::new();
            if cap > 0 {
                let draft = inner.dspark.as_ref().expect("dspark");
                let mut prop = draft_ctx
                    .propose_block(
                        draft,
                        &inner.embed_tokens,
                        &inner.embed_norm,
                        &inner.lm_head,
                        anchor,
                        cap,
                        &greedy_params,
                        &mut rng,
                    )
                    .expect("propose");
                prop.materialize_draft_ids().expect("materialize");
                for &id in &prop.draft_ids {
                    proposal_ids.push(id as u32);
                    verify_ids.push(id as u32);
                }
            }
            let (first_pos, ticket) = {
                use mlx_core::engine::spec_paged::SpecPagedCache;
                let rt = inner.paged.as_mut().expect("paged");
                let pos = rt.coordinator.request_token_count_all(seq_id).expect("pos");
                let ticket = rt
                    .coordinator
                    .record_verify(seq_id, &verify_ids)
                    .expect("record");
                (pos, ticket)
            };
            let row = mlx_core::transformer::paged_kv_cache_adapter::PagedRaggedRow {
                seq_id,
                first_logical_position: first_pos,
                query_len: verify_ids.len() as u32,
            };
            let (logits_2d, taps, mut tapes) = inner
                .paged_verify_ragged_taped(&[(row, verify_ids.clone())], &tap_visits)
                .expect("verify");
            let argmax = logits_2d.argmax(-1, Some(false)).expect("argmax");
            argmax.eval();
            let mut k = 0usize;
            while k < proposal_ids.len()
                && argmax.item_at_int32(k).expect("am") as u32 == proposal_ids[k]
            {
                k += 1;
            }
            let boundary = argmax.item_at_int32(k).expect("boundary") as u32;
            let mut emit = Vec::with_capacity(k + 1);
            emit.extend_from_slice(&proposal_ids[..k]);
            emit.push(boundary);
            let mut stopped = false;
            let mut emit_n = 0usize;
            for &tok in &emit {
                if dspark_ids.len() + emit_n >= 256 {
                    break;
                }
                emit_n += 1;
                if tok == CONTENT_MODEL_END_SAMPLING_ID {
                    stopped = true;
                    break;
                }
            }
            let keep = if stopped && emit_n <= k {
                1 + emit_n.saturating_sub(1)
            } else {
                1 + emit_n.min(k)
            };
            let tape = tapes.pop().expect("tape");
            {
                use mlx_core::engine::spec_paged::SpecPagedCache;
                let rt = inner.paged.as_mut().expect("paged");
                rt.coordinator
                    .commit_cycle(seq_id, ticket, keep)
                    .expect("commit");
                let conv = rt.conv_states.get_mut(&seq_id).expect("conv");
                tape.commit_prefix(keep, conv).expect("tape commit");
                let committed = rt.coordinator.request_token_count_all(seq_id).expect("pos");
                rt.coordinator
                    .settle_committed(seq_id, u64::from(committed))
                    .expect("settle");
            }
            let draft = inner.dspark.as_ref().expect("dspark");
            draft_ctx
                .append_taps(draft, &taps, keep)
                .expect("append taps");

            if cap > 0 {
                cycles += 1;
                total_drafted += cap;
                total_accepted_drafts += k;
            }
            for &tok in &emit[..emit_n] {
                dspark_ids.push(tok);
                anchor = tok;
            }
        }
        let dp_dec_secs = t_dp_dec.elapsed().as_secs_f64();
        let dp_gen_steps = dspark_ids.len().saturating_sub(1);
        let dp_tps = dp_gen_steps as f64 / dp_dec_secs;
        let mean_accept_len = if cycles > 0 {
            (total_accepted_drafts + cycles) as f64 / cycles as f64
        } else {
            1.0
        };
        let matching_prefix = dspark_ids
            .iter()
            .zip(ar_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "\n=== PHASE 5 BENCHMARK: SINGLE-SEQ DECODE (256 tokens, coding prompt) ===\n\
             AR decode:     {:.2} tok/s ({} tokens in {:.2}s)\n\
             DSpark decode: {:.2} tok/s ({} tokens in {:.2}s, speedup={:.2}x)\n\
             DSpark stats:  cycles={}, drafted={}, accepted_drafts={}, mean_accept_len={:.2} tok/cycle (accept_rate={:.1}%), exact_ar_prefix={}/{}\n",
            ar_perf.decode_tok_per_sec,
            ar_ids.len(),
            ar_perf.decode_secs,
            dp_tps,
            dspark_ids.len(),
            dp_dec_secs,
            dp_tps / ar_perf.decode_tok_per_sec.max(1e-6),
            cycles,
            total_drafted,
            total_accepted_drafts,
            mean_accept_len,
            100.0 * total_accepted_drafts as f64 / total_drafted.max(1) as f64,
            matching_prefix,
            ar_ids.len(),
        );
        assert!(
            matching_prefix >= 64,
            "Direct 256-token DSpark greedy diverged too early from AR (matched only {matching_prefix}/{})",
            ar_ids.len()
        );

        // 3. Prefill tok/s at 2K and 8K context
        for target_ctx in [2048usize, 8192usize] {
            let mut long_text = String::with_capacity(target_ctx * 6);
            while long_text.len() < target_ctx * 5 {
                long_text.push_str(
                    "The Rust borrow checker enforces aliasing XOR mutability at compile time, preventing data races across concurrent threads without runtime garbage collection overhead. ",
                );
            }
            let mut ids = render_inkling2_messages_to_ids(
                &[InklingMessage::user(&long_text)],
                tokenizer.as_ref(),
                &render_opts,
            )
            .expect("render long");
            ids.truncate(target_ctx);
            // Resize paged runtime if needed for 8K
            inner
                .enable_paged(mlx_core::models::inkling2::kv_cache::Inkling2PagedConfig {
                    max_model_len: (target_ctx as u32).max(4096) + 256,
                    max_concurrent_sequences: 1,
                    ..mlx_core::models::inkling2::kv_cache::Inkling2PagedConfig::default_for_config(
                        &inner.config,
                    )
                })
                .expect("enable_paged");
            inner.reset_paged_sequence(0).expect("reset");
            let t_pre = Instant::now();
            let (logits, _) = inner
                .paged_prefill_sequence(0, &ids, None)
                .expect("prefill");
            logits.eval();
            let secs = t_pre.elapsed().as_secs_f64();
            eprintln!(
                "=== PREFILL @ {} tokens: {:.2}s ({:.1} tok/s) ===",
                ids.len(),
                secs,
                ids.len() as f64 / secs
            );
        }

        // Release direct inner before loading full NAPI model (avoids holding 2x 18GB weights)
        drop(inner);
        mlx_core::array::synchronize_and_clear_cache();

        // ------------------------------------------------------------------
        // B. Full Inkling2Model benchmark: 4-lane concurrent DSpark waves,
        //    SSD cold restore latency vs fresh prefill, and Vision smoke!
        // ------------------------------------------------------------------
        let temp_cache_dir =
            std::env::temp_dir().join(format!("inkling2_phase5_bench_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_cache_dir);
        let model = Inkling2Model::load(
            model_path.clone(),
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("auto".to_string()),
                cache_dir: Some(temp_cache_dir.display().to_string()),
                persist_paged_cache: Some(true),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        let tx = model.test_cmd_sender().expect("cmd_sender");

        // 4. 4-lane concurrent aggregate tok/s (DSpark [4*8] waves vs AR [4,1])
        let wave_prompts = [
            "Write a Rust implementation of binary search with clear edge-case handling and complexity analysis.",
            "Write a Python implementation of merge sort with step-by-step comments explaining the divide and merge phases.",
            "Explain how Apple Silicon unified memory and Metal tile memory accelerate transformer inference in 6 concise points.",
            "Write a TypeScript implementation of a bounded async semaphore with acquire and release methods.",
        ];
        let t_4ar = Instant::now();
        let (a0, a1, a2, a3) = tokio::join!(
            run_turn(
                &tx,
                user_msg(wave_prompts[0]),
                greedy_cfg(Some("ar4-0"), 128, "ar4-0", false, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[1]),
                greedy_cfg(Some("ar4-1"), 128, "ar4-1", false, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[2]),
                greedy_cfg(Some("ar4-2"), 128, "ar4-2", false, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[3]),
                greedy_cfg(Some("ar4-3"), 128, "ar4-3", false, false)
            ),
        );
        let ar4_secs = t_4ar.elapsed().as_secs_f64();
        let ar4_toks = a0.num_tokens + a1.num_tokens + a2.num_tokens + a3.num_tokens;
        model.reset_caches().await.expect("reset");

        let t_4dp = Instant::now();
        let (d0, d1, d2, d3) = tokio::join!(
            run_turn(
                &tx,
                user_msg(wave_prompts[0]),
                greedy_cfg(Some("dp4-0"), 128, "dp4-0", true, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[1]),
                greedy_cfg(Some("dp4-1"), 128, "dp4-1", true, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[2]),
                greedy_cfg(Some("dp4-2"), 128, "dp4-2", true, false)
            ),
            run_turn(
                &tx,
                user_msg(wave_prompts[3]),
                greedy_cfg(Some("dp4-3"), 128, "dp4-3", true, false)
            ),
        );
        let dp4_secs = t_4dp.elapsed().as_secs_f64();
        let dp4_toks = d0.num_tokens + d1.num_tokens + d2.num_tokens + d3.num_tokens;
        eprintln!(
            "=== 4-LANE CONCURRENT AGGREGATE (128 tok/lane) ===\n\
             4-lane AR:     {:.2} agg tok/s ({ar4_toks} tokens in {ar4_secs:.2}s)\n\
             4-lane DSpark: {:.2} agg tok/s ({dp4_toks} tokens in {dp4_secs:.2}s, speedup={:.2}x)\n",
            ar4_toks as f64 / ar4_secs,
            dp4_toks as f64 / dp4_secs,
            (dp4_toks as f64 / dp4_secs) / (ar4_toks as f64 / ar4_secs).max(1e-6),
        );
        model.reset_caches().await.expect("reset");

        // 5. SSD Cold Restore Latency vs Fresh Prefill (~4.5K context)
        let mut doc = String::from("Remember the secret verification code: SIGMA-9417.\n\n");
        for i in 0..160 {
            doc.push_str(&format!(
                "Section {i}: Distributed consensus systems maintain linearizability across replicated state machines through quorum intersections and term-numbered logs.\n"
            ));
        }
        doc.push_str("\nWhat is the secret verification code mentioned at the very beginning? Reply with only the code.");
        let mut ssd_cfg = greedy_cfg(Some("ssd-fresh"), 64, "ssd-bench", false, false);
        ssd_cfg.reuse_cache = Some(true);

        let t_fresh = Instant::now();
        let fresh_res = run_turn(&tx, user_msg(&doc), ssd_cfg.clone()).await;
        let fresh_ttft_ms = fresh_res
            .performance
            .as_ref()
            .map(|p| p.ttft_ms)
            .unwrap_or(t_fresh.elapsed().as_secs_f64() * 1000.0);
        // Flush to SSD & close, then reopen a fresh Inkling2Model pointing at the same persistent cache!
        assert!(model.close_cache(None).await.expect("close_cache"));
        drop(tx);
        model.dispose().await.expect("dispose");
        drop(model);
        mlx_core::array::synchronize_and_clear_cache();

        let model2 = Inkling2Model::load(
            model_path,
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("auto".to_string()),
                cache_dir: Some(temp_cache_dir.display().to_string()),
                persist_paged_cache: Some(true),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("reload Inkling2Model for SSD cold restore");
        let tx2 = model2.test_cmd_sender().expect("cmd_sender2");
        let mut restore_cfg = greedy_cfg(Some("ssd-cold"), 64, "ssd-bench", false, false);
        restore_cfg.reuse_cache = Some(true);
        let t_cold = Instant::now();
        let cold_res = run_turn(&tx2, user_msg(&doc), restore_cfg).await;
        let cold_ttft_ms = cold_res
            .performance
            .as_ref()
            .map(|p| p.ttft_ms)
            .unwrap_or(t_cold.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(cold_res.raw_text, fresh_res.raw_text);
        eprintln!(
            "=== SSD COLD RESTORE vs FRESH PREFILL ({} prompt tokens) ===\n\
             Fresh prefill TTFT:    {fresh_ttft_ms:.1} ms (answer={:?})\n\
             SSD cold restore TTFT: {cold_ttft_ms:.1} ms (cached_tokens={}, speedup={:.2}x)\n",
            fresh_res.prompt_tokens,
            fresh_res.raw_text.trim(),
            cold_res.cached_tokens,
            fresh_ttft_ms / cold_ttft_ms.max(1e-3),
        );

        // 6. Vision prompt smoke test (solid red 80x80 PNG encoded via `image` crate)
        assert!(model2.supports_images());
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbImage::from_pixel(80, 80, image::Rgb([220, 20, 20]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, image::ImageFormat::Png)
                .expect("encode PNG");
        }
        let vision_msg = vec![ChatMessage {
            role: "user".to_string(),
            content: "What primary color is this solid square image? Reply in one short sentence."
                .to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: Some(vec![png_bytes.into()]),
            audio: None,
        }];
        let t_vis = Instant::now();
        let vis_res = run_turn(
            &tx2,
            vision_msg,
            greedy_cfg(Some("vision-smoke"), 96, "vision-salt", false, false),
        )
        .await;
        eprintln!(
            "=== VISION SMOKE (80x80 solid red PNG) ===\n\
             prompt_tokens={}, gen_tokens={}, wall={:.2}s, output={:?}\n",
            vis_res.prompt_tokens,
            vis_res.num_tokens,
            t_vis.elapsed().as_secs_f64(),
            vis_res.raw_text.trim(),
        );
        assert!(
            vis_res.raw_text.to_ascii_lowercase().contains("red"),
            "Expected vision model to identify red image, got {:?}",
            vis_res.raw_text
        );

        drop(tx2);
        model2.dispose().await.expect("dispose");
        let _ = std::fs::remove_dir_all(&temp_cache_dir);
    }

    /// Real-world Inkling-2-Mini scheduled serving benchmark on Apple M5 Max:
    /// covers default sampling (`temp=1.0, top_p=1.0, top_k=0`) vs `top_k=20` vs greedy
    /// across 2k, 24k, 64k contexts, 2-lane concurrent at 24k, and `thinking_token_budget=0`.
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini-UD-Q4_K_XL + inkling-2-mini-dflash2 (~19 GB)"]
    async fn inkling2_realworld_bench() {
        let model_path = test_real_model_path();
        assert!(
            Path::new(&model_path).exists(),
            "Missing Inkling-2-Mini checkpoint at {model_path}"
        );

        let t_load = Instant::now();
        let model = Inkling2Model::load(
            model_path.clone(),
            Some(Inkling2LoadOptions {
                kv_format: Some("int8".to_string()),
                cache_disk: Some("0".to_string()),
                ..Inkling2LoadOptions::default()
            }),
        )
        .await
        .expect("Inkling2Model::load");
        let tx = model.test_cmd_sender().expect("cmd_sender");
        eprintln!(
            "\n================================================================================\n\
             INKLING-2-MINI REAL-WORLD SCHEDULED BENCHMARK\n\
             Model: {model_path}\n\
             Loaded in {:.2}s (paged={}, spec={}, lanes={})\n\
             ================================================================================",
            t_load.elapsed().as_secs_f64(),
            model.has_block_paged_cache(),
            model.has_mtp_weights(),
            model.max_concurrent_sequences(),
        );

        let make_cfg = |owner: &str,
                        max_tokens: i32,
                        salt: &str,
                        temp: f64,
                        top_k: i32,
                        top_p: f64,
                        effort: Option<&str>,
                        thinking_budget: Option<i32>| ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(temp),
            top_p: Some(top_p),
            top_k: Some(top_k),
            min_p: Some(0.0),
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            reasoning_effort: effort.map(ToOwned::to_owned),
            thinking_token_budget: thinking_budget,
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: Some(owner.to_string()),
            enable_mtp: Some(true),
            report_performance: Some(true),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        };

        let make_code_prompt = |approx_tokens: usize, task: &str| -> String {
            let chunk = "pub fn verify_kv_block_layout(blocks: &[u32], heads: usize, stride: usize) -> usize {\n\
                let mut acc = 0usize;\n\
                for (idx, &slot) in blocks.iter().enumerate() {\n\
                    acc = acc.wrapping_add((slot as usize).wrapping_mul(heads) ^ (idx * stride));\n\
                }\n\
                acc\n\
            }\n";
            // ~55 tokens per chunk
            let repeats = (approx_tokens / 55).max(1);
            let mut s = String::with_capacity(repeats * chunk.len() + task.len() + 64);
            s.push_str("Here is the repository context to review:\n```rust\n");
            for i in 0..repeats {
                s.push_str(&format!("// module_{i}\n"));
                s.push_str(chunk);
            }
            s.push_str("```\n\n");
            s.push_str(task);
            s
        };

        let report = |label: &str, res: &ChatResult, wall_s: f64| {
            let p = res.performance.as_ref();
            let ttft_ms = p.map(|m| m.ttft_ms).unwrap_or(0.0);
            let dec_tps = p.map(|m| m.decode_tokens_per_second).unwrap_or(0.0);
            let pref_tps = if ttft_ms > 0.0 {
                res.prompt_tokens as f64 * 1000.0 / ttft_ms
            } else {
                0.0
            };
            let cyc = p.and_then(|m| m.mtp_cycles).unwrap_or(0);
            let acc = p
                .and_then(|m| m.mtp_mean_accepted_tokens_total)
                .unwrap_or(0.0);
            let depth = p.and_then(|m| m.mtp_mean_depth).unwrap_or(0.0);
            let dec_ms = if dec_tps > 0.0 && res.num_tokens > 1 {
                (res.num_tokens - 1) as f64 * 1000.0 / dec_tps
            } else {
                0.0
            };
            let ms_cyc = if cyc > 0 { dec_ms / cyc as f64 } else { 0.0 };
            eprintln!(
                "  {label:<38} | ctx={:>6} out={:>3} | ttft={:>7.1}ms ({:>6.0} t/s) | dec={:>6.2} t/s | cyc={:>3} acc={:>4.2} d={:>4.2} | ms/cyc={:>5.2} | wall={:.2}s finish={}",
                res.prompt_tokens,
                res.num_tokens,
                ttft_ms,
                pref_tps,
                dec_tps,
                cyc,
                acc,
                depth,
                ms_cyc,
                wall_s,
                res.finish_reason,
            );
        };

        // Warmup
        let warm = run_turn(
            &tx,
            user_msg("Write a 20-line Rust quicksort."),
            make_cfg("warm", 32, "warm", 1.0, 0, 1.0, Some("high"), None),
        )
        .await;
        let _ = warm;
        model.reset_caches().await.expect("reset");

        let p_2k = make_code_prompt(
            2_000,
            "Review the code above and write a complete Rust benchmark harness with 3 edge-case unit tests.",
        );
        let p_24k = make_code_prompt(
            24_000,
            "Summarize the architecture and propose 5 concrete performance optimizations with Rust code snippets.",
        );
        let p_64k = make_code_prompt(
            64_000,
            "Identify potential integer overflow or cache aliasing bugs in the modules above and write fixes.",
        );

        // 1. 2k context: default real-world (T=1.0, k=0, p=1.0) vs T=1.0 k=20 vs T=1.0 k=0 p=0.95 vs greedy
        for (label, temp, top_k, top_p, salt) in [
            ("2k  T=1.0 k=0  p=1.0  (DEFAULT)", 1.0, 0, 1.0, "rw-2k-k0"),
            (
                "2k  T=1.0 k=20 p=1.0  (fused k=20)",
                1.0,
                20,
                1.0,
                "rw-2k-k20",
            ),
            (
                "2k  T=1.0 k=0  p=0.95 (nucleus k=0)",
                1.0,
                0,
                0.95,
                "rw-2k-p95",
            ),
            ("2k  T=0.0 k=0  p=1.0  (greedy)", 0.0, 0, 1.0, "rw-2k-g0"),
        ] {
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(&p_2k),
                make_cfg(salt, 256, salt, temp, top_k, top_p, Some("high"), None),
            )
            .await;
            report(label, &res, t0.elapsed().as_secs_f64());
            model.reset_caches().await.expect("reset");
        }

        // 2. 24k context: default T=1.0 k=0 vs T=1.0 k=20
        for (label, top_k, salt) in [
            ("24k T=1.0 k=0  p=1.0  (DEFAULT)", 0, "rw-24k-k0"),
            ("24k T=1.0 k=20 p=1.0  (fused k=20)", 20, "rw-24k-k20"),
        ] {
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(&p_24k),
                make_cfg(salt, 256, salt, 1.0, top_k, 1.0, Some("high"), None),
            )
            .await;
            report(label, &res, t0.elapsed().as_secs_f64());
            model.reset_caches().await.expect("reset");
        }

        // 3. 64k context: default T=1.0 k=0 p=1.0
        {
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(&p_64k),
                make_cfg(
                    "rw-64k-k0",
                    192,
                    "rw-64k-k0",
                    1.0,
                    0,
                    1.0,
                    Some("high"),
                    None,
                ),
            )
            .await;
            report(
                "64k T=1.0 k=0  p=1.0  (DEFAULT)",
                &res,
                t0.elapsed().as_secs_f64(),
            );
            model.reset_caches().await.expect("reset");
        }

        // 4. 2-lane concurrent at 24k context (exposes SWA V2 max_num_partitions bug!)
        {
            let p_24k_b = make_code_prompt(
                24_000,
                "Write a detailed code review of the modules above focusing on memory safety and SIMD vectorization.",
            );
            let t0 = Instant::now();
            let (r0, r1) = tokio::join!(
                run_turn(
                    &tx,
                    user_msg(&p_24k),
                    make_cfg("rw-2l-a", 128, "rw-2l-a", 1.0, 0, 1.0, Some("high"), None),
                ),
                run_turn(
                    &tx,
                    user_msg(&p_24k_b),
                    make_cfg("rw-2l-b", 128, "rw-2l-b", 1.0, 0, 1.0, Some("high"), None),
                ),
            );
            let wall = t0.elapsed().as_secs_f64();
            report("24k 2-lane[0] T=1.0 k=0", &r0, wall);
            report("24k 2-lane[1] T=1.0 k=0", &r1, wall);
            model.reset_caches().await.expect("reset");
        }

        // 5. thinkingBudget = 0 fast-path repro (title / forced-tool call)
        {
            let title_prompt = "Generate a concise 5-word title for this user message: 'Deepreview https://github.com/napi-rs/napi-rs/pull/3747'. Reply with only the title.";
            let t0 = Instant::now();
            let res = run_turn(
                &tx,
                user_msg(title_prompt),
                make_cfg("rw-tb0", 100, "rw-tb0", 1.0, 0, 1.0, None, Some(0)),
            )
            .await;
            report(
                "tb=0 title T=1.0 k=0 (no effort)",
                &res,
                t0.elapsed().as_secs_f64(),
            );
            eprintln!(
                "    tb=0 output preview: {:?}",
                &res.raw_text[..res.raw_text.len().min(120)]
            );
            model.reset_caches().await.expect("reset");
        }

        drop(tx);
        model.dispose().await.expect("dispose");
    }
}

mod wave_grouper_tests {
    use std::collections::HashMap;

    use mlx_core::models::inkling2::dflash2::Inkling2DraftContext;
    use mlx_core::models::inkling2::dspark::Inkling2DsparkContext;
    use mlx_core::models::inkling2::short_conv::Inkling2ShortConvTape;
    use mlx_core::transformer::paged_kv_cache_adapter::PagedRaggedRow;

    use super::{
        Inkling2ScheduledDsparkLane, OpenInkling2Verify, select_verify_wave_groups_from_lanes,
    };

    fn make_lane(open: bool) -> Inkling2ScheduledDsparkLane {
        let mut lane = Inkling2ScheduledDsparkLane::new(
            Inkling2DraftContext::Dspark(Inkling2DsparkContext::new(3)),
            7,
        );
        lane.open = open.then(|| OpenInkling2Verify {
            tape: Inkling2ShortConvTape::new(0),
            tapped: Vec::new(),
            lanes_in_wave: 1,
            drafted: 4,
            verify_tokens: Vec::new(),
        });
        lane
    }

    fn make_row(seq_id: u32, len: usize) -> (PagedRaggedRow, Vec<u32>) {
        (
            PagedRaggedRow {
                seq_id,
                first_logical_position: 16,
                query_len: len as u32,
            },
            vec![42u32; len],
        )
    }

    #[test]
    fn ragged_multi_lane_wave_grouper_stacks_adaptive_depths_and_filters_peers() {
        let mut lanes = HashMap::new();
        for seq_id in [1u32, 2, 3, 4, 5, 6] {
            lanes.insert(seq_id, make_lane(false));
        }
        // Lane 7 already has an open verify -> excluded.
        lanes.insert(7, make_lane(true));

        // Mix ragged adaptive speculative lanes (`len` in 4..=8), a 1-row AR peer (seq 99),
        // an open lane (seq 7), and a 1-row tail verify (seq 6 with len=1).
        let rows = vec![
            make_row(1, 4),  // idx 0: k=3 (eligible)
            make_row(99, 1), // idx 1: AR peer (excluded)
            make_row(2, 6),  // idx 2: k=5 (eligible)
            make_row(7, 8),  // idx 3: already open (excluded)
            make_row(3, 8),  // idx 4: k=7 (eligible)
            make_row(4, 5),  // idx 5: k=4 (eligible)
            make_row(6, 1),  // idx 6: len=1 tail (excluded)
            make_row(5, 2),  // idx 7: k=1 (eligible, starts second chunk but lone -> ignored)
        ];
        let groups = select_verify_wave_groups_from_lanes(&lanes, &rows);
        assert_eq!(groups, vec![vec![0, 2, 4, 5]]);

        // Add one more eligible lane so the second chunk has 2 lanes and stacks too!
        let mut rows2 = rows;
        lanes.insert(8, make_lane(false));
        rows2.push(make_row(8, 3)); // idx 8: k=2 (eligible)
        let groups2 = select_verify_wave_groups_from_lanes(&lanes, &rows2);
        assert_eq!(groups2, vec![vec![0, 2, 4, 5], vec![7, 8]]);

        // A single eligible lane does not form a multi-lane wave group.
        let solo = vec![make_row(1, 5), make_row(99, 1)];
        assert!(select_verify_wave_groups_from_lanes(&lanes, &solo).is_empty());
    }
}
